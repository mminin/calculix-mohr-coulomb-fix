"""Check native C3D20 temperature projection against independent quadrature.

Build a shared library from lintemp*.f, then run:
  python3 verify/temperature_projection.py NEW_SO REPORT_JSON --before OLD_SO
The reference projects the quadratic shape functions by weighted least squares;
it does not use the solver's projected coefficients.
"""
import argparse
import ctypes as ct
import json
from pathlib import Path

import numpy as np


NODES = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                  [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1],
                  [0,-1,-1],[1,0,-1],[0,1,-1],[-1,0,-1],
                  [0,-1,1],[1,0,1],[0,1,1],[-1,0,1],
                  [-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]])


def reference():
    axis, weights = np.polynomial.legendre.leggauss(3)
    positions = np.array([[x,y,z] for z in axis for y in axis for x in axis])
    weight = np.array([a*b*c for c in weights for b in weights for a in weights])
    basis = np.column_stack([np.prod(positions[:, selected], axis=1)
                             for selected in ([],[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2])])
    shape = np.empty((27,20))
    for i, node in enumerate(NODES):
        terms = 1 + positions * node
        if i < 8:
            shape[:,i] = terms.prod(axis=1) * (positions @ node - 2) / 8
        else:
            axis_index = int(np.flatnonzero(node == 0)[0])
            shape[:,i] = terms.prod(axis=1) * (1 - positions[:,axis_index]**2) / 4
    projection = basis @ np.linalg.solve(basis.T @ (weight[:,None]*basis),
                                         basis.T @ (weight[:,None]*shape))
    return positions, basis, projection


def evaluate(library, values, api, offset=0.):
    library = ct.CDLL(str(Path(library).resolve()))
    # Noncontiguous, permuted connectivity also checks native node addressing.
    nodes = np.arange(1,40,2,dtype=np.int32)[::-1].copy()
    temperatures = np.full(40,123456.,dtype=np.float64)
    temperatures[nodes-1] = values
    nodal = np.full((40,6),-98765.,dtype=np.float64)
    nodal[:,0] = temperatures
    mi = np.array([27,5,1],dtype=np.int32)
    result = []
    pointer = lambda a: ct.c_void_p(a.ctypes.data)
    for gp in range(1,28):
        count, jj = ct.c_int(20), ct.c_int(gp)
        first, second = ct.c_double(offset), ct.c_double(offset)
        args = [pointer(nodes),ct.byref(count),ct.byref(jj)]
        if api == "lintemp":
            library.lintemp_(pointer(temperatures),*args,ct.byref(first))
        elif api == "lintemp_th0":
            library.lintemp_th0_(pointer(temperatures),*args,ct.byref(first),pointer(mi))
        elif api == "lintemp_th1":
            library.lintemp_th1_(pointer(nodal),*args,ct.byref(first),pointer(mi))
        elif api == "lintemp_th":
            library.lintemp_th_(pointer(temperatures),pointer(nodal),*args,
                               ct.byref(first),ct.byref(second),pointer(mi))
            if first.value != second.value:
                raise ValueError("initial/current thermal projections differ")
        else:
            raise ValueError(api)
        result.append(first.value)
    return np.array(result)


def check(library, before=None):
    positions, basis, projection = reference()
    rng = np.random.default_rng(2038)
    cases = [np.full(20,t) for t in (0.,1.,-1.,293.15,1e12)]
    cases += [rng.normal(size=20) for _ in range(20)]
    cases += [np.prod(NODES[:,selected],axis=1).astype(float)
              for selected in ([0],[1],[2],[0,1],[0,2],[1,2],[0,1,2])]
    results = []
    for api in ("lintemp","lintemp_th0","lintemp_th1","lintemp_th"):
        constant_error = error = offset_error = 0.
        for index, values in enumerate(cases):
            actual = evaluate(library,values,api)
            expected = projection @ values
            error = max(error,float(max(abs(actual-expected))/max(1.,max(abs(values)))))
            if index < 5:
                constant_error = max(constant_error,float(max(abs(actual-values[0]))))
            shifted = evaluate(library,values,api,offset=2.5)
            offset_error = max(offset_error,float(max(abs(shifted-(actual+2.5)))))
        results.append(dict(api=api,cases=len(cases),constant_error=constant_error,
                            relative_projection_error=error,accumulator_error=offset_error,
                            passed=constant_error==0. and error<2e-14 and offset_error==0.))
    old_error = None
    old_cohesion = None
    if before:
        old = evaluate(before,np.ones(20),"lintemp")
        old_error = float(max(abs(old-1.)))
        old_cohesion = float(1e12+old[13]*(1854586.-1e12))
    return dict(passed=all(r["passed"] for r in results) and
                (before is None or old_error>1e-8),results=results,
                before_uniform_temperature_error=old_error,
                before_centre_cohesion=old_cohesion,expected_cohesion=1854586.)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--before",type=Path)
    args = parser.parse_args()
    report = check(args.library,args.before)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["passed"] else 1)
