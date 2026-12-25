"""Check cutoff corners, including repeated trial eigenvalues, in actual Fortran.

python3 verify/cutoff_corners.py POINT_SO REPORT_JSON [--before PRE_0017_SO] [--ratio .2808]
Use a fresh process for each ratio: the solver caches its configuration once.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from cutoff_reference import CutoffReference
from material_point import Point, differentiate
from mc_reference import to_vec


def check(library,ratio=.2808,before=None,absolute=None):
    if absolute is None:
        os.environ.pop("CCX_MC_TCUT",None)
        os.environ["CCX_MC_TCUT_RATIO"]=str(ratio)
    else:
        os.environ.pop("CCX_MC_TCUT_RATIO",None)
        os.environ["CCX_MC_TCUT"]=str(absolute)
    os.environ.pop("CCX_MC_SOFT_TANGENT",None)  # consistent is now the default
    results=[];before_error=0.;stress_change=state_change=0.
    for psi in (10.,30.):
        for factor in (None,.3,1.5):
            mat=dict(E=1000.,nu=.25,phi=30.,psi=psi,c=.1)
            point=Point(library,mat,full_tangent=True)
            old=Point(before,mat,full_tangent=True) if before else None
            # The old overlay requires this flag; set it before its first call.
            if old:
                os.environ["CCX_MC_SOFT_TANGENT"]="1"
            table=None if factor is None else [(0.,.1),(.002,.1*factor)]
            reference=CutoffReference(**mat,ratio=ratio,absolute=absolute,table=table)
            for p in (point,old):
                if p is not None and table:
                    p.hardening[:4]=[0.,.1,.002,.1*factor];p.hardening[800]=2
            k,m=reference.material.k,reference.material.m
            cap=ratio*.1 if absolute is None else absolute
            r=2*.1*np.sqrt(k);D=reference.material.Dp
            if cap<r/(k-1.):
                minimum=k*cap-r
                trials=dict(triple_cap=np.full(3,cap+.2),
                            twin_cap=np.array([-.1,cap,cap])+D@np.array([0.,.00005,.00005]),
                            mc_cap=np.array([minimum,.5*(minimum+cap),cap])+D@np.array([-.00003,0.,m*.00003+.00005]),
                            mc_edge_cap=np.array([minimum,cap,cap])+D@np.array([-.00006,m*.00003+.00004,m*.00003+.00004]))
            else:
                apex=r/(k-1.)
                trials=dict(mc_apex=np.full(3,apex+.2))
            rng=np.random.default_rng(27)
            for name,trial in trials.items():
                for rotation in (np.eye(3),np.linalg.qr(rng.normal(size=(3,3)))[0]):
                    strain=to_vec(rotation@np.diag(np.linalg.solve(D,trial))@rotation.T)
                    stress,state,tangent,cut=point.update(strain)
                    fd=differentiate(point,strain,np.zeros(7),h=1e-10)
                    expected,expected_state,active=reference.update(strain)
                    error=float(np.max(abs(tangent-fd))/mat["E"])
                    stress_error=float(np.max(abs(stress-expected))/.1)
                    state_error=float(np.max(abs(state-expected_state)))
                    passed=cut==1 and error<1e-6 and stress_error<1e-7 and state_error<1e-10
                    if old:
                        prior=old.update(strain)
                        before_error=max(before_error,float(np.max(abs(prior[2]-fd))/mat["E"]))
                        stress_change=max(stress_change,float(np.max(abs(prior[0]-stress))/.1))
                        state_change=max(state_change,float(np.max(abs(prior[1]-state))))
                        passed &= prior[3]==1
                    results.append(dict(case=name,psi=psi,cohesion_factor=factor,passed=bool(passed),
                                        tangent_error_over_E=error,stress_error_over_c=stress_error,
                                        state_error=state_error,reference_active_planes=active))
    passed=all(row["passed"] for row in results)
    if before:
        passed &= before_error>.1 and stress_change<1e-10 and state_change<1e-12
    return dict(passed=bool(passed),ratio=ratio,absolute=absolute,results=results,
                before_tangent_error_over_E=before_error if before else None,
                stress_change_over_c=stress_change,state_change=state_change)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library");parser.add_argument("report",type=Path)
    parser.add_argument("--before");parser.add_argument("--ratio",type=float,default=.2808)
    parser.add_argument("--absolute",type=float)
    args=parser.parse_args();report=check(args.library,args.ratio,args.before,args.absolute)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"{sum(r['passed'] for r in report['results'])}/{len(report['results'])} corner checks pass; "
          f"max tangent error/E {max(r['tangent_error_over_E'] for r in report['results']):.3g}")
    if args.before:
        print(f"before tangent error/E {report['before_tangent_error_over_E']:.3g}; "
              f"stress change/c {report['stress_change_over_c']:.3g}; state change {report['state_change']:.3g}")
    raise SystemExit(0 if report["passed"] else 1)
