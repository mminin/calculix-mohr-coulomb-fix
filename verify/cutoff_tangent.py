"""Check the actual cutoff/softening tangent, including associated-flow skew.

python3 verify/cutoff_tangent.py POINT_SO REPORT_JSON [--before OLD_POINT_SO] [--native CORE_SO]
Build point.so with verify/build_cutoff_overlay.py --point-library. Deterministic
rotated strain states include nonzero plastic history; the finite difference
holds that accepted state fixed. The before control must keep stresses and
state unchanged while demonstrating the discarded associated-flow derivative.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from material_point import Point, differentiate
from mc_reference import to_vec
from cutoff_reference import CutoffReference


def native_state(rng,factor,index,E,c):
    """Strict single-plane return with a known multiplier and plastic history.

    This avoids requiring the legacy return map to accept arbitrary large
    region-crossing increments merely to check its tangent and symmetry.
    """
    normal=.4*E*np.ones((3,3))+.8*E*np.eye(3)
    flow=np.array([3.,0.,-1.])
    dm=np.sqrt(20/3)
    previous=rng.uniform(0.,2e-5) if index%2 else 0.
    increment=rng.uniform(1e-5,5e-5)
    peeq=dm*(previous+increment)
    cohesion=c+(factor-1)*c/.002*peeq
    smallest=-c
    largest=(2*np.sqrt(3)*cohesion+smallest)/3
    returned=np.array([largest,.5*(largest+smallest),smallest])
    trial=returned+normal@(increment*flow)
    rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
    plastic=to_vec(rotation@np.diag(previous*flow)@rotation.T)
    strain=to_vec(rotation@np.diag(np.linalg.solve(normal,trial)+previous*flow)@rotation.T)
    state=np.r_[dm*previous,plastic]
    return strain,state,to_vec(rotation@np.diag(returned)@rotation.T),peeq


def check(library, before=None, count=200, native=None):
    os.environ.pop("CCX_MC_TCUT", None)
    os.environ["CCX_MC_TCUT_RATIO"] = ".2808"
    os.environ["CCX_MC_SOFT_TANGENT"] = "1"
    results = []
    control = False
    cases=[("associated_soft",30.,30.,.3,1000.,.1),
           ("nonassociated_soft",30.,10.,.3,1000.,.1),
           ("associated_hard",30.,30.,1.5,1000.,.1),
           ("nonassociated_hard",30.,10.,1.5,1000.,.1),
           ("associated_perfect",30.,30.,None,1000.,.1),
           ("rock_soft",67.2773,15.,.3,30e9,1854586.)]
    if native:
        cases += [("native_associated_soft",30.,30.,.3,1000.,.1),
                  ("native_associated_hard",30.,30.,1.5,1000.,.1)]
    for name,phi,psi,factor,E,c in cases:
        material = dict(E=E,nu=.25,phi=phi,psi=psi,c=c)
        is_native=name.startswith("native_")
        point = Point(native if is_native else library,material,full_tangent=True)
        reference=None if is_native else CutoffReference(**material,table=None if factor is None else [(0.,c),(.002,factor*c)])
        old = Point(before,material,full_tangent=True) if before and not is_native else None
        for p in (point,old):
            if p is not None and factor is not None:
                p.hardening[:4] = [0.,c,.002,factor*c]
                p.hardening[800] = 2
        rng = np.random.default_rng(7)
        maximum = skew = analytic_skew = old_error = stress_change = state_change = 0.
        exact_stress = exact_peeq = 0.
        reference_stress=reference_state=0.
        completed = 0
        for index in range(count):
            if is_native:
                strain,initial,expected_stress,expected_peeq=native_state(rng,factor,index,E,c)
            else:
                strain = rng.normal(size=6)*(2*c/E)
                strain[3:] *= .5
                initial = np.zeros(7)
                if index % 2:
                    prior = point.update(.4*strain)
                    if prior[3] < 1:
                        break
                    rs,rp,_=reference.update(.4*strain)
                    reference_stress=max(reference_stress,float(np.max(abs(prior[0]-rs))/c))
                    reference_state=max(reference_state,float(np.max(abs(prior[1]-rp))))
                    initial = prior[1]
            stress,state,tangent,cut = point.update(strain,initial)
            if cut < 1 or not np.isfinite(np.r_[stress,state,tangent.ravel()]).all():
                break
            derivative = differentiate(point,strain,initial,h=1e-5*c/E)
            maximum = max(maximum,float(np.max(abs(tangent-derivative))/E))
            skew = max(skew,float(np.max(abs(derivative-derivative.T))/E))
            analytic_skew = max(analytic_skew,float(np.max(abs(tangent-tangent.T))/E))
            if is_native:
                exact_stress=max(exact_stress,float(np.max(abs(stress-expected_stress))/c))
                exact_peeq=max(exact_peeq,float(abs(state[0]-expected_peeq)))
            else:
                rs,rp,_=reference.update(strain,initial)
                reference_stress=max(reference_stress,float(np.max(abs(stress-rs))/c))
                reference_state=max(reference_state,float(np.max(abs(state-rp))))
            if old:
                previous = old.update(strain,initial)
                if previous[3] < 1:
                    break
                old_error = max(old_error,float(np.max(abs(previous[2]-derivative))/E))
                stress_change = max(stress_change,float(np.max(abs(previous[0]-stress))/c))
                state_change = max(state_change,float(np.max(abs(previous[1]-state))))
            completed += 1
        passed = completed == count and maximum < 1e-6
        if name == "associated_soft":
            passed &= skew > .01
            if old:
                control = old_error > .001 and old_error > 100*maximum
        if name == "associated_perfect" or is_native:
            passed &= analytic_skew == 0.
        if is_native:
            passed &= exact_stress < 1e-7 and exact_peeq < 1e-10
        else:
            passed &= reference_stress<1e-7 and reference_state<1e-10
        if old:
            passed &= stress_change < 1e-12 and state_change < 1e-14
        results.append(dict(case=name,passed=bool(passed),completed=completed,requested=count,
                            full_tangent_error_over_E=maximum,derivative_asymmetry_over_E=skew,
                            returned_tangent_asymmetry_over_E=analytic_skew,
                            exact_stress_error_over_c=exact_stress if is_native else None,
                            exact_peeq_error=exact_peeq if is_native else None,
                            reference_stress_error_over_c=reference_stress if reference else None,
                            reference_state_error=reference_state if reference else None,
                            before_tangent_error_over_E=old_error if old else None,
                            stress_change_over_c=stress_change,state_change=state_change))
    good = all(row["passed"] for row in results) and (before is None or control)
    return dict(passed=good,before_control=control if before else None,results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library")
    parser.add_argument("report",type=Path)
    parser.add_argument("--before")
    parser.add_argument("--native",help="core library built with verify/material_point.py")
    args = parser.parse_args()
    result = check(args.library,args.before,native=args.native)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for row in result["results"]:
        print(f"{row['case']}: {row['completed']}/{row['requested']}; error/E {row['full_tangent_error_over_E']:.3e}; "
              f"asymmetry/E {row['derivative_asymmetry_over_E']:.3e}; {'pass' if row['passed'] else 'FAIL'}")
    if args.before:
        print("before-control:","pass" if result["before_control"] else "FAIL")
    raise SystemExit(0 if result["passed"] else 1)
