"""Solver-level arc-length checks: snap-through, cutbacks and M-C softening.

Usage: python3 benchmarks/riks.py WORK patched=RIKS_CCX [before=PRE_RIKS_CCX]
Proportional nodal forces and small-strain pressure/fixed-direction gravity
use SPOOLES with two shared-factor solves; supports and temperatures are held.
"""
import os
import sys

import numpy as np

from common import FAILING, Outcome, nonconvergence, read_dat, run_ccx, stage
from edge import NODES
from mc_reference import MohrCoulomb

FIELD = ["*CONTROLS,PARAMETERS=FIELD", "1.e-10,1.e-8,,,1.e-10,1.e-12,1.e-8,1.e-10"]


def bar_deck(coupled=False, cutback=False, max_factor=0., stop=None):
    span, horizontal = (.3, 10.) if cutback else (1., 2. if coupled else 0.)
    arc = .25 if cutback else (.01 if coupled else .005)
    lines = ["*NODE,NSET=NALL", "1,-1.,0.,0.", "2,0.,.2,0.", f"3,{span},0.,0.",
             "*NSET,NSET=APEX", "2", "*ELEMENT,TYPE=SPRINGA,ELSET=LEFT", "1,1,2",
             "*ELEMENT,TYPE=SPRINGA,ELSET=RIGHT", "2,2,3", "*SPRING,ELSET=LEFT", "", str(1000/np.hypot(1., .2)),
             "*SPRING,ELSET=RIGHT", "", str(1000/np.hypot(span, .2)),
             "*BOUNDARY", "1,1,3,0.", "3,1,3,0.", "2,3,3,0."]
    if not coupled:
        lines += ["2,1,1,0."]
    data = f"{arc},.5,.000001,{arc},{max_factor}"
    if stop is not None:
        data += "," + ",".join(map(str,stop))
    lines += ["*STEP,NLGEOM,INC=2000", "*STATIC,RIKS", data] + FIELD
    if cutback:
        lines += ["*CONTROLS,PARAMETERS=TIME INCREMENTATION", "2,3,3,3,3,2,8,10", ""]
    lines += ["*CLOAD"]
    if horizontal:
        lines += [f"2,1,{horizontal}"]
    return lines + ["2,2,-10.", "*NODE PRINT,NSET=APEX", "U", "*NODE FILE", "U", "*END STEP"]


def bar_force(displacements, span=1.):
    """Exact equilibrium of engineering-strain bars (EA=1000)."""
    force = np.zeros((len(displacements), 2))
    position = np.asarray(displacements)[:, :2] + [0., .2]
    for support in (np.array([-1., 0.]), np.array([span, 0.])):
        arm = position-support
        length = np.linalg.norm(arm, axis=1)
        initial = np.linalg.norm(np.array([0., .2])-support)
        force += (1000/initial*(length-initial)/length)[:, None]*arm
    return force


def plane_stop_deck():
    nodes = [(0,0),(1,0),(1,1),(0,1),(.5,0),(1,.5),(.5,1),(0,.5)]
    return (["*NODE,NSET=NALL"]+[f"{i},{x},{y},0." for i,(x,y) in enumerate(nodes,1)] +
            ["*ELEMENT,TYPE=CPE8R,ELSET=EALL","1,1,2,3,4,5,6,7,8","*NSET,NSET=MONITOR","6",
             "*MATERIAL,NAME=ELASTIC","*ELASTIC","1000.,.25","*DENSITY","1.",
             "*SOLID SECTION,ELSET=EALL,MATERIAL=ELASTIC","*BOUNDARY","NALL,2,2,0.",
             "1,1,1,0.","4,1,1,0.","8,1,1,0.","*STEP,INC=1000","*STATIC,RIKS",
             ".00005,.01,.00000001,.00005,0.,6,1,.0003","*DLOAD","EALL,GRAV,2.,1.,0.,0.",
             "*NODE PRINT,NSET=MONITOR","U","*NODE FILE,NSET=MONITOR","U","*END STEP"])


def mc_deck(psi, loading="nodal", preload=False):
    lines = ["*NODE,NSET=NALL"] + [f"{i},{x},{y},{z}" for i, (x, y, z) in enumerate(NODES, 1)]
    lines += ["*NSET,NSET=LOADED", "2", "*ELEMENT,TYPE=C3D8,ELSET=EALL", "1,1,2,3,4,5,6,7,8",
              "*MATERIAL,NAME=MC", "*ELASTIC", "1000.,.25", "*MOHR COULOMB", f"30.,{psi}",
              "*MOHR COULOMB HARDENING", "1.,0.", ".3,.0035", "*SOLID SECTION,ELSET=EALL,MATERIAL=MC",
              "*BOUNDARY", "NALL,2,3,0.", "1,1,1,0.", "4,1,1,0.", "5,1,1,0.", "8,1,1,0.", "*EQUATION"]
    for node in (3, 6, 7):
        lines += ["2", f"{node},1,1.,2,1,-1."]
    if loading == "gravity":
        index = lines.index("*SOLID SECTION,ELSET=EALL,MATERIAL=MC")
        lines[index:index] = ["*DENSITY", "1."]
    if preload:
        # The affine cube has Kxx=1200. A held nodal force .12 establishes
        # displacement .0001; the Riks pressure is an additional reference load.
        lines += ["*STEP", "*STATIC,DIRECT", "1.,1.", "*CLOAD", "2,1,.12", "*END STEP"]
    if loading == "nodal":
        load = ["*CLOAD", "2,1,1."]
    elif loading == "pressure":
        load = ["*DLOAD", "1,P4,-1."]
    elif loading == "gravity":
        # Half the cube's body load acts on the free x=1 face. With rho=1,
        # acceleration 2 gives the same generalized reference force as above.
        load = ["*DLOAD", "EALL,GRAV,2.,1.,0.,0."]
    else:
        raise ValueError("loading must be nodal, pressure or gravity")
    total = .0019 if preload else .002
    return lines + ["*STEP,INC=1000", "*STATIC,RIKS", f".00001,{total},.00000001,.00001,0."] + FIELD + load + [
        "*NODE PRINT,NSET=LOADED", "U", "*EL PRINT,ELSET=EALL", "S,PEEQ",
        "*NODE FILE", "U", "*END STEP"]


def mc_reference(strain, psi):
    mat = MohrCoulomb(1000., .25, 30., psi, 1.)
    dm = np.sqrt(2*(mat.m**2+1)/3)
    Db = mat.Dp @ np.array([mat.m, -.5, -.5])
    S = np.maximum((mat.k*mat.Dp[0, 0]-mat.Dp[2, 0])*strain-mat.rhs, 0.) / (
        mat.k*Db[0]-Db[2]+2*np.sqrt(mat.k)*(-200)*dm)
    stress = np.zeros((len(strain), 6))
    stress[:, :3] = strain[:, None]*mat.Dp[:, 0]-S[:, None]*Db
    return stress, dm*S


def history(directory):
    filename = os.path.join(directory, "job.riks")
    rows = []
    if os.path.exists(filename):
        with open(filename) as source:
            for line in source:
                if line.strip() and not line.lstrip().startswith("#"):
                    row = list(map(float, line.split()))
                    if len(row) != 9:
                        raise ValueError("expected nine arc-history fields")
                    rows.append(row)
    result = np.asarray(rows, dtype=float).reshape((-1, 9))
    if not np.isfinite(result).all():
        raise ValueError("non-finite arc history")
    return result


def nodal_output(directory, node=2):
    result, active = [], False
    with open(os.path.join(directory, "job.dat")) as source:
        for line in source:
            if "displacements (" in line:
                active = True
                continue
            row = line.split()
            if active and len(row) == 4 and row[0] == str(node):
                result.append(list(map(float, row[1:])))
                active = False
    return np.asarray(result).reshape((-1, 3))


def accepted(directory):
    rows, failed = [], 0
    with open(os.path.join(directory, "job.sta")) as source:
        for line in source:
            row = line.split()
            if len(row) == 7 and row[0].isdigit():
                if row[2].isdigit():
                    rows.append(row)
                else:
                    failed += 1
    return rows, failed


def complete(directory, rc, total, *, max_factor=0., step=1, initial_displacement=(0., 0., 0.), displacement_stop=None, monitor=2, monitor_spans_arc=True):
    H = history(directory)
    if rc != 0 or not len(H):
        raise ValueError(f"exit {rc}, {len(H)} accepted arc states")
    output = nodal_output(directory,node=monitor)
    rows, failed = accepted(directory)
    rows = [row for row in rows if int(row[0]) == step]
    if (len(rows) != len(H) or output.shape != (len(H), 3) or not np.isfinite(output).all()
            or not np.array_equal(H[:, 1], np.arange(1, len(H)+1)) or not (H[:, 0] == step).all()
            or not (H[:, 5] == monitor).all() or not (np.diff(np.r_[0., H[:, 2]]) > 0).all()
            or np.abs(output-H[:, 6:9]).max() > 5e-7):
        raise ValueError("missing, invalid or inconsistent increment output")
    if max_factor:
        if H[-1, 3] < max_factor or (H[:-1, 3] >= max_factor).any():
            raise ValueError("load-factor stop criterion was not respected")
    elif displacement_stop:
        dof, value = displacement_stop
        sign = 1 if value > initial_displacement[dof-1] else -1
        distance = sign*(H[:,5+dof]-value)
        if distance[-1] < 0 or (distance[:-1] >= 0).any():
            raise ValueError("displacement stop criterion was not respected")
    elif abs(H[-1, 2]-total) > 1e-10*total:
        raise ValueError("the full arc was not completed")
    increment = np.diff(np.vstack((initial_displacement, H[:, 6:9])), axis=0)
    arc_error = np.abs(np.linalg.norm(increment, axis=1)-np.diff(np.r_[0., H[:, 2]])).max()
    if monitor_spans_arc and arc_error > 1e-8*total:
        raise ValueError(f"arc constraint error {arc_error}")
    with open(os.path.join(directory, "job.frd")) as source:
        factors = [float(line[37:48]) for line in source
                   if line.startswith("  100CL") and line[36:37] == "L"]
    if (len(factors) != len(H) or not np.isfinite(factors).all()
            or (np.abs(factors-H[:, 3]) > 1e-4*np.maximum(1., np.abs(H[:, 3]))).any()):
        raise ValueError("missing or inconsistent FRD load-factor labels")
    return H, failed


def run(root, patched, stock=None, *, before=None):
    outcomes = []
    for case, coupled, cutback, maximum in (("two_bar", False, False, 0.),
                                            ("coupled", True, False, 0.),
                                            ("cutback", True, True, 0.),
                                            ("load_stop", False, False, .2)):
        d = stage(root, case, "patched", bar_deck(coupled, cutback, maximum))
        rc = run_ccx(patched, d, timeout=60)
        try:
            H, failed = complete(d, rc, .5, max_factor=maximum)
            horizontal = 10. if cutback else (2. if coupled else 0.)
            force = bar_force(H[:, 6:8], span=.3 if cutback else 1.)
            error = np.abs(force-H[:, 3, None]*[horizontal, -10.]).max()/10
            good = error <= 1e-6
            if not maximum:
                good &= H[:, 3].min() < 0 and (np.diff(H[:, 3]) < 0).any() and H[-1, 7] < -.4
            if cutback:
                good &= failed > 0
            detail = f"{len(H)} states; force error {error:.2e}, {failed} rejected attempts; see {d}"
        except (OSError, ValueError, IndexError) as error:
            good, detail = False, f"{error}; see {d}"
        outcomes.append(Outcome(f"riks/{case}", "pass" if good else "fail", detail))
    for case,coupled,stop,maximum in (("negative_displacement_stop",False,(2,2,-.15),0.),
                                      ("positive_displacement_stop",True,(2,1,.0001),0.),
                                      ("load_stop_first",False,(2,2,-.15),.2),
                                      ("stop_monitor_override",False,(2,2,-.15),0.)):
        lines = bar_deck(coupled=coupled,max_factor=maximum,stop=stop)
        if case == "stop_monitor_override":
            # The first force is at a support; the requested stopping node
            # must still supply the monitored history and termination value.
            lines.insert(lines.index("*CLOAD")+1,"1,1,1.")
        d = stage(root,case,"patched",lines)
        rc = run_ccx(patched,d,timeout=60)
        try:
            H,_ = complete(d,rc,.5,max_factor=maximum,
                           displacement_stop=None if maximum else stop[1:])
            force = bar_force(H[:,6:8])
            error = np.abs(force-H[:,3,None]*[2. if coupled else 0.,-10.]).max()/10
            good = error <= 1e-6 and H[-1,2] < .5
            detail = f"first accepted threshold crossing; {len(H)} states; force error {error:.2e}; see {d}"
        except (OSError,ValueError,IndexError) as error:
            good,detail = False,f"{error}; see {d}"
        outcomes.append(Outcome(f"riks/{case}","pass" if good else "fail",detail))

    case = "stop_sparse_output"
    lines = [line.replace("*NODE PRINT,NSET=APEX","*NODE PRINT,NSET=APEX,FREQUENCY=7")
             .replace("*NODE FILE","*NODE FILE,FREQUENCY=7")
             for line in bar_deck(stop=(2,2,-.15))]
    d = stage(root,case,"patched",lines)
    rc = run_ccx(patched,d,timeout=60)
    try:
        H = history(d)
        rows,_ = accepted(d)
        displacement = nodal_output(d)
        selected = np.unique(np.r_[np.arange(6,len(H),7),len(H)-1]).astype(int)
        with open(os.path.join(d,"job.frd")) as source:
            factors = np.array([float(line[37:48]) for line in source
                                if line.startswith("  100CL") and line[36:37] == "L"])
        good = (rc == 0 and len(H) == len(rows) and 1 < len(H) < 100
                and H[-1,7] <= -.15 and (H[:-1,7] > -.15).all()
                and displacement.shape == (len(selected),3)
                and np.isfinite(displacement).all()
                and np.max(abs(displacement-H[selected,6:9])) < 5e-7
                and factors.shape == (len(selected),)
                and np.max(abs(factors-H[selected,3])) < 1e-4)
        detail = f"terminal accepted state printed despite frequency 7; {len(H)} states, {len(displacement)} frames; see {d}"
    except (OSError,ValueError,IndexError) as error:
        good,detail = False,f"{error}; see {d}"
    outcomes.append(Outcome(f"riks/{case}","pass" if good else "fail",detail))

    case = "stop_resets_between_steps"
    lines = bar_deck(stop=(2,2,-.02))
    lines += ["*STEP,NLGEOM,INC=1000","*STATIC,RIKS",".005,.025,.000001,.005,0.",
              "*CLOAD","2,2,-20.","*NODE PRINT,NSET=APEX","U","*NODE FILE","U","*END STEP"]
    d = stage(root,case,"patched",lines)
    rc = run_ccx(patched,d,timeout=60)
    try:
        H = history(d)
        first,second = H[H[:,0] == 1],H[H[:,0] == 2]
        good = (rc == 0 and len(first) > 0 and len(second) == 5
                and first[-1,7] <= -.02 and (first[:-1,7] > -.02).all()
                and abs(second[-1,2]-.025) < 1e-12 and second[-1,7] < first[-1,7]-.02)
        detail = f"{len(first)} stopped states, then {len(second)} states complete a new unrestricted step; see {d}"
    except (OSError,ValueError,IndexError) as error:
        good,detail = False,f"{error}; see {d}"
    outcomes.append(Outcome(f"riks/{case}","pass" if good else "fail",detail))
    case = "stop_at_mpc_node"
    lines = mc_deck(30.)
    index = lines.index("*STATIC,RIKS")+1
    lines[index] += ",3,1,.0015"
    lines[lines.index("*NSET,NSET=LOADED")+1] = "3"
    d = stage(root,case,"patched",lines)
    rc = run_ccx(patched,d,timeout=60)
    try:
        H,_ = complete(d,rc,.002,monitor=3,displacement_stop=(1,.0015))
        stress,peeq = read_dat(os.path.join(d,"job.dat"))
        expected_stress,expected_peeq = mc_reference(H[:,6],30.)
        good = (stress.shape == expected_stress.shape and peeq.shape == expected_peeq.shape
                and np.max(abs(stress-expected_stress)) < 1e-5
                and np.max(abs(peeq-expected_peeq)) < 1e-8)
        detail = f"linear MPC slave is monitored and stops at its first accepted crossing; {len(H)} states; see {d}"
    except (OSError,ValueError,IndexError) as error:
        good,detail = False,f"{error}; see {d}"
    outcomes.append(Outcome(f"riks/{case}","pass" if good else "fail",detail))
    case = "stop_at_interpolated_plane_node"
    d = stage(root,case,"patched",plane_stop_deck())
    rc = run_ccx(patched,d,timeout=60)
    try:
        H,_ = complete(d,rc,.01,monitor=6,displacement_stop=(1,.0003),monitor_spans_arc=False)
        # Exact constrained axial body-force solution at x=1:
        # U = rho*g*lambda/(2*C11); C11=1200, rho*g=2.
        error = np.max(abs(H[:,3]-1200*H[:,6]))
        good = error < 1e-6 and H[-1,2] < .01
        detail = f"original CPE8R output node stops independently of expanded DOF numbering; force-factor error {error:.2e}; see {d}"
    except (OSError,ValueError,IndexError) as error:
        good,detail = False,f"{error}; see {d}"
    outcomes.append(Outcome(f"riks/{case}","pass" if good else "fail",detail))
    for loading, preload, psi in ((load, pre, psi) for load, pre in
                                  (("nodal", False), ("pressure", False),
                                   ("gravity", False), ("pressure", True)) for psi in (30., 10.)):
        prefix = "" if loading == "nodal" else loading + ("_preload" if preload else "") + "_"
        case = f"{prefix}softening_psi{psi:g}"
        d = stage(root, case, "patched", mc_deck(psi, loading, preload))
        rc = run_ccx(patched, d, timeout=60)
        try:
            H, _ = complete(d, rc, .0019 if preload else .002, step=2 if preload else 1,
                            initial_displacement=(.0001 if preload else 0., 0., 0.))
            stress, peeq = read_dat(os.path.join(d, "job.dat"))
            expected_stress, expected_peeq = mc_reference(H[:, 6], psi)
            valid = stress.shape == expected_stress.shape and peeq.shape == expected_peeq.shape
            ds = np.abs(stress-expected_stress).max() if valid else np.inf
            dp = (np.abs(peeq-expected_peeq)/np.maximum(expected_peeq, 1e-12)).max() if valid else np.inf
            good = (np.isfinite(np.r_[stress.ravel(), peeq]).all() and ds <= 1e-5 and dp <= 1e-5
                    and np.abs(stress[:, 0]-H[:, 3]-(.12 if preload else 0.)).max() <= 1e-5
                    and H[-1, 3] < H[:, 3].max()-.05 and H[-1, 4] < 0)
            detail = f"{len(H)} states; stress error {ds:.2e}, relative PEEQ {dp:.2e}; see {d}"
        except (OSError, ValueError, IndexError) as error:
            good, detail = False, f"{error}; see {d}"
        outcomes.append(Outcome(f"riks/{case}", "pass" if good else "fail", detail))
    invalid = []
    lines = bar_deck()
    invalid.append(("direct_conflict", [line.replace("*STATIC,RIKS", "*STATIC,RIKS,DIRECT") for line in lines],
                    "RIKS and DIRECT are incompatible"))
    changed = lines.copy()
    index = changed.index("*CLOAD")
    changed[index:index] = ["*BOUNDARY", "2,1,1,.01"]
    invalid.append(("moving_support", changed, "prescribed displacements must remain constant"))
    invalid.append(("zero_reference", ["2,2,0." if line == "2,2,-10." else line for line in lines],
                    "reference load has no active mechanical component"))
    invalid.append(("nonfinite_limit", bar_deck(max_factor=np.nan), "maximum load factor must be finite"))
    invalid.append(("follower_pressure", ["*STEP,NLGEOM,INC=1000" if line == "*STEP,INC=1000" else line
                                          for line in mc_deck(30., "pressure")],
                    "varying distributed RIKS loads require small-strain kinematics"))
    changed = mc_deck(30., "gravity", preload=True)
    index = changed.index("*CLOAD")
    changed[index:index] = ["*DLOAD", "EALL,GRAV,1.,0.,-1.,0."]
    invalid.append(("rotating_gravity", changed, "gravity direction must remain fixed during RIKS"))
    for case,stop,diagnostic in (
            ("stop_unknown_node",(999,2,-.1),"invalid displacement stopping node or DOF"),
            ("stop_fixed_dof",(1,2,-.1),"mechanical DOF, linear MPC or interpolated node"),
            ("stop_bad_dof",(2,4,-.1),"RIKS displacement stop requires"),
            ("stop_nonfinite",(2,2,np.nan),"displacement stopping value must be finite"),
            ("stop_initial_value",(2,2,0.),"must differ from the starting displacement"),
            ("stop_fractional_node",(2.5,2,-.1),"RIKS displacement stop requires"),
            ("stop_missing_dof",(2,"",-.1),"RIKS displacement stop requires"),
            ("stop_missing_value",(2,2,""),"RIKS displacement stop requires")):
        invalid.append((case,bar_deck(stop=stop),diagnostic))
    for case, lines, diagnostic in invalid:
        d = stage(root, case, "patched", lines)
        rc = run_ccx(patched, d, timeout=60)
        with open(os.path.join(d, "ccx.log")) as source:
            log = source.read()
        try:
            no_states = not len(history(d))
        except ValueError:
            no_states = False
        outcomes.append(Outcome(f"riks/{case}", "pass" if rc == 201 and diagnostic in log and no_states else "fail",
                                f"exit {rc}, expected validation diagnostic; see {d}"))
    if before:
        d = stage(root, "two_bar", "before", bar_deck())
        rc = run_ccx(before, d, timeout=60)
        try:
            output = nodal_output(d)
            rows, _ = accepted(d)
            times = np.array([float(row[5]) for row in rows])
            error = (np.abs(bar_force(output)[:, 1]+10*times/.5).max()/10
                     if len(output) == len(times) and len(times) else np.inf)
            demonstrated = (rc == 201 and 0 < times[-1] < .5 and np.isfinite(output).all()
                            and error <= 1e-5 and nonconvergence(d, rc))
        except (OSError, ValueError, IndexError):
            demonstrated = False
        outcomes.append(Outcome("riks/two_bar", "ctrl" if demonstrated else "noctrl",
                                f"load-control comparison: exit {rc}; see {d}"))
    return outcomes


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(arg.split("=", 1) for arg in sys.argv[2:])
    if "patched" not in args or set(args)-{"patched", "before"}:
        sys.exit(__doc__)
    results = run(sys.argv[1], args["patched"], before=args.get("before"))
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}")
    sys.exit(any(result.status in FAILING for result in results))
