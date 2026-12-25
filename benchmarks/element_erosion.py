"""Actual explicit C3D8 deletion: criteria, retained dynamics and restart.

python3 benchmarks/element_erosion.py WORK patched=CCX [cached_mass=FAULT_INJECTION_CCX]
The optional control disables only the actual mass-diagonal update in erosion.c.
It is a fault injection, not an earlier release with this new keyword.
"""
from pathlib import Path
import shutil
import sys

import numpy as np

from common import FAILING, MohrCoulomb, Outcome, drive, run_ccx, stage
from edge import NODES
from tunnel import frd_blocks


def cube(kind="MAXPRINCIPALSTRAIN", fraction=1.):
    lines = ["*NODE,NSET=NALL"] + [f"{i},{x},{y},{z}" for i, (x,y,z) in enumerate(NODES, 1)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=EALL", "1,1,2,3,4,5,6,7,8",
              "*MATERIAL,NAME=MAT", "*ELASTIC", "1000.,.25", "*DENSITY", "1."]
    if kind == "PEEQ":
        lines += ["*MOHR COULOMB", "30.,30.", "*MOHR COULOMB HARDENING", ".1,0.", "*DEPVAR", "7"]
    lines += ["*SOLID SECTION,ELSET=EALL,MATERIAL=MAT",
              f"*ELEMENT DELETION,ELSET=EALL,CRITERION={kind}", f".001,{fraction},0.",
              "*AMPLITUDE,NAME=RAMP", "0.,0.,.1,1.", "*BOUNDARY", "NALL,2,3,0.",
              "1,1,1,0.", "4,1,1,0.", "5,1,1,0.", "8,1,1,0.",
              "*STEP,INC=10000", "*DYNAMIC,EXPLICIT,DIRECT", ".001,.1",
              "*BOUNDARY,AMPLITUDE=RAMP", "2,1,1,.002", "3,1,1,.002", "6,1,1,.002", "7,1,1,.002",
              "*NODE PRINT,NSET=NALL", "U,V", "*NODE FILE", "U,V", "*END STEP"]
    return lines


def bridge(seeded=True, tension=False):
    """Three unit cubes; the middle cell fails, leaving a detached right cube."""
    def node(i,j,k):
        return 4*i+j+2*k+1
    lines = ["*NODE,NSET=NALL"]
    for i in range(4):
        for k in range(2):
            for j in range(2):
                lines.append(f"{node(i,j,k)},{i},{j},{k}")
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=EALL"]
    for i in range(3):
        nodes = [node(i,0,0),node(i+1,0,0),node(i+1,1,0),node(i,1,0),
                 node(i,0,1),node(i+1,0,1),node(i+1,1,1),node(i,1,1)]
        lines.append(str(i+1)+","+",".join(map(str,nodes)))
    lines += ["*NSET,NSET=FIXED", "1,2,3,4", "*NSET,NSET=RIGHTEND", "13,14,15,16",
              "*ELSET,ELSET=BRIDGE", "2", "*MATERIAL,NAME=MC", "*ELASTIC", "1000.,.25",
              "*DENSITY", "1.", "*MOHR COULOMB", "30.,30.", "*MOHR COULOMB HARDENING", "100.,0.",
              "*DEPVAR", "7", "*SOLID SECTION,ELSET=EALL,MATERIAL=MC"]
    if not seeded:
        lines += ["*MATERIAL,NAME=WEAK", "*ELASTIC", "1000.,.25", "*DENSITY", "1.",
                  "*MOHR COULOMB", "30.,30.", "*MOHR COULOMB HARDENING", ".1,0.",
                  "*SOLID SECTION,ELSET=BRIDGE,MATERIAL=WEAK"]
    lines += ["*ELEMENT DELETION,ELSET=BRIDGE,CRITERION=PEEQ",
              ".001,1.,0." if seeded else ".0001,1.,0.", "*BOUNDARY", "FIXED,1,3,0."]
    if tension:
        lines += ["NALL,2,3,0."]
    else:
        lines += ["*INITIAL CONDITIONS,TYPE=VELOCITY", "NALL,2,.3", "FIXED,2,0."]
    if seeded:
        lines += ["*INITIAL CONDITIONS,TYPE=SOLUTION"]
        for ip in range(1,9):
            lines += [f"2,{ip},.002,0.,0.,0.,0.,0.", "0."]
    lines += ["*AMPLITUDE,NAME=HOLD", "0.,0.,.1,1." if tension else "0.,1.,.1,1.",
              "*STEP,INC=1000", "*DYNAMIC,EXPLICIT,DIRECT", ".001,.1"]
    lines += (["*BOUNDARY,AMPLITUDE=HOLD", "RIGHTEND,1,1,.006"] if tension else
              ["*DLOAD,AMPLITUDE=HOLD", "EALL,GRAV,9.81,0.,-1.,0."])
    return lines + ["*NODE PRINT,NSET=NALL", "U,V", "*NODE FILE", "U,V", "*END STEP"]


def nodal_fields(path, nodes):
    fields, times, current = {"U":[], "V":[]}, [], None
    for line in Path(path).read_text().splitlines():
        name = "U" if "displacements (" in line else "V" if "velocities (" in line else None
        if name:
            current = {}
            fields[name].append(current)
            if name == "U":
                times.append(float(line.split()[-1]))
        elif current is not None:
            row = line.split()
            if len(row) == 4 and row[0].isdigit():
                node = int(row[0])
                if node in current:
                    raise ValueError("duplicate nodal record")
                current[node] = list(map(float,row[1:]))
    out = []
    for name in ("U", "V"):
        if len(fields[name]) != len(times) or not times:
            raise ValueError("missing nodal output frames")
        if any(set(frame) != set(range(1,nodes+1)) for frame in fields[name]):
            raise ValueError("incomplete nodal output")
        values = np.array([[frame[n] for n in range(1,nodes+1)] for frame in fields[name]])
        if not np.isfinite(values).all():
            raise ValueError("nonfinite nodal output")
        out.append(values)
    return np.array(times), *out


def ledger(directory):
    records = {name:[] for name in "DSH"}
    for line in Path(directory,"job.erosion").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        row = line.split()
        if len(row) != 10 or row[0] not in records:
            raise ValueError("invalid erosion record")
        values = list(map(float,row[1:]))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite erosion record")
        records[row[0]].append(values)
    for name in records:
        keys = [tuple(r[:2]) if name == "S" else (r[0],r[1],r[3]) for r in records[name]]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate erosion record")
    return records


def complete(records, count=100, end=.1):
    states = records["S"]
    assert len(states) == count, f"expected {count} accepted states, got {len(states)}"
    assert abs(states[-1][2]-end) < 1e-12, "incomplete time interval"
    assert all(b[2] > a[2] for a,b in zip(states,states[1:])), "nonmonotone accepted times"


def freefall_error(directory, records):
    t,u,v = nodal_fields(Path(directory,"job.dat"),16)
    assert len(records["D"]) == 1 and len(t) == len(records["S"])
    event = records["D"][0]
    start = int(event[1])-1
    assert event[3] == 2 and abs(t[start]-event[2]) < 1e-12
    dt = t[start:]-t[start]
    uy,vy = u[:,8:16,1].mean(axis=1), v[:,8:16,1].mean(axis=1)
    return max(abs(uy[start:]-(uy[start]+vy[start]*dt-4.905*dt**2))), max(abs(vy[start:]-(vy[start]-9.81*dt)))


def balance(directory, records):
    _,_,v = nodal_fields(Path(directory,"job.dat"),16)
    event = records["D"][0]
    frame = int(event[1])-1
    # Independent analytic mass of each regular cube is rho*V=1, split
    # equally among eight nodes. Shared planes receive two contributions.
    original = np.repeat([.125,.25,.25,.125],4)
    removed = np.repeat([0.,.125,.125,0.],4)
    vv = v[frame]
    expected_removed = np.r_[removed.sum(), removed@vv, .5*np.sum(removed[:,None]*vv**2)]
    expected_total = np.r_[original.sum(), original@vv, .5*np.sum(original[:,None]*vv**2)]
    retained = np.array(records["S"][frame][4:])
    deleted = np.array(event[4:])
    assert np.max(abs(deleted-expected_removed)) < 2e-7, "deleted-material balance"
    assert np.max(abs(retained+deleted-expected_total)) < 2e-7, "retained plus deleted balance"


def activity(directory, records, cells=3, step=1):
    xy,blocks = frd_blocks(Path(directory,f"job.erosion.s{step}.frd"))
    nodes = set(range(1,8*cells+1))
    assert set(xy) == nodes, "missing companion mesh nodes"
    frames = sorted(k for name,k in blocks if name == "STATUS")
    assert len(frames) == len(records["S"]), "missing activity frames"
    event = (records["D"] or records["H"])[0]
    for index,k in enumerate(frames):
        state = records["S"][index]
        deleted = state[2] >= event[2]-1e-12
        for name in ("DISP","VELO","STATUS","DELTIME","DELSTEP","DELINC","FAILVAL","FAILCODE"):
            values = blocks[name,k]
            assert set(values) == nodes and np.isfinite(list(values.values())).all()
        for node in nodes:
            failed = (node-1)//8+1 == int(event[3]) and deleted
            assert blocks["STATUS",k][node] == [0. if failed else 1.]
            if failed:
                assert abs(blocks["DELTIME",k][node][0]-event[2]) < 1e-7
                assert blocks["DELSTEP",k][node] == [event[0]]
                assert blocks["DELINC",k][node] == [event[1]]
    dat_events = [s.split()[2:] for s in Path(directory,"job.dat").read_text().splitlines() if s.startswith("# EROSION")]
    assert len(dat_events) == len(records["D"])
    for a,b in zip(dat_events,records["D"]):
        assert np.allclose(list(map(float,a)),b,rtol=1e-13,atol=1e-13)
    return blocks


def criterion_case(name):
    if name == "principal":
        return cube()
    if name == "rotated_principal":
        lines = cube()
        i,j = lines.index("*BOUNDARY"),lines.index("*STEP,INC=10000")
        lines[i:j] = ["*BOUNDARY","NALL,1,3,0."]
        lines[lines.index("*STEP,INC=10000")] = "*STEP,INC=10000,NLGEOM"
        i,j = lines.index("*BOUNDARY,AMPLITUDE=RAMP"),lines.index("*NODE PRINT,NSET=NALL")
        values = ["*BOUNDARY,AMPLITUDE=RAMP"]
        # F = R(90 degrees) diag(1.002,1,1). Green strain has maximum
        # (1.002^2-1)/2 = .002002; infinitesimal strain would miss failure.
        for n,(x,y,z) in enumerate(NODES,1):
            values += [f"{n},1,1,{-y-x}",f"{n},2,2,{1.002*x-y}",f"{n},3,3,0."]
        lines[i:j] = values
        return lines
    if name == "jacobian":
        lines = cube("JACOBIAN")
        lines[lines.index(".001,1.0,0.")] = ".2,1.,0."
        lines[lines.index("0.,0.,.1,1.")] = "0.,0.,.000999,0.,.001,1.,.1,1."
        return [line.replace(",1,1,.002",",1,1,-1.2") for line in lines]
    fraction = 1e-15 if name == "tiny_fraction" else .5 if name == "half_pass" else .75 if name == "half_hold" else 1.
    lines = cube("PEEQ",fraction)
    seed = ["*INITIAL CONDITIONS,TYPE=SOLUTION"]
    for ip in range(1,9):
        value = 0. if name == "tiny_fraction" else .001 if name == "strict" else .002 if ip <= 4 else 0.
        seed += [f"1,{ip},{value},0.,0.,0.,0.,0.","0."]
    index = lines.index("*BOUNDARY")
    lines[index:index] = seed
    return [line.replace(",1,1,.002",",1,1,0.") for line in lines]


def run(root, patched, stock=None, *, cached_mass=None):
    outcomes = []

    def check(name, function):
        try:
            detail = function()
            status = "pass"
        except (AssertionError, OSError, ValueError, KeyError, IndexError) as error:
            status,detail = "fail", str(error) or "acceptance assertion failed"
        outcomes.append(Outcome("erosion/"+name,status,f"{detail}; see {root}/{name}"))

    def execute(name, lines, count=100, end=.1):
        directory = stage(root,name,"patched",lines)
        assert run_ccx(patched,directory,timeout=60) == 0, "solver did not complete"
        records = ledger(directory)
        complete(records,count,end)
        return directory,records

    for name in ("principal","rotated_principal","half_pass","half_hold","tiny_fraction","strict","jacobian"):
        def test(name=name):
            d,r = execute(name,criterion_case(name))
            deletes = name in ("principal","rotated_principal","half_pass","jacobian")
            assert len(r["D"]) == int(deletes)
            if deletes:
                assert r["S"][-1][3:5] == [0.,0.], "complete retirement"
                blocks = activity(d,r,cells=1)
            else:
                assert all(np.allclose(s[3:5],[1.,1.]) for s in r["S"])
            if name in ("half_pass","jacobian"):
                assert r["D"][0][1] == 1
            if name == "principal":
                assert 49 <= r["D"][0][1] <= 51
            if name == "rotated_principal":
                assert r["D"][0][1] == 100
                assert abs(blocks["FAILVAL",99][1][0]-.002002) < 1e-9
            return f"100 accepted states; {len(r['D'])} irreversible deletion(s)"
        check(name,test)

    for name,seeded,tension in (("seeded_fall",True,False),("plastic_fall",False,False),("tension",False,True)):
        def test(name=name,seeded=seeded,tension=tension):
            d,r = execute(name,bridge(seeded,tension))
            assert len(r["D"]) == 1 and r["S"][-1][3] == 2
            balance(d,r)
            blocks = activity(d,r)
            if tension:
                _,u,_ = nodal_fields(Path(d,"job.dat"),16)
                n = int(r["D"][0][1])
                eps = np.zeros((n,6))
                eps[:,0] = u[:n,8:12,0].mean(axis=1)-u[:n,4:8,0].mean(axis=1)
                replay = drive(MohrCoulomb(1000.,.25,30.,30.,.1),eps,peeq_rule="multipliers")
                peeq = [row[1] for row in replay]
                assert peeq[-2] < .0001 < peeq[-1], "not the first independent PEEQ crossing"
                assert abs(blocks["FAILVAL",n-1][9][0]-peeq[-1]) < 1e-9
                gap = u[-1,8:12,0].mean()-u[-1,4:8,0].mean()
                assert gap > .005, "halves did not separate"
                return f"independent PEEQ first crosses at increment {n}; gap {gap:.6g}; mass/P/KE balance"
            du,dv = freefall_error(d,r)
            assert du < 1e-7 and dv < 2e-7, f"free-fall errors U={du}, V={dv}"
            if not seeded:
                assert r["D"][0][1] > 1, "must fail from zero initial plastic state"
            return f"free-fall errors U={du:.2e}, V={dv:.2e}; independent mass/P/KE balance"
        check(name,test)

    def restart():
        first = bridge()
        first[first.index(".001,.1")] = ".001,.05"
        first.insert(first.index("*NODE PRINT,NSET=NALL"),"*RESTART,WRITE")
        second = ["*STEP,INC=1000","*DYNAMIC,EXPLICIT,DIRECT",".001,.05",
                  "*NODE PRINT,NSET=NALL","U,V","*NODE FILE","U,V","*END STEP"]
        full,_ = execute("restart_continuous",first+second)
        write,_ = execute("restart_write",first,50,.05)
        read = stage(root,"restart","patched",["*RESTART,READ"]+second)
        shutil.copyfile(Path(write,"job.rout"),Path(read,"job.rin"))
        assert run_ccx(patched,read,timeout=60) == 0
        r = ledger(read)
        complete(r,50,.1)
        assert len(r["H"]) == 1 and not r["D"], "history missing or deleted twice"
        _,uf,vf = nodal_fields(Path(full,"job.dat"),16)
        _,ur,vr = nodal_fields(Path(read,"job.dat"),16)
        assert np.array_equal(uf[-50:],ur) and np.array_equal(vf[-50:],vr)
        activity(read,r,step=2)
        activated = second.copy()
        i = activated.index("*NODE PRINT,NSET=NALL")
        activated[i:i] = ["*MODEL CHANGE,TYPE=ELEMENT,ADD","BRIDGE"]
        d = stage(root,"reactivation","patched",first+activated)
        assert run_ccx(patched,d,timeout=60) == 201
        assert "cannot be reactivated" in Path(d,"ccx.log").read_text()
        return "restart equals uninterrupted U/V exactly; metadata persists; reactivation rejected"
    check("restart",restart)

    for name in ("implicit","automatic","fraction","nan","type","density"):
        def reject(name=name):
            lines = cube()
            if name == "implicit":
                lines[lines.index("*DYNAMIC,EXPLICIT,DIRECT")] = "*STATIC,DIRECT"
            elif name == "automatic":
                lines[lines.index("*DYNAMIC,EXPLICIT,DIRECT")] = "*DYNAMIC,EXPLICIT"
            elif name in ("fraction","nan"):
                lines[lines.index(".001,1.0,0.")] = ".001,1.1,0." if name == "fraction" else "NaN,1.,0."
            elif name == "type":
                lines[lines.index("*ELEMENT,TYPE=C3D8,ELSET=EALL")] = "*ELEMENT,TYPE=C3D8R,ELSET=EALL"
            else:
                lines[lines.index("*DENSITY")+1] = "-1."
            d = stage(root,"reject_"+name,"patched",lines)
            assert run_ccx(patched,d,timeout=30) == 201
            assert "*ERROR" in Path(d,"ccx.log").read_text()
            return "unsupported or invalid input rejected"
        check("reject_"+name,reject)

    if cached_mass:
        try:
            d = stage(root,"cached_mass","control",bridge())
            rc = run_ccx(cached_mass,d,timeout=60)
            r = ledger(d)
            complete(r)
            du,dv = freefall_error(d,r)
            demonstrated = rc == 0 and du > .001 and dv > .01
            detail = f"disabled diagonal update: free-fall errors U={du:.3g}, V={dv:.3g}"
        except (OSError,ValueError,AssertionError,KeyError,IndexError) as error:
            demonstrated,detail = False,str(error)
        outcomes.append(Outcome("erosion/cached_mass","ctrl" if demonstrated else "noctrl",detail))
    return outcomes


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(arg.split("=",1) for arg in sys.argv[2:])
    if "patched" not in args or set(args)-{"patched","cached_mass"}:
        sys.exit(__doc__)
    results = run(sys.argv[1],args["patched"],cached_mass=args.get("cached_mass"))
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}",flush=True)
    sys.exit(any(result.status in FAILING for result in results))
