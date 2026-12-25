"""Keep a descending equilibrium branch across a native restart.

The nonlinear spring has F=1 at u=.01 and F=0 at u=.03. Restart at
u=.015, F=.75 and continue toward u=.02, F=.5. The same solver without
the saved direction reverses toward u=.01. A second, unloaded spring
checks DOF remapping without changing the analytic arc length.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import struct

import numpy as np

from common import Outcome, run_ccx, stage
import riks
from riks_plateau import cutoff, fields


@contextmanager
def direction_files(source, destination):
    values = {"CCX_RIKS_DIRECTION_IN": source, "CCX_RIKS_DIRECTION_OUT": destination}
    saved = {key: os.environ.get(key) for key in values}
    try:
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def model():
    return ["*NODE,NSET=NALL", "1,0.,0.,0.", "2,1.,0.,0.", "3,2.,0.,0.", "4,3.,0.,0.",
            "*ELEMENT,TYPE=SPRINGA,ELSET=SOFT", "1,1,2",
            "*ELEMENT,TYPE=SPRINGA,ELSET=LINEAR", "2,3,4", "*BOUNDARY",
            "1,1,3,0.", "2,2,3,0.", "3,1,3,0.", "4,2,3,0.",
            "*SPRING,ELSET=SOFT,NONLINEAR", "", "-2.,-.04", "0.,0.", "1.,.01", "0.,.03", "-1.,.05",
            "*SPRING,ELSET=LINEAR", "", "100."]


def step(arc):
    return ["*STEP,NLGEOM,INC=100", "*STATIC,RIKS", f".001,{arc:.17g},1.e-10,.001,0.",
            *riks.FIELD, "*CLOAD", "2,1,1.", "*NODE PRINT,NSET=NALL", "U",
            "*NODE FILE,NSET=NALL", "U", "*RESTART,WRITE,OVERLAY", "*END STEP"]


def check_path(directory, rc, *, restart=False, reverse=False):
    initial = (.015, 0., 0.) if restart else (0., 0., 0.)
    history, _ = riks.complete(directory, rc, .005 if restart else .015,
                               step=2 if restart else 1, initial_displacement=initial)
    displacement = history[:, 6]
    force = np.where(displacement <= .01, 100*displacement, 1.5-50*displacement)
    mapped = .75+.25*history[:, 3] if restart else history[:, 3]
    if np.max(np.abs(force-mapped)) > 1.e-11:
        raise ValueError("spring force does not balance the mapped physical load")
    idle = riks.nodal_output(directory, node=4)
    if idle.shape != (len(history), 3) or not np.isfinite(idle).all() or np.max(np.abs(idle)) > 1.e-13:
        raise ValueError("unloaded free spring moved or has incomplete output")
    expected = .01 if reverse else .02 if restart else .015
    if abs(displacement[-1]-expected) > 1.e-12:
        raise ValueError(f"wrong branch: terminal displacement {displacement[-1]}")
    return f"{len(history)} states, u={displacement[-1]:.6g}, F={mapped[-1]:.6g}; analytic equilibrium and arc pass"


def run(root, patched, stock=None):
    outcomes = []

    def execute(name, source=None, checkpoint=None):
        directory = Path(stage(root, name, "patched", (["*RESTART,READ"] if checkpoint else model())+
                               step(.005 if checkpoint else .015))).resolve()
        if checkpoint:
            shutil.copyfile(checkpoint, directory/"job.rin")
        with direction_files(source, directory/"job.rdir"):
            rc = run_ccx(patched, str(directory), timeout=60)
        return directory, rc

    prefix, rc = execute("prefix")
    try:
        detail = check_path(prefix, rc)
        if not (prefix/"job.rout").stat().st_size:
            raise ValueError("missing native restart")
        raw = (prefix/"job.rdir").read_bytes()
        magic, count, width = struct.unpack("=8sQI", raw[:20])
        if magic != b"CCXDIR2\0" or count != 2 or width not in (4, 8) or len(raw) != 20+count*(width+16):
            raise ValueError("invalid saved direction layout")
        ids = np.frombuffer(raw, dtype=f"i{width}", count=count, offset=20).copy()
        previous = np.frombuffer(raw, dtype="f8", count=count, offset=20+count*width).copy()
        values = np.frombuffer(raw, dtype="f8", count=count, offset=20+count*(width+8)).copy()
        if not np.isfinite(previous).all() or not np.isfinite(values).all():
            raise ValueError("nonfinite saved state")
        outcomes.append(Outcome("riks_restart_prefix", "pass", detail))
    except (OSError, ValueError, struct.error) as error:
        return [Outcome("riks_restart_prefix", "fail", str(error))]

    def payload(ids=ids, previous=previous, values=values):
        return raw[:20]+ids.tobytes()+previous.tobytes()+values.tobytes()

    permuted = prefix/"permuted.rdir"
    permuted.write_bytes(payload(ids[::-1], previous[::-1], values[::-1]))
    for name, source, reverse in (("restored", prefix/"job.rdir", False),
                                   ("permuted", permuted, False), ("unseeded", None, True)):
        directory, rc = execute(name, source, prefix/"job.rout")
        try:
            detail = check_path(directory, rc, restart=True, reverse=reverse)
            outcomes.append(Outcome("riks_restart_"+name, "ctrl" if reverse else "pass", detail))
        except (OSError, ValueError) as error:
            outcomes.append(Outcome("riks_restart_"+name, "fail", str(error)))

    bad_ids = ids.copy(); bad_ids[1] = ids[0]
    missing_id = ids.copy(); missing_id[0] += 10000
    bad_state = values.copy(); bad_state[0] += .001
    nan_previous = previous.copy(); nan_previous[0] = np.nan
    nan_values = values.copy(); nan_values[0] = np.nan
    invalid = {
        "truncated": (raw[:-1], "truncated or extended"),
        "extended": (raw+b"x", "truncated or extended"),
        "magic": (b"BADMAGIC"+raw[8:], "incompatible"),
        "count": (struct.pack("=8sQI", magic, count+1, width)+raw[20:], "incompatible"),
        "width": (struct.pack("=8sQI", magic, count, 8 if width == 4 else 4)+raw[20:], "incompatible"),
        "duplicate": (payload(ids=bad_ids), "duplicate"),
        "dof": (payload(ids=missing_id), "DOFs changed"),
        "state": (payload(values=bad_state), "does not match restart displacement"),
        "nan_direction": (payload(previous=nan_previous), "nonfinite"),
        "nan_state": (payload(values=nan_values), "nonfinite"),
        "zero": (payload(previous=np.zeros_like(previous)), "zero continuation direction"),
    }
    for name, (data, diagnostic) in invalid.items():
        source = prefix/(name+".rdir"); source.write_bytes(data)
        directory, rc = execute("reject_"+name, source, prefix/"job.rout")
        log = (directory/"ccx.log").read_text()
        error = "*ERROR in STATIC,RIKS: "
        rejected = rc == 201 and any(error in line and diagnostic in line for line in log.splitlines())
        if len(riks.history(directory)):
            rejected = False
        outcomes.append(Outcome("riks_restart_reject_"+name, "ctrl" if rejected else "fail",
                                f"exit {rc}; expected direction-input rejection: {diagnostic}"))
    outcomes.extend(material_restarts(root, patched))
    return outcomes


def material_restarts(root, patched):
    """Check native plastic history at every point across a descending restart."""
    outcomes = []
    for psi in (10., 30.):
        prefix = None
        initial_force = None
        previous_peeq = None
        for resumed in (False, True):
            name = f"mc_psi{psi:g}_"+("restored" if resumed else "prefix")
            if resumed and prefix is None:
                outcomes.append(Outcome("riks_restart_"+name, "fail", "prefix failed"))
                continue
            lines = riks.mc_deck(psi)
            if resumed:
                lines = ["*RESTART,READ"]+lines[lines.index("*STEP,INC=1000"):]
                lines[lines.index("*STATIC,RIKS")+1] = ".00001,.0005,1.e-8,.00001,0."
                # Aim above the saved load so the descending branch needs a
                # negative new factor, preserving the positive displacement.
                lines[lines.index("*CLOAD")+1] = "2,1,2."
            else:
                lines[lines.index("*STATIC,RIKS")+1] = ".00001,.0015,1.e-8,.00001,0."
            lines.insert(lines.index("*END STEP"), "*RESTART,WRITE,OVERLAY")
            directory = Path(stage(root, name, "patched", lines)).resolve()
            if resumed:
                shutil.copyfile(prefix/"job.rout", directory/"job.rin")
            with cutoff(None), direction_files(prefix/"job.rdir" if resumed else None, directory/"job.rdir"):
                rc = run_ccx(patched, str(directory), timeout=60)
            try:
                history, _ = riks.complete(directory, rc, .0005 if resumed else .0015,
                                           step=2 if resumed else 1,
                                           initial_displacement=(.0015 if resumed else 0., 0., 0.))
                field_history = history.copy()
                if resumed:
                    field_history[:, 2] += .0015  # DAT uses total time; RIKS records step arc.
                stress, peeq = fields(directory, field_history, 8)
                expected_stress, expected_peeq = riks.mc_reference(history[:, 6], psi)
                stress_error = np.max(np.abs(stress-expected_stress[:, None, :]))
                peeq_error = np.max(np.abs(peeq-expected_peeq[:, None]))
                mapped = initial_force+(2.-initial_force)*history[:, 3] if resumed else history[:, 3]
                if stress_error > 1.e-5 or peeq_error > 1.e-8 or np.max(np.abs(stress[:, :, 0]-mapped[:, None])) > 1.e-5:
                    raise ValueError(f"independent stress/history or force check failed: {stress_error}, {peeq_error}")
                initial = previous_peeq if resumed else np.zeros((1, 8))
                if np.min(np.diff(np.vstack((initial, peeq)), axis=0)) < -1.e-10:
                    raise ValueError("PEEQ decreases across native restart")
                if resumed and (not (history[:, 3] < 0.).all() or abs(history[-1, 6]-.002) > 1.e-12):
                    raise ValueError("descending branch was not preserved")
                if not resumed:
                    if not (directory/"job.rout").stat().st_size or not (directory/"job.rdir").stat().st_size:
                        raise ValueError("missing paired checkpoint")
                    prefix, initial_force, previous_peeq = directory, history[-1, 3], peeq[-1:]
                detail = f"{len(history)} states, all 8 points; stress {stress_error:.3g}, PEEQ {peeq_error:.3g}; independent force and history checks pass"
                outcomes.append(Outcome("riks_restart_"+name, "pass", detail))
            except (OSError, ValueError, IndexError) as error:
                outcomes.append(Outcome("riks_restart_"+name, "fail", str(error)))
    return outcomes
