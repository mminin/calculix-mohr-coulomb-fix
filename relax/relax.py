#!/usr/bin/env python3
"""FLAC-style explicit dynamic relaxation for 2D plane-strain CalculiX decks (issue 023, stage 1).

usage: relax.py DECK.inp LIBRARY.so [--increments N] [--tol 1e-5] [--alpha 0.8] [--maxsteps 200000]
                [--out DIR] [--monitor NODE] [--threads 8] [--continue-unbalanced]

LIBRARY is built by `relax.py build SRC OUT.so` from a patched CalculiX source directory (mohrcoulomb.f,
ident.f, the eigenvalue routine, mccutoff.c) plus relax/core.c. The tension cut-off is configured from the
environment exactly as for ccx (CCX_MC_TCUT_RATIO / CCX_MC_TCUT).
"""
import argparse
import ctypes as ct
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deck as deckmod  # noqa: E402
import fem  # noqa: E402


def build(source, output, target=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if target is None:
        target = "2.21" if (source / "rs.f").exists() and not (source / "eigsymd.f").exists() else "master"
    eigen = "eigsymd.f" if target == "master" else "rs.f"
    files = [source / "mohrcoulomb.f", source / "ident.f", source / eigen]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        objs = []
        for c in [source / "mccutoff.c", HERE / "core.c"]:
            if c.exists():
                o = Path(tmp) / (c.stem + ".o")
                subprocess.run(shlex.split(os.environ.get("CC", "gcc")) + ["-DARCH=Linux", "-fPIC", "-O2", "-fopenmp",
                               f"-I{source}", "-c", str(c), "-o", str(o)], check=True)
                objs.append(str(o))
        subprocess.run(["gfortran", "-std=legacy", "-shared", "-fPIC", "-O2", "-fopenmp", "-frecursive", "-o", str(output),
                        *map(str, files), *objs, "-llapack", "-lblas", "-lpthread"], check=True)
    return str(output)


class Amplitude:
    def __init__(self, deck):
        self.table = deck.amplitudes

    def __call__(self, name, t):
        if name is None:
            return None
        times, values = self.table[name]
        return float(np.interp(t, times, values))


class Model:
    def __init__(self, deck, library, threads=8):
        self.deck = deck
        ids = sorted(deck.nodes)
        self.node_index = {n: i for i, n in enumerate(ids)}
        self.node_ids = np.array(ids)
        self.xy = np.array([deck.nodes[n] for n in ids])
        eids = sorted(deck.elements)
        types = {deck.elements[e][0] for e in eids}
        if len(types) != 1:
            raise ValueError("one element type per model")
        self.etype = types.pop()
        self.element_ids = np.array(eids)
        self.element_index = {e: i for i, e in enumerate(eids)}
        self.conn = np.array([[self.node_index[n] for n in deck.elements[e][1]] for e in eids], dtype=np.int32)
        self.npe = self.conn.shape[1]
        # sections
        self.emat_name = [None] * len(eids)
        thickness = np.ones(len(eids))
        for elset, mat, t in deck.sections:
            for e in deck.elsets[elset]:
                i = self.element_index[e]
                self.emat_name[i] = mat
                thickness[i] = t
        if any(m is None for m in self.emat_name):
            raise ValueError("element without a section")
        self.matnames = sorted(set(self.emat_name))
        self.emat = np.array([self.matnames.index(m) for m in self.emat_name], dtype=np.int32)
        self.B, vol, self.Nq = fem.geometry(self.xy[self.conn], self.etype, 1.0)
        self.vol = vol * thickness[:, None]
        self.thickness = thickness
        self.nq = self.B.shape[1]
        self.nn = len(ids)
        # initial stress: first layer of the expanded element's points (identical layers in plane strain)
        self.sig0 = np.zeros((len(eids), self.nq, 6))
        for e, pts in deck.stress0.items():
            i = self.element_index[e]
            for q in range(self.nq):
                if q + 1 in pts:
                    self.sig0[i, q] = pts[q + 1]
        self.state = np.zeros((len(eids), self.nq, 7))
        self.stress = self.sig0.copy()
        self.u = np.zeros(2 * self.nn)
        self.v = np.zeros(2 * self.nn)
        self.fixed = np.zeros(2 * self.nn, dtype=np.int32)
        for nodes, first, last, value in deck.boundaries:
            for n in nodes:
                for d in range(first, last + 1):
                    if d > 2:
                        continue
                    k = 2 * self.node_index[n] + d - 1
                    self.fixed[k] = 1
                    self.u[k] = value
        self.amp = Amplitude(deck)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.threads = threads
        P = lambda t: np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")
        f64, i32 = P(np.float64), P(np.int32)
        self.lib.relax.argtypes = [ct.c_int] * 4 + [i32, f64, f64, i32, i32, f64, f64, f64, f64, f64, f64, f64,
                                                     f64, f64, i32, f64, ct.c_double, ct.c_double, ct.c_int, ct.c_int,
                                                     ct.c_int, f64, ct.c_int, f64, ct.c_int]
        self.lib.relax.restype = ct.c_int
        self.lib.evaluate.argtypes = [ct.c_int] * 4 + [i32, f64, f64, i32, i32, f64, f64, f64, f64, f64, f64,
                                                        f64, ct.c_int]
        self.loads = {}          # key -> (vector index list, values array) built per step

    # ---- materials at a temperature
    def materials(self, temperature):
        elcon = np.zeros((len(self.matnames), 5))
        plcon = np.zeros((len(self.matnames), 802))
        mtype = np.zeros(len(self.matnames), dtype=np.int32)
        props = []
        for i, name in enumerate(self.matnames):
            p = self.deck.material_at(name, temperature)
            props.append(p)
            elcon[i, :2] = p["E"], p["nu"]
            if p["mc"]:
                s1, s2 = math.sin(math.radians(p["phi"])), math.sin(math.radians(p["psi"]))
                elcon[i, 2:] = (1 + s1) / (1 - s1), (1 + s2) / (1 - s2), 1.0 if p["hyperbolic"] else 0.0
                for k, (peeq, c) in enumerate(p["hardening"]):
                    plcon[i, 2 * k], plcon[i, 2 * k + 1] = peeq, c
                plcon[i, 800] = len(p["hardening"])
                mtype[i] = 1
        return elcon, plcon, mtype, props

    def masses(self, props, alpha=0.8, safety=1.1):
        """Gershgorin masses for a unit step: local damping can add alpha*|F| in the direction of F, so the
        effective stiffness reaches (1+alpha) K and the stable mass is (1+alpha)/4 times the row sum."""
        D = np.array([fem.elastic_D(props[m]["E"], props[m]["nu"]) for m in self.emat])
        rows = fem.stiffness_rowsums(self.B, self.vol, D)
        mass = np.zeros(2 * self.nn)
        np.add.at(mass, (2 * self.conn[:, :, None] + np.arange(2)).reshape(len(self.conn), -1), rows)
        return mass * safety * (1.0 + alpha) / 4.0

    # ---- external loads
    def load_vectors(self, step, previous):
        """Return list of (vector, amplitude name or None, start vector) for this step; previous: dict key->end vector."""
        out, ends = {}, {}
        for n, dof, value, amp in step["cload"]:
            key = ("C", n, dof)
            vec = np.zeros(2 * self.nn)
            vec[2 * self.node_index[n] + dof - 1] = value
            out[key] = (vec, amp)
        for kind, elems, value, direction, amp in step["dload"]:
            for e in elems:
                i = self.element_index[e]
                vec = np.zeros(2 * self.nn)
                if kind == "GRAV":
                    rho = self.deck.material_at(self.emat_name[i], 0.0)["density"]
                    f = np.einsum("q,qa->a", self.vol[i], self.Nq)[:, None] * rho * value * direction[None, :]
                else:
                    f = fem.face_load(self.xy[self.conn[i]], self.etype, int(kind[1]), value, self.thickness[i])
                idx = (2 * self.conn[i][:, None] + np.arange(2)).ravel()
                np.add.at(vec, idx, f.ravel())
                out[(kind, e)] = (vec, amp)
        return out

    def fext_at(self, active, t):
        f = np.zeros(2 * self.nn)
        for key, (vec, amp, start, period) in active.items():
            if amp is not None:
                f += vec * self.amp(amp, t)
            elif start is not None:
                w = min(t / period, 1.0) if period > 0 else 1.0
                f += start + (vec - start) * w
            else:
                f += vec
        return f

    # ---- native calls
    def relax(self, fext, mats, mass, alpha, tol, minsteps, maxsteps, every=100, maxhist=100000, commit=True):
        elcon, plcon, mtype = mats
        stateini = self.state if commit else self.state.copy()
        hist = np.zeros(4 * maxhist)
        stats = np.zeros(8)
        steps = self.lib.relax(len(self.conn), self.npe, self.nq, self.nn, self.conn, np.ascontiguousarray(self.B),
                               np.ascontiguousarray(self.vol), self.emat, mtype, np.ascontiguousarray(elcon),
                               np.ascontiguousarray(plcon), np.ascontiguousarray(self.sig0), stateini, self.state,
                               self.stress, self.u, self.v, mass, self.fixed, np.ascontiguousarray(fext), alpha, tol, minsteps,
                               maxsteps, every, hist, maxhist, stats, self.threads)
        nh = int(stats[6])
        return steps, stats, hist[:4 * nh].reshape(nh, 4)

    def internal_force(self, mats):
        elcon, plcon, mtype = mats
        fint = np.zeros(2 * self.nn)
        stress = self.stress.copy()
        self.lib.evaluate(len(self.conn), self.npe, self.nq, self.nn, self.conn, np.ascontiguousarray(self.B),
                          np.ascontiguousarray(self.vol), self.emat, mtype, np.ascontiguousarray(elcon),
                          np.ascontiguousarray(plcon), np.ascontiguousarray(self.sig0), self.state, stress, self.u,
                          fint, self.threads)
        return fint, stress


def step_temperature(model, step, t_prev):
    if not step["temperature"]:
        return t_prev
    values = {v for _, v, _ in step["temperature"]}
    amps = {a for _, _, a in step["temperature"]}
    if len(values) != 1:
        raise ValueError("non-uniform temperature is not supported")
    value = values.pop()
    amp = amps.pop()
    if amp is not None:
        times, vals = model.deck.amplitudes[amp]
        if np.ptp(vals) > 0:
            raise ValueError("time-varying temperature is not supported")
        value *= vals[0]
    return value


def run(deckpath, library, increments=None, tol=1e-5, alpha=0.8, maxsteps=200000, minsteps=10, out=None,
        monitor=None, threads=None, continue_unbalanced=False, log=print, snapshot=None, commit=True, times=None):
    """times: optional increment ends for the last step, as fractions of its period (ascending, ending at 1)."""
    deck = deckmod.Deck(deckpath)
    model = Model(deck, library, 1)
    model.threads = threads if threads else max(1, min(16, len(model.conn) * model.nq // 4000))
    temps = set(deck.temperature0.values())
    temperature = temps.pop() if len(temps) == 1 else 0.0
    active, previous_end = {}, {}
    results = []
    t0 = time.time()
    stopped = False
    for si, step in enumerate(deck.steps, start=1):
        if step["procedure"] != "STATIC":
            raise ValueError("only *STATIC steps")
        initial, period = step["controls"][0], step["controls"][1] if len(step["controls"]) > 1 else 1.0
        temperature = step_temperature(model, step, temperature)
        elcon, plcon, mtype, props = model.materials(temperature)
        mats = (elcon, plcon, mtype)
        mass = model.masses(props, alpha)
        # loads: keep previous loads at their end values unless redefined
        new = model.load_vectors(step, previous_end)
        for key in list(active):
            vec, amp, start, per = active[key]
            active[key] = (previous_end[key], None, None, 0.0)
        for key, (vec, amp) in new.items():
            start = previous_end.get(key, np.zeros_like(vec))
            active[key] = (vec, amp, start if amp is None else None, period)
        n = increments if increments else max(1, min(200, int(math.ceil(period / initial - 1e-9))))
        ends = [period * k / n for k in range(1, n + 1)]
        if times and si == len(deck.steps):
            ends = [period * float(x) for x in times]
            n = len(ends)
        # equilibrium of the starting state under the loads at step time 0
        fint0, _ = model.internal_force(mats)
        f0 = model.fext_at(active, 0.0)
        free = model.fixed == 0
        r0 = np.abs((f0 - fint0)[free]).max() if free.any() else 0.0
        log(f"step {si}: T={temperature}, {n} increments, start imbalance max {r0:.4g} N "
            f"(mean |f_int| {np.linalg.norm(fint0.reshape(-1, 2), axis=1).mean():.4g})")
        for k in range(1, n + 1):
            t = ends[k - 1]
            fext = model.fext_at(active, t)
            s0 = time.time()
            steps, stats, hist = model.relax(fext, mats, mass, alpha, tol, minsteps, maxsteps, commit=commit)
            amps = {name: model.amp(name, t) for name in deck.amplitudes}
            peeq = model.state[:, :, 0]
            rec = {"step": si, "increment": k, "time": t, "amplitudes": amps, "relax_steps": steps,
                   "ratio": stats[0], "max_unbalanced": stats[1], "kinetic": stats[2], "failed_returns": int(stats[3]),
                   "converged": bool(stats[4]), "mean_fint": stats[5], "max_peeq": float(peeq.max()),
                   "plastic_points": int((peeq > 0).sum()), "seconds": time.time() - s0,
                   "max_u": float(np.abs(model.u).max())}
            if monitor is not None:
                i = model.node_index[monitor]
                rec["monitor_u"] = [float(model.u[2 * i]), float(model.u[2 * i + 1])]
            results.append(rec)
            log(f"  inc {k}/{n} t={t:.6g} steps {steps} ratio {stats[0]:.3e} maxunb {stats[1]:.4g} "
                f"peeq {rec['max_peeq']:.3e} ({rec['plastic_points']} pts) fail {rec['failed_returns']} "
                f"{'OK' if stats[4] else 'NOT EQUILIBRATED'} {rec['seconds']:.1f}s")
            if not stats[4]:
                rec["history_tail"] = hist[-50:].tolist()
                if not continue_unbalanced:
                    stopped = True
                    break
        for key, (vec, amp, start, per) in active.items():
            if amp is not None:
                previous_end[key] = vec * model.amp(amp, period)
            elif start is not None:
                previous_end[key] = vec.copy()
            else:
                previous_end[key] = vec.copy()
        if snapshot is not None and not stopped:
            snapshot.append((model.u.copy(), model.stress.copy()))
        if stopped:
            break
    summary = {"deck": str(deckpath), "increments": results, "completed": not stopped, "commit_every_step": commit,
               "wall_seconds": time.time() - t0, "tol": tol, "alpha": alpha}
    if out:
        write_output(model, out, summary)
    return model, summary


def write_output(model, out, summary):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    np.savetxt(out / "nodes.csv", np.column_stack([model.node_ids, model.xy, model.u.reshape(-1, 2),
                                                   model.v.reshape(-1, 2)]),
               delimiter=",", header="node,x,y,ux,uy,vx,vy", comments="")
    centroids = np.einsum("qa,eak->eqk", model.Nq, model.xy[model.conn]).reshape(-1, 2)
    np.savetxt(out / "points.csv", np.column_stack([np.repeat(model.element_ids, model.nq),
                                                    np.tile(np.arange(1, model.nq + 1), len(model.element_ids)),
                                                    centroids, model.stress.reshape(-1, 6), model.state[:, :, 0].ravel()]),
               delimiter=",", header="element,ip,x,y,sxx,syy,szz,sxy,sxz,syz,peeq", comments="")
    try:
        plot(model, out / "state.png", summary)
    except Exception as error:  # plotting is a convenience only
        (out / "plot_error.txt").write_text(str(error))


def plot(model, path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = np.einsum("qa,eak->eqk", model.Nq, model.xy[model.conn]).reshape(-1, 2)
    peeq = model.state[:, :, 0].ravel()
    v = model.v.reshape(-1, 2)
    speed = np.linalg.norm(v, axis=1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(model.xy[:, 0], model.xy[:, 1], s=1, color="#cccccc")
    yl = peeq > 0
    sc = ax.scatter(pts[yl, 0], pts[yl, 1], c=peeq[yl], s=8, cmap="viridis")
    if yl.any():
        fig.colorbar(sc, ax=ax, label="PEEQ")
    if speed.max() > 0:
        top = np.argsort(speed)[-min(len(speed), 300):]
        ax.quiver(model.xy[top, 0], model.xy[top, 1], v[top, 0], v[top, 1], color="#ec4647", scale=None)
    last = summary["increments"][-1] if summary["increments"] else {}
    ax.set_title(f"relaxation end: step {last.get('step')} t={last.get('time', 0):.4g} "
                 f"{'equilibrium' if last.get('converged') else 'NO equilibrium (red: largest velocities)'}")
    ax.set_aspect("equal")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        print(build(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None))
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("deck")
    p.add_argument("library")
    p.add_argument("--increments", type=int)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--alpha", type=float, default=0.8)
    p.add_argument("--maxsteps", type=int, default=200000)
    p.add_argument("--minsteps", type=int, default=10)
    p.add_argument("--out")
    p.add_argument("--monitor", type=int)
    p.add_argument("--threads", type=int)
    p.add_argument("--per-increment", action="store_true",
                   help="return from the increment-start state (backward Euler, as CalculiX's Newton iterations) "
                        "instead of committing the state every pseudo-step (FLAC)")
    p.add_argument("--continue-unbalanced", action="store_true")
    p.add_argument("--times", help="comma-separated increment ends of the last step, as fractions of its period")
    a = p.parse_args()
    _, summary = run(a.deck, a.library, a.increments, a.tol, a.alpha, a.maxsteps, a.minsteps, a.out, a.monitor,
                     a.threads, a.continue_unbalanced, commit=not a.per_increment,
                     times=a.times.split(",") if a.times else None)
    print(json.dumps({k: v for k, v in summary.items() if k != "increments"}, default=float))


if __name__ == "__main__":
    main()
