#!/usr/bin/env python3
"""Independent check of *STATIC, STABILIZE (issue 025) on one C3D8 element.

The element stiffness K (2x2x2 Gauss, isotropic elasticity) and the
unit-density consistent mass M* are computed here from the trilinear shape
functions, independently of CalculiX. With a constant damping factor c the
stabilized static equations of increment n+1 are

    (K + c/dt M*) u_{n+1} = F_{n+1} + c/dt M* u_n,

and the energies are dALLSD = c du'M*du/dt, dALLIE = du'(f_n + f_{n+1})/2
with f = K u. With STABILIZE=fraction the first increment uses the initial
factor c0 = fraction * T * mean|diag K| / mean|diag M*| (free DOFs), and the
factor of the later increments is c = fraction * dALLIE_1 * T / (du_1'M*du_1).

usage: stabilize_check.py write DIR            write the three decks
       stabilize_check.py check DIR            compare CalculiX results in DIR
"""
import os
import sys
import numpy as np

E, NU = 1000.0, 0.3
FACTOR, FRACTION = 1000.0, 1.0e-2
DT, PERIOD, LOAD = 0.1, 1.0, 1.0           # per top node, z direction
XYZ = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def shape(xi):
    n = np.prod(1 + SIGNS * xi, axis=1) / 8
    d = np.empty((8, 3))
    for a in range(3):
        o = [b for b in range(3) if b != a]
        d[:, a] = SIGNS[:, a] * np.prod(1 + SIGNS[:, o] * xi[o], axis=1) / 8
    return n, d


def matrices(xyz=XYZ, e=E, nu=NU):
    """Element stiffness and unit-density consistent mass, 24x24, dof = 3*node+dir."""
    lam, mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
    d = np.zeros((6, 6))
    d[:3, :3] = lam
    d[np.arange(3), np.arange(3)] += 2 * mu
    d[np.arange(3, 6), np.arange(3, 6)] = mu
    k, m = np.zeros((24, 24)), np.zeros((24, 24))
    g = 1 / np.sqrt(3)
    for xi in np.array(np.meshgrid([-g, g], [-g, g], [-g, g])).reshape(3, -1).T:
        n, dn = shape(xi)
        jac = dn.T @ xyz
        dx = dn @ np.linalg.inv(jac).T
        w = np.linalg.det(jac)
        b = np.zeros((6, 24))
        for i in range(8):
            b[0, 3 * i], b[1, 3 * i + 1], b[2, 3 * i + 2] = dx[i]
            b[3, 3 * i], b[3, 3 * i + 1] = dx[i, 1], dx[i, 0]
            b[4, 3 * i], b[4, 3 * i + 2] = dx[i, 2], dx[i, 0]
            b[5, 3 * i + 1], b[5, 3 * i + 2] = dx[i, 2], dx[i, 1]
        k += b.T @ d @ b * w
        nn = np.outer(n, n) * w
        for a in range(3):
            m[a::3, a::3] += nn
    return k, m


def free_dofs():
    fixed = {3 * i + 2 for i in range(4)}                       # z = 0 face: uz
    fixed |= {3 * i for i in range(8) if XYZ[i, 0] == 0}         # x = 0 face: ux
    fixed |= {3 * i + 1 for i in range(8) if XYZ[i, 1] == 0}     # y = 0 face: uy
    return [j for j in range(24) if j not in fixed]


def load(t):
    f = np.zeros(24)
    f[[3 * i + 2 for i in range(4, 8)]] = LOAD * t / PERIOD
    return f


def recursion(c=None, fraction=None, k=None, m=None):
    """Stabilized displacement history and energies; c constant, or fraction."""
    if k is None:
        k, m = matrices()
    fr = free_dofs()
    kf, mf = k[np.ix_(fr, fr)], m[np.ix_(fr, fr)]
    u = np.zeros(len(fr))
    out, cfac, n = [], None, int(round(PERIOD / DT))
    if c is None:
        cfac = fraction * PERIOD * np.mean(np.abs(np.diag(kf))) / np.mean(np.abs(np.diag(mf)))
    else:
        cfac = c
    allsd = allie = 0.0
    for inc in range(1, n + 1):
        fext = load(inc * DT)[fr]
        a = cfac / DT
        unew = np.linalg.solve(kf + a * mf, fext + a * mf @ u)
        du = unew - u
        dsd = cfac * du @ mf @ du / DT
        die = du @ (kf @ u + kf @ unew) / 2
        allsd += dsd
        allie += die
        out.append(dict(inc=inc, c=cfac, u=unew.copy(), dsd=dsd, die=die,
                        allsd=allsd, allie=allie))
        if c is None and inc == 1:
            cfac = fraction * die * PERIOD / (du @ mf @ du)
        u = unew
    return out, fr


DECK = """*NODE, NSET=NALL
{nodes}*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*NSET, NSET=NTOP
5, 6, 7, 8
*BOUNDARY
1, 3, 3
2, 3, 3
3, 3, 3
4, 3, 3
1, 1, 1
4, 1, 1
5, 1, 1
8, 1, 1
1, 2, 2
2, 2, 2
5, 2, 2
6, 2, 2
*MATERIAL, NAME=STEEL
*ELASTIC
{e}, {nu}
*PLASTIC
1.e20, 0.
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*STEP, INC=100
*STATIC, DIRECT{params}
{dt}, {period}
*CLOAD
5, 3, {load}
6, 3, {load}
7, 3, {load}
8, 3, {load}
*NODE PRINT, NSET=NALL
U
*END STEP
"""

VARIANTS = {"none": "", "factor": f", STABILIZE, FACTOR={FACTOR}", "fraction": f", STABILIZE={FRACTION}"}


def write(d):
    nodes = "".join(f"{i + 1}, {x:g}, {y:g}, {z:g}\n" for i, (x, y, z) in enumerate(XYZ))
    for name, params in VARIANTS.items():
        os.makedirs(os.path.join(d, name), exist_ok=True)
        with open(os.path.join(d, name, "job.inp"), "w") as f:
            f.write(DECK.format(nodes=nodes, e=E, nu=NU, params=params, dt=DT, period=PERIOD, load=LOAD))


def read_dat(path):
    """Displacement blocks of a CalculiX .dat: list of (time, {node: (ux,uy,uz)})."""
    blocks, cur = [], None
    for line in open(path):
        if "displacements (vx,vy,vz)" in line:
            cur = {}
            blocks.append((float(line.split()[-1]), cur))
        elif cur is not None:
            p = line.split()
            if len(p) == 4:
                cur[int(p[0])] = tuple(float(v) for v in p[1:])
    return blocks


def read_stab(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        rows.append(dict(inc=int(p[1]), c=float(p[4]), dsd=float(p[5]), die=float(p[6]),
                         allsd=float(p[7]), allie=float(p[8])))
    return rows


def compare(blocks, hist, fr):
    worst = 0.0
    scale = max(np.max(np.abs(h["u"])) for h in hist)
    for (t, nodes), h in zip(blocks, hist):
        full = np.zeros(24)
        for i in range(8):
            full[3 * i:3 * i + 3] = nodes[i + 1]
        worst = max(worst, np.max(np.abs(full[fr] - h["u"])) / scale)
    return worst


def check(d):
    k, m = matrices()
    fr = free_dofs()
    res = {}
    plain = read_dat(os.path.join(d, "none", "job.dat"))
    exact = [dict(u=np.linalg.solve(k[np.ix_(fr, fr)], load(i * DT)[fr])) for i in range(1, 11)]
    res["unstabilized vs K^-1 F"] = compare(plain, exact, fr)
    for name, kw in (("factor", dict(c=FACTOR)), ("fraction", dict(fraction=FRACTION))):
        hist, _ = recursion(k=k, m=m, **kw)
        blocks = read_dat(os.path.join(d, name, "job.dat"))
        assert len(blocks) == len(hist), (name, len(blocks), len(hist))
        res[f"{name}: displacement"] = compare(blocks, hist, fr)
        rows = read_stab(os.path.join(d, name, "job.stab"))
        assert len(rows) == len(hist)
        for key in ("c", "dsd", "die", "allsd", "allie"):
            ref = np.array([h[key] for h in hist])
            got = np.array([r[key] for r in rows])
            res[f"{name}: {key}"] = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        lag = 1 - hist[-1]["u"] @ np.ones(len(fr)) / (exact[-1]["u"] @ np.ones(len(fr)))
        res[f"{name}: lag of the final displacement behind the static solution"] = float(lag)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "write":
        write(sys.argv[2])
    else:
        for key, val in check(sys.argv[2]).items():
            print(f"{key:70s} {val:.3e}")
