"""Screen clamped crops using a saved full-model Newton system, without a native rerun.

The principal submatrix constrains removed and cut-node *corrections* to zero.
It retains the original tangent and history, and is not a fresh cropped model:
clamping total cut-node displacement also changes its accepted load history.
The reported core errors concern one linear correction, not equilibrium,
nonlinear-path equivalence, or native runtime. Scope: the case-A CPE8 deck and
its 32-bit load-control snapshot, with only native plane-expansion MPCs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_stall import Snapshot, kinematics


def mesh(path):
    nodes, elements, mode = {}, {}, ''
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith('**'):
            continue
        if line.startswith('*'):
            up = line.upper().replace(' ', '')
            mode = 'N' if up.startswith('*NODE,') else ('E' if up.startswith('*ELEMENT,') else '')
            if mode == 'E' and 'TYPE=CPE8,' not in up+',':
                raise ValueError('only CPE8 input elements supported')
            continue
        fields = [x.strip() for x in line.split(',') if x.strip()]
        if mode == 'N':
            label = int(fields[0])
            if label in nodes:
                raise ValueError('duplicate node')
            nodes[label] = tuple(map(float, fields[1:3]))
        elif mode == 'E':
            label = int(fields[0])
            if label in elements or len(fields) != 9:
                raise ValueError('expected unique eight-node elements')
            elements[label] = list(map(int, fields[1:]))
    if not nodes or not elements or not np.isfinite(list(nodes.values())).all():
        raise ValueError('missing or invalid mesh')
    return nodes, elements


def region(nodes, elements, bounds):
    x0, x1, y0, y1 = bounds
    if not np.isfinite(bounds).all() or x0 >= x1 or y0 >= y1:
        raise ValueError('invalid bounds')
    kept = set()
    for el, conn in elements.items():
        x, y = np.mean([nodes[n] for n in conn[:4]], axis=0)
        if x0 <= x <= x1 and y0 <= y <= y1:
            kept.add(el)
    inside = {n for el in kept for n in elements[el]}
    outside = {n for el in elements.keys()-kept for n in elements[el]}
    return kept, inside, inside & outside


def constrained_correction(K, rhs, retained):
    retained = np.asarray(retained, dtype=int)
    if (not len(retained) or len(np.unique(retained)) != len(retained)
            or np.any(retained < 0) or np.any(retained >= len(rhs))):
        raise ValueError('nonempty unique retained equations within the system required')
    matrix = K[retained][:, retained]
    q = np.zeros(len(rhs))
    q[retained] = spsolve(matrix, rhs[retained])
    backward = np.max(abs(matrix@q[retained]-rhs[retained]) /
                      np.maximum(abs(matrix)@abs(q[retained])+abs(rhs[retained]), np.finfo(float).tiny))
    if not np.isfinite(q).all() or not np.isfinite(backward) or backward > 1e-9:
        raise ValueError('invalid constrained linear solve')
    return q, float(backward)


def study(snapshot, input_path, crops, core):
    t = time.monotonic()
    s = Snapshot(snapshot)
    m = s.meta
    if m['itg_bytes'] != 4 or (s.path/'riks_factors.bin').exists():
        raise ValueError('expected 32-bit load-control snapshot')
    nodes, elements = mesh(input_path)
    co = s.read('co', (m['nk'], 3))
    dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
    roots = {(*co[n, :2], a): int(dofs[n, a+1]-1)
             for n, a in zip(*np.where(dofs[:, 1:3] > 0))}
    if len(roots) != m['n']:
        raise ValueError('expected only plane-expansion MPCs')
    nodeeq = {n: [roots.get((*xy, a), -1) for a in range(2)] for n, xy in nodes.items()}
    K, rhs, delta = s.matrix(), s.read('rhs'), s.read('correction')
    backward = float(np.max(abs(K@delta-rhs)/np.maximum(abs(K)@abs(delta)+abs(rhs), np.finfo(float).tiny)))
    if backward > 1e-9:
        raise ValueError('captured correction does not solve the captured system')
    els, representatives, eq, B, _ = kinematics(s)
    if set(els+1) != set(elements):
        raise ValueError('input and snapshot element inventory differs')
    for el, reps in zip(els, representatives):
        if set(map(tuple, co[reps, :2])) != {nodes[n] for n in elements[int(el)+1]}:
            raise ValueError('input and snapshot element geometry differs')
    core_els = region(nodes, elements, core)[0]
    mask = np.isin(els+1, list(core_els))
    bc, ec = B[mask], eq[mask]
    active = ec >= 0
    coreeq = np.unique(ec[active])
    if not len(coreeq):
        raise ValueError('core has no free equations')

    def strain(q):
        local = np.zeros(ec.shape)
        local[active] = q[ec[active]]
        return np.einsum('egai,ei->ega', bc, local)

    fullstrain = strain(delta)
    if np.max(abs(fullstrain)) == 0 or np.max(abs(delta[coreeq])) == 0:
        raise ValueError('zero reference core correction')
    history = s.read('xstateini', (m['ne'], 27, m['nstate']))
    vini = s.read('vini', (m['nk'], m['mt']))
    accepted = {(*co[n, :2], a): vini[n, a+1]
                for n, a in zip(*np.where(dofs[:, 1:3] > 0))}
    rep = dict(snapshot=str(s.path), input=str(input_path),
               input_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
               scope=__doc__, core_bounds=core, core_elements=int(mask.sum()),
               full_equations=m['n'], full_elements=len(elements),
               native_linear_backward_error=backward, candidates=[])
    for bounds in crops:
        tt = time.monotonic()
        kept, inside, cut = region(nodes, elements, bounds)
        retained = sorted({a for n in inside-cut for a in nodeeq[n] if a >= 0})
        if not set(coreeq) <= set(retained):
            raise ValueError('crop must retain all core equations without clamping them')
        q, error = constrained_correction(K, rhs, retained)
        removed = np.array(sorted(elements.keys()-kept), dtype=int)-1
        rep['candidates'].append(dict(
            bounds=bounds, elements=len(kept), nodes=len(inside), cut_nodes=len(cut),
            free_equations=len(retained), retained_element_fraction=len(kept)/len(elements),
            core_displacement_correction_relative_inf=float(np.max(abs(q[coreeq]-delta[coreeq]))/np.max(abs(delta[coreeq]))),
            core_strain_correction_relative_inf=float(np.max(abs(strain(q)-fullstrain))/np.max(abs(fullstrain))),
            removed_elements_with_accepted_peeq_above_1e_minus12=int(np.sum(np.any(history[removed, :, 0] > 1e-12, axis=1))),
            cut_accepted_displacement_inf_m=max([abs(accepted.get((*nodes[n], a), 0.)) for n in cut for a in range(2)], default=0.),
            linear_backward_error=error, seconds=time.monotonic()-tt))
    rep['seconds'] = time.monotonic()-t
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--core', type=float, nargs=4, default=[-450, 450, -400, 1])
    p.add_argument('--crop', type=float, nargs=4, action='append', required=True)
    a = p.parse_args()
    report = study(a.snapshot, a.input, a.crop, a.core)
    a.output.write_text(json.dumps(report, indent=1)+'\n')
    for row in report['candidates']:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
