"""Audit a release + hold run of an excavation deck (issue #15, patch 0033 viscosity).

Independent of CalculiX's force routines: reads the original-format deck (nodes, CPE8 cells, supports,
materials at temperature 1, gravity, balancing forces) and integrates the last printed stresses with
analytic Q8 shapes at the 27 points of the plane-strain expansion (gp = ix + 3 iy + 9 iz, as in
verify/newton_stall.py). Reports
  - unbalanced force at free DOFs against L*gravity + (1-L)*balancing forces,
  - worst excess over the ORIGINAL rate-independent Mohr-Coulomb surface and the tension cut-off
    (sigma_t = ratio * c of each point's material), as a fraction of that material's cohesion,
  - the viscous overstress printed per converged increment (log) against step and total time (sta),
  - during the hold: max nodal displacement change per unit time between printed increments.
usage: hold_audit.py RUN_DIR RATIO OUT.json [--level L] [--tau TAU]
RUN_DIR holds job.inp (prepared with prepare_deck.py), job.dat, job.sta, log.txt.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def shape(xi, eta):
    """Q8 values and parent derivatives, CalculiX corner/midside order (copy of verify/excavation_work.py)."""
    v, d = [], []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        v.append(.25*(1+sx*xi)*(1+sy*eta)*(sx*xi+sy*eta-1))
        d.append([.25*sx*(1+sy*eta)*(2*sx*xi+sy*eta), .25*sy*(1+sx*xi)*(sx*xi+2*sy*eta)])
    v += [.5*(1-xi*xi)*(1-eta), .5*(1+xi)*(1-eta*eta), .5*(1-xi*xi)*(1+eta), .5*(1-xi)*(1-eta*eta)]
    d += [[-xi*(1-eta), -.5*(1-xi*xi)], [.5*(1-eta*eta), -eta*(1+xi)],
          [-xi*(1+eta), .5*(1-xi*xi)], [-.5*(1-eta*eta), -eta*(1-xi)]]
    return np.array(v), np.array(d).T


def blocks(path):
    out, step = [], 0
    for line in open(path):
        t = line.strip()
        if not t or t.startswith('**'):
            continue
        if t.startswith('*'):
            f = [x.strip().upper() for x in t.split(',')]
            if f[0] == '*STEP':
                step += 1
            out.append((step, f[0], dict(x.split('=', 1) for x in f[1:] if '=' in x), []))
        else:
            out[-1][3].append([x.strip() for x in t.split(',') if x.strip()])
    return out


def read_deck(path):
    bl = blocks(path)
    nodes, elements, nsets, elsets, mats, sections, fixed = {}, {}, {}, {}, {}, [], set()
    cur = None
    for s, k, o, rows in bl:
        if s:
            continue
        if k == '*NODE':
            for r in rows:
                nodes[int(r[0])] = (float(r[1]), float(r[2]))
            nsets[o.get('NSET', 'NALL')] = set(nodes)
        elif k == '*ELEMENT':
            assert o['TYPE'] == 'CPE8'
            for r in rows:
                elements[int(r[0])] = list(map(int, r[1:]))
            elsets[o['ELSET']] = set(elements)
        elif k == '*NSET':
            nsets[o['NSET']] = {int(x) for r in rows for x in r}
        elif k == '*ELSET':
            elsets[o['ELSET']] = {int(x) for r in rows for x in r}
        elif k == '*MATERIAL':
            cur = o['NAME']; mats[cur] = {}
        elif k in ('*ELASTIC', '*MOHR COULOMB', '*MOHR COULOMB HARDENING', '*DENSITY'):
            mats[cur][k] = [list(map(float, r)) for r in rows]
        elif k == '*SOLID SECTION':
            sections.append((o['ELSET'], o['MATERIAL'], float(rows[0][0])))
        elif k == '*BOUNDARY':
            for r in rows:
                assert float(r[3]) == 0.
                ids = nsets.get(r[0].upper(), {int(r[0])} if r[0].isdigit() else None)
                fixed.update((n, d-1) for n in ids for d in range(int(r[1]), int(r[2])+1))
    props = {}
    for name, m in mats.items():
        def at1(rows, col):
            r = [x for x in rows if x[-1] == 1.]
            assert len(r) == 1, name
            return r[0][col]
        props[name] = dict(phi=at1(m['*MOHR COULOMB'], 0), psi=at1(m['*MOHR COULOMB'], 1),
                           c=at1(m['*MOHR COULOMB HARDENING'], 0), E=at1(m['*ELASTIC'], 0),
                           density=m['*DENSITY'][0][0])
        h = [x for x in m['*MOHR COULOMB HARDENING'] if x[-1] == 1.]
        assert len(h) == 1 and h[0][1] == 0., 'perfect plasticity at temperature 1 expected'
    assign, thick = {}, set()
    for es, mn, t in sections:
        for e in elsets[es]:
            assert e not in assign
            assign[e] = mn
        thick.add(t)
    assert set(assign) == set(elements) and len(thick) == 1
    grav, cload = None, {}
    for s, k, o, rows in bl:
        if s == 2 and k == '*DLOAD':
            r = rows[0]; assert r[1].upper() == 'GRAV'
            grav = float(r[2])*np.array([float(r[3]), float(r[4])])
        if s == 2 and k == '*CLOAD':
            for r in rows:
                cload[int(r[0]), int(r[1])-1] = float(r[2])
    return dict(nodes=nodes, elements=elements, fixed=fixed, props=props, assign=assign,
                thickness=thick.pop(), gravity=grav, cload=cload)


def parse_dat(path, hold_start):
    """Last complete stress table; summary of every displacement table (time, max |u|, max |du| from previous)."""
    stress, peeq, disp, rows, mode, prev, first_hold_ref = None, None, [], None, None, None, None
    u_release_end = None

    def flush():
        nonlocal prev, u_release_end, stress, peeq
        if mode is None:
            return
        t, r = mode[1], rows
        if mode[0] == 'stresses':
            # A run stopped while printing leaves a short last table: keep the
            # last complete one (every complete table has the same row count).
            if stress is None or len(r) >= len(stress[1]):
                stress = (t, r)
        elif mode[0] == 'equivalent':
            peeq = (t, r)
        elif mode[0] == 'displacements':
            a = np.array([[float(x) for x in l.split()[:3]] for l in r])
            a = a[np.argsort(a[:, 0])]; u = a[:, 1:3]
            rec = dict(time=t, u_max_m=float(np.linalg.norm(u, axis=1).max()))
            if prev is not None:
                du = np.linalg.norm(u-prev[1], axis=1)
                rec.update(du_max_m=float(du.max()), dt=t-prev[0], node_du_max=int(a[du.argmax(), 0]))
            if t <= hold_start+1e-12:
                u_release_end = (t, u)
            elif u_release_end is not None:
                rec['hold_u_change_max_m'] = float(np.linalg.norm(u-u_release_end[1], axis=1).max())
            disp.append(rec); prev = (t, u)

    for line in open(path):
        h = line.split()
        if not h:
            continue
        if h[0] in ('stresses', 'equivalent', 'displacements'):
            flush(); mode = (h[0], float(h[-1])); rows = []
        elif mode is not None and h[0].lstrip('-').isdigit():
            rows.append(line)
    flush()
    return stress, peeq, disp


def overstress_history(run):
    vals = [float(l.split('=')[1].split()[0]) for l in open(run/'log.txt') if 'viscous overstress' in l]
    sta = []
    for l in open(run/'job.sta'):
        f = l.split()
        if len(f) == 7 and f[0].isdigit() and f[1].isdigit() and f[2].isdigit():  # skip failed attempts (nU)
            sta.append((int(f[0]), int(f[1]), float(f[4]), float(f[5]), float(f[6])))
    return vals, sta


def main():
    a = argparse.ArgumentParser()
    a.add_argument('run'); a.add_argument('ratio', type=float); a.add_argument('out')
    a.add_argument('--level', type=float, default=1.); a.add_argument('--tau', type=float, default=1e-4)
    o = a.parse_args()
    run, L = Path(o.run), o.level
    deck = read_deck(run/'job.inp')
    rep = dict(run=str(run), level=L, ratio=o.ratio, tau=o.tau,
               materials=deck['props'], elements=len(deck['elements']), nodes=len(deck['nodes']))
    # overstress / increments
    vals, sta = overstress_history(run)
    rep['converged_increments'] = len(sta); rep['overstress_lines'] = len(vals)
    if len(sta) == len(vals)+1:  # killed after the sta row of an increment, before its overstress line
        sta = sta[:-1]
    if len(vals) == len(sta):
        hist = [dict(step=s, inc=i, total_time=tt, step_time=st, dt=dt, overstress_over_c=v)
                for (s, i, tt, st, dt), v in zip(sta, vals)]
        rep['increments'] = hist
        rel = [h for h in hist if h['step'] == 2]; hold = [h for h in hist if h['step'] == 3]
        if rel:
            rep['release_reached'] = rel[-1]['step_time']
            rep['release_peak_overstress_over_c'] = max(h['overstress_over_c'] for h in rel)
        if hold:
            rep['hold_time_reached'] = hold[-1]['step_time']
            rep['hold_final_overstress_over_c'] = hold[-1]['overstress_over_c']
            rep['hold_peak_overstress_over_c'] = max(h['overstress_over_c'] for h in hold)
    stress, peeq, disp = parse_dat(run/'job.dat', 1.+L)
    rep['displacement_tables'] = disp
    hd = [d for d in disp if d['time'] > 1.+L+1e-12 and 'du_max_m' in d]
    if hd:
        rates = [d['du_max_m']/d['dt'] for d in hd]
        rep['hold_rate_first_m_per_time'] = rates[0]; rep['hold_rate_last_m_per_time'] = rates[-1]
        rep['hold_rate_last_over_first'] = rates[-1]/rates[0] if rates[0] > 0 else None
        rep['hold_u_change_max_m'] = hd[-1].get('hold_u_change_max_m')
        rep['hold_last_increment_du_max_m'] = hd[-1]['du_max_m']
    if peeq is not None:
        rep['peeq_max'] = float(max(float(l.split()[2]) for l in peeq[1]))
    if stress is None:
        rep['stress_audit'] = None
    else:
        rep['stress_audit'] = audit_stress(deck, stress, L, o.ratio)
    Path(o.out).write_text(json.dumps(rep, indent=1)+'\n')
    brief = {k: v for k, v in rep.items() if k not in ('increments', 'displacement_tables', 'materials')}
    print(json.dumps(brief, indent=1))


def audit_stress(deck, stress, L, ratio):
    t, rows = stress
    els = sorted(deck['elements']); index = {e: j for j, e in enumerate(els)}
    S = np.full((len(els), 27, 6), np.nan)
    a = np.array([l.split() for l in rows], dtype=float)
    S[[index[int(e)] for e in a[:, 0]], a[:, 1].astype(int)-1] = a[:, 2:8]
    if not np.isfinite(S).all():  # last table cut short when the run was stopped while printing it
        return dict(total_time=t, incomplete_table=True, rows=len(a), expected_rows=int(S.size//6))
    nl = sorted(deck['nodes']); nidx = {n: j for j, n in enumerate(nl)}
    xy = np.array([deck['nodes'][n] for n in nl])
    conn = np.array([[nidx[n] for n in deck['elements'][e]] for e in els])
    X = xy[conn]                                   # (ne, 8, 2)
    fint = np.zeros((len(nl), 2)); grav = np.zeros((len(nl), 2))
    rho = np.array([deck['props'][deck['assign'][e]]['density'] for e in els])
    pts, w = (-np.sqrt(.6), 0., np.sqrt(.6)), (5/9, 8/9, 5/9)
    for iy, eta in enumerate(pts):
        for ix, xi in enumerate(pts):
            N, dN = shape(xi, eta)
            J = np.einsum('ij,ejk->eik', dN, X); det = np.linalg.det(J)
            assert (det > 0).all()
            G = np.linalg.solve(J, np.broadcast_to(dN, (len(els), 2, 8)))  # (ne,2,8) d/dx, d/dy
            for iz in range(3):
                gp = ix+3*iy+9*iz
                vol = det*deck['thickness']*w[ix]*w[iy]*w[iz]/2
                s = S[:, gp]
                fx = (G[:, 0]*s[:, [0]]+G[:, 1]*s[:, [3]])*vol[:, None]
                fy = (G[:, 0]*s[:, [3]]+G[:, 1]*s[:, [1]])*vol[:, None]
                np.add.at(fint[:, 0], conn, fx); np.add.at(fint[:, 1], conn, fy)
                m = (rho*vol)[:, None]*N[None, :]
                np.add.at(grav[:, 0], conn, m*deck['gravity'][0]); np.add.at(grav[:, 1], conn, m*deck['gravity'][1])
    B = np.zeros_like(fint)
    for (n, d), f in deck['cload'].items():
        B[nidx[n], d] += f
    fext = L*grav+(1-L)*B
    free = np.ones_like(fint, bool)
    for n, d in deck['fixed']:
        free[nidx[n], d] = False
    used = np.zeros(len(nl), bool); used[conn.ravel()] = True; free &= used[:, None]
    r = np.where(free, fint-fext, 0.)
    j = np.unravel_index(abs(r).argmax(), r.shape)
    # yield against the original surface, per material
    T = S[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]; p = np.linalg.eigvalsh(T)
    c = np.array([deck['props'][deck['assign'][e]]['c'] for e in els])[:, None]
    sp = np.sin(np.radians([deck['props'][deck['assign'][e]]['phi'] for e in els]))[:, None]
    shear = ((p[..., 2]-p[..., 0])+(p[..., 2]+p[..., 0])*sp-2*c*np.sqrt(1-sp**2))/c
    tens = p[..., 2]/c-ratio
    k = np.unravel_index(shear.argmax(), shear.shape)
    return dict(total_time=t, unbalanced_force_max_N=float(abs(r).max()), unbalanced_node=int(nl[j[0]]), unbalanced_dof=int(j[1]+1),
                gravity_nodal_force_max_N=float(abs(grav).max()), balancing_nodal_force_max_N=float(abs(B).max()),
                applied_nodal_force_max_N=float(abs(fext).max()),
                unbalanced_over_applied_max=float(abs(r).max()/abs(fext).max()),
                shear_yield_excess_over_c=float(shear.max()), shear_excess_element=int(els[k[0]]),
                tension_excess_over_c=float(tens.max()),
                points_shear_excess_over_1e_5=int((shear > 1e-5).sum()))


if __name__ == '__main__':
    main()
