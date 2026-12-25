"""Audit two consecutive Newton snapshots from newton_snapshot.py.

Scope: small-strain CPE8, only its plane-expansion MPCs, unchanged accepted
history during the pair, constant material properties at temperature
one, no thermal strain. Independently integrates Q8 shapes, compares matrix
actions and residual changes, then replays the native material at the points
contributing most to the nonlinear force defect. Raw captures are diagnostic
data, never accepted equilibrium states.
For Riks, account for the recorded reference load and native factor correction.

python3 verify/newton_stall.py BEFORE AFTER --library POINT.so \
    --cutoff-ratio .2840254 --output REPORT.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse

from excavation_work import shape
from material_point import Point, differentiate


class Snapshot:
    def __init__(self, directory):
        self.path = Path(directory)
        self.meta = json.loads((self.path/'meta.json').read_text())
        self.integer = np.dtype('i'+str(self.meta['itg_bytes']))

    def read(self, name, dimensions=None, dtype=np.float64):
        array = np.fromfile(self.path/(name+'.bin'), dtype=dtype)
        if array.dtype.kind == 'f' and not np.isfinite(array).all():
            raise ValueError(f'nonfinite capture: {name}')
        return array.reshape(dimensions) if dimensions else array

    def matrix(self):
        m = self.meta
        ptr = self.read('jq', dtype=self.integer)-1
        row = self.read('irow', dtype=self.integer)-1
        col = np.repeat(np.arange(m['n']), np.diff(ptr))
        off = self.read('au')
        upper = off[m['upper']:m['upper']+len(row)] if m['nasym'] else off[:len(row)]
        return sparse.coo_matrix((np.r_[self.read('ad'), off[:len(row)], upper],
                                  (np.r_[np.arange(m['n']), row, col],
                                   np.r_[np.arange(m['n']), col, row])),
                                 shape=(m['n'], m['n'])).tocsr()


def unpack(packed):
    tangent = np.zeros((*packed.shape[:-1], 6, 6))
    k = 0
    for j in range(6):
        for i in range(j+1):
            tangent[..., i, j] = tangent[..., j, i] = packed[..., k]
            k += 1
    k = 27
    for j in range(1, 6):
        for i in range(j):
            tangent[..., i, j] += packed[..., k]
            tangent[..., j, i] -= packed[..., k]
            k += 1
    return tangent


def kinematics(snapshot):
    """Q8 matrices using only XY geometry, independent of native C20 shapes."""
    s, m = snapshot, snapshot.meta
    if m['mint'] != 27:
        raise ValueError('expected full-integration CPE8 expansion')
    co = s.read('co', (m['nk'], 3))
    dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
    roots = {(*co[node, :2], dof): int(dofs[node, dof+1]-1)
             for node, dof in zip(*np.where(dofs[:, 1:3] > 0))}
    if len(roots) != m['n']:
        raise ValueError('expected only plane-expansion MPCs')
    connectivity = s.read('kon', dtype=s.integer)-1
    offsets = s.read('ipkon', dtype=s.integer)
    labels = s.read('lakon', dtype='S8')
    elements = np.flatnonzero(offsets >= 0)
    corners, equations, representatives, thickness = [], [], [], []
    for el in elements:
        if not labels[el].startswith(b'C3D20') or labels[el][6:7] != b'E':
            raise ValueError('expected an expanded plane-strain Q8 element')
        nodes = connectivity[offsets[el]:offsets[el]+20]
        unique = {}
        for node in nodes:
            unique.setdefault(tuple(co[node, :2]), int(node))
        if len(unique) != 8:
            raise ValueError('expected eight original plane coordinates')
        corners.append(list(unique))
        representatives.append(list(unique.values()))
        equations.append([roots.get((*xy, dof), -1) for xy in unique for dof in range(2)])
        thickness.append(np.ptp(co[nodes, 2]))
    xy = np.array(corners)
    equations = np.array(equations)
    B = np.zeros((len(elements), 27, 3, 16))
    volume = np.zeros((len(elements), 27))
    points, weights = (-np.sqrt(3/5), 0., np.sqrt(3/5)), (5/9, 8/9, 5/9)
    for iz in range(3):
        for iy, eta in enumerate(points):
            for ix, xi in enumerate(points):
                _, parent = shape(xi, eta)
                jacobian = np.einsum('ij,ejk->eik', parent, xy)
                determinant = np.linalg.det(jacobian)
                if np.any(determinant <= 0):
                    raise ValueError('nonpositive Q8 Jacobian')
                gradient = np.linalg.solve(jacobian, np.broadcast_to(parent, (len(elements), 2, 8)))
                gp = ix+3*iy+9*iz
                B[:, gp, 0, 0::2] = gradient[:, 0]
                B[:, gp, 1, 1::2] = gradient[:, 1]
                B[:, gp, 2, 0::2] = gradient[:, 1]
                B[:, gp, 2, 1::2] = gradient[:, 0]
                volume[:, gp] = determinant*np.array(thickness)*weights[ix]*weights[iy]*weights[iz]/2
    return elements, np.array(representatives), equations, B, volume


def relative_error(a, b, scale=None):
    if scale is None:
        scale = float(np.max(abs(b)))
    return float(np.max(abs(a-b))/max(scale, np.finfo(float).tiny))


def surfaces(stress, material, ratio):
    tensor = np.array([[stress[0], stress[3], stress[4]],
                       [stress[3], stress[1], stress[5]],
                       [stress[4], stress[5], stress[2]]])
    principal = np.linalg.eigvalsh(tensor)[::-1]
    sine = np.sin(np.deg2rad(material['phi']))
    k = (1+sine)/(1-sine)
    c = material['c']
    s1, s2, s3 = principal
    values = np.r_[k*s1-s3-2*c*np.sqrt(k), k*s2-s3-2*c*np.sqrt(k),
                   k*s1-s2-2*c*np.sqrt(k), principal-ratio*c]/c
    names = ('MC13', 'MC23', 'MC12', 'T1', 'T2', 'T3')
    return dict(principal_stress=principal.tolist(), yield_values_over_c=values.tolist(),
                active=[name for name, f in zip(names, values) if abs(f) < 1e-7])


def acoustic_sample(tangent_over_E, count=4096):
    """Sample L(n)^T C L(n) for the actual algorithmic plane tangent.

    L maps displacement amplitude to engineering strain for a plane wave.
    This is a local directional check, not a global stability/capacity test.
    """
    angles = np.arange(count)*np.pi/count
    L = np.zeros((count, 3, 2))
    L[:, 0, 0] = np.cos(angles); L[:, 1, 1] = np.sin(angles)
    L[:, 2, 0] = np.sin(angles); L[:, 2, 1] = np.cos(angles)
    acoustic = np.einsum('gji,jk,gkl->gil', L, tangent_over_E, L)
    determinant = np.linalg.det(acoustic)
    index = int(np.argmin(determinant))
    eigenvalues = np.linalg.eigvals(acoustic[index])
    return dict(directions=count, minimum_determinant_over_E2=float(determinant[index]),
                angle_degrees=float(np.degrees(angles[index])),
                matrix_over_E=acoustic[index].tolist(),
                eigenvalues_over_E=[dict(real=float(v.real), imaginary=float(v.imag)) for v in eigenvalues],
                negative_determinant_directions=int(np.sum(determinant < -1e-12)))


def captured_constants(row):
    """Keep every supported native constant; old four-value captures get zeros.

    Surface labels below describe the sharp MC/cutoff yield surface. A
    hyperbolic yield surface needs a separate classification/replay audit.
    """
    row=np.asarray(row,dtype=float)
    if row.ndim!=1 or not 4<=len(row)<=7 or not np.isfinite(row).all():
        raise ValueError('unsupported native material-constant layout')
    constants=np.zeros(7);constants[:len(row)]=row
    if constants[4]!=0:
        raise ValueError('hyperbolic yield surface requires separate surface assessment')
    return constants


def audit(before, after, library, ratio, count=30):
    if not np.isfinite(ratio) or ratio <= 0 or count < 1:
        raise ValueError('positive cutoff ratio and replay count required')
    a, b = Snapshot(before), Snapshot(after)
    m = a.meta
    for key in m:
        if key != 'iteration' and m[key] != b.meta[key]:
            raise ValueError(f'incompatible snapshots: {key}')
    if b.meta['iteration'] != m['iteration']+1:
        raise ValueError('expected consecutive Newton iterations')
    immutable = ['load_fraction', 'xstateini', 'co', 'kon', 'nactdof',
                 'ielmat', 'elcon', 'plicon', 'ipkon', 'lakon']
    if m['iprestr']:
        immutable.append('prestr')
    for name in immutable:
        if (a.path/(name+'.bin')).read_bytes() != (b.path/(name+'.bin')).read_bytes():
            raise ValueError(f'loads, geometry or accepted history changed: {name}')
    elements, nodes, eq, B, volume = kinematics(a)
    active = eq >= 0
    def assemble(stress):
        local = np.einsum('egji,egj,eg->ei', B, stress, volume)
        result = np.zeros(m['n'])
        np.add.at(result, eq[active], local[active])
        return result
    vold = a.read('vold', (m['nk'], m['mt']))
    nextv = b.read('vold', vold.shape)
    u = vold[nodes, 1:3].reshape(-1, 16)
    du = (nextv[nodes, 1:3]-vold[nodes, 1:3]).reshape(-1, 16)
    strain = np.einsum('egji,ei->egj', B, u)
    increment = np.einsum('egji,ei->egj', B, du)
    full = unpack(a.read('xstiff', (m['ne'], 27, 42))[elements])
    tangent = full[:, :, [0, 1, 3], :][:, :, :, [0, 1, 3]]
    predicted = np.einsum('egij,egj->egi', tangent, increment)
    stress0 = a.read('sti', (m['ne'], 27, 6))[elements]
    stress1 = b.read('sti', (m['ne'], 27, 6))[elements]
    change = (stress1-stress0)[:, :, [0, 1, 3]]
    defect = change-predicted
    rhs0, rhs1, correction = (a.read('rhs'), b.read('rhs'), a.read('correction'))
    load_change = np.zeros_like(rhs0)
    riks = (a.path/'riks_factors.bin').exists()
    factors = None
    if riks:
        if (a.path/'riks_failed.bin').exists() and a.read('riks_failed', dtype=a.integer)[0]:
            raise ValueError('Riks correction failed; inspect riks_failure.txt before interpreting a Newton step')
        if not np.array_equal(a.read('riks_reference'), b.read('riks_reference')):
            raise ValueError('Riks reference load changed')
        factors, next_factors = a.read('riks_factors'), b.read('riks_factors')
        if (abs(next_factors[0]-factors[1]) > 1e-12 or
                abs(factors[1]-factors[0]-factors[2]) > 1e-12):
            raise ValueError('Riks factor history mismatch')
        load_change = factors[2]*a.read('riks_reference')
    effective_rhs = rhs0+load_change
    A = a.matrix()
    rng = np.random.default_rng(34)
    random = rng.normal(size=m['n'])
    local = np.zeros(eq.shape)
    local[active] = random[eq[active]]
    random_strain = np.einsum('egji,ei->egj', B, local)
    assembled = assemble(np.einsum('egij,egj->egi', tangent, random_strain))
    report = dict(before_meta=m, after_meta=b.meta, scope=__doc__.split('\n\n')[1],
                  mode='riks' if riks else 'load',
                  riks_factors=factors.tolist() if factors is not None else None,
                  linear_backward_error=float(np.max(abs(A@correction-effective_rhs)/np.maximum(abs(A)@abs(correction)+abs(effective_rhs), np.finfo(float).tiny))),
                  matrix_random_action_relative_error=relative_error(assembled, A@random),
                  matrix_correction_action_relative_error=relative_error(assemble(predicted), A@correction),
                  residual_change_relative_error=relative_error(assemble(change), effective_rhs-rhs1),
                  nonlinear_defect_relative_error=relative_error(-assemble(defect), rhs1,
                      max(float(np.max(abs(effective_rhs))), float(np.max(abs(rhs1))))),
                  rhs_inf_before=float(np.max(abs(rhs0))), rhs_inf_after=float(np.max(abs(rhs1))),
                  correction_inf=float(np.max(abs(correction))),
                  zero_inplane_tangent_points=int(np.sum(np.max(abs(tangent), axis=(2, 3)) < 1.)))
    if max(report[key] for key in ('matrix_random_action_relative_error', 'matrix_correction_action_relative_error',
                                  'residual_change_relative_error', 'nonlinear_defect_relative_error')) > 1e-6:
        raise ValueError(f'failed snapshot consistency checks: {report}')
    # Rank integration points by their largest nodal nonlinear-force contribution.
    force = np.einsum('egji,egj,eg->egi', B, defect, volume)
    score = np.max(abs(force), axis=2)
    selected = np.argsort(score.ravel())[-min(count, score.size):][::-1]
    state0 = a.read('xstateini', (m['ne'], 27, m['nstate']))
    state1 = a.read('xstate', state0.shape)
    pre = a.read('prestr', (m['ne'], 27, 6)) if m['iprestr'] else np.zeros((m['ne'], 27, 6))
    mat = a.read('ielmat', (m['ne'], m['matstride']), a.integer)
    elcon = a.read('elcon', (m['nmat'], m['ntmat'], m['ncmat']+1))
    plicon = a.read('plicon', (m['nmat'], m['ntmat'], 2*m['npmat']+1))
    os.environ.pop('CCX_MC_TCUT', None)
    os.environ['CCX_MC_TCUT_RATIO'] = str(ratio)
    points, elastic = {}, {}
    for im in range(m['nmat']):
        E, nu, k, flow = elcon[im, 1, 1:5]
        c = plicon[im, 1, 1]
        constants = dict(E=E, nu=nu, c=c, phi=np.degrees(np.arcsin((k-1)/(k+1))),
                         psi=np.degrees(np.arcsin((flow-1)/(flow+1))))
        point = Point(library, constants, full_tangent=True)
        point.constants[:] = captured_constants(elcon[im, 1, 1:])
        points[im+1] = point
        G = E/(2*(1+nu))
        D = np.zeros((6, 6)); D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
        D[np.arange(3), np.arange(3)] += 2*G
        D[3:, 3:] = 2*G*np.eye(3)  # tensor shear input
        elastic[im+1] = D
    report['points'] = []
    for index in selected:
        e, gp = np.unravel_index(index, score.shape)
        el = elements[e]; im = int(mat[el, 0]); p = points[im]; D = elastic[im]
        eps = np.zeros(6); eps[[0, 1, 3]] = strain[e, gp]; eps[3] *= .5
        eps += np.linalg.solve(D, pre[el, gp])
        s, state, T, cut = p.update(eps, state0[el, gp])
        E, c = p.material['E'], p.material['c']
        errors = []
        for scale in (1e-4, 1e-5, 1e-6, 1e-7):
            try:
                fd = differentiate(p, eps, state0[el, gp], h=scale*c/E)
            except ValueError as error:
                errors.append(dict(step_over_c_over_E=scale, error=str(error)))
                continue
            errors.append(dict(step_over_c_over_E=scale, full_error_over_E=float(np.max(abs(fd-T))/E),
                               inplane_error_over_E=float(np.max(abs((fd-T)[np.ix_([0, 1, 3], [0, 1, 3])]))/E)))
        record = dict(element=int(el+1), gp=int(gp+1), maximum_nodal_defect=float(score[e, gp]),
                      stress_replay_error_over_c=float(np.max(abs(s-stress0[e, gp]))/c),
                      state_replay_error=float(np.max(abs(state-state1[el, gp]))),
                      stored_tangent_error_over_E=float(np.max(abs(T-full[e, gp]))/E),
                      requested_cutback=cut < 1, finite_differences=errors,
                      strain=eps.tolist(), accepted_history=state0[el, gp].tolist(),
                      stress=s.tolist(), material=p.material)
        delta = np.zeros(6); delta[[0, 1, 3]] = increment[e, gp]; delta[3] *= .5
        path = []
        for alpha in (0., .125, .25, .5, 1.):
            trial, _, trial_tangent, trial_cut = p.update(eps+alpha*delta, state0[el, gp])
            path.append(dict(alpha=alpha, **surfaces(trial, p.material, ratio),
                             requested_cutback=trial_cut < 1,
                             tangent_xx_over_E=float(trial_tangent[0, 0]/E)))
        record['newton_strain_increment'] = delta.tolist()
        record['newton_material_path'] = path
        record['captured_after_surfaces'] = surfaces(stress1[e, gp], p.material, ratio)
        record['local_algorithmic_acoustic_sample'] = acoustic_sample(T[np.ix_([0, 1, 3], [0, 1, 3])]/E)
        report['points'].append(record)
    report['library_sha256'] = hashlib.sha256(Path(library).read_bytes()).hexdigest()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--cutoff-ratio', type=float, required=True)
    parser.add_argument('--count', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.before, args.after, args.library, args.cutoff_ratio, args.count)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'points'}, indent=2))
