"""Measure one-sided residual changes along a captured Newton correction.

Scope: 32-bit native snapshots, small-strain CPE8, one perfectly plastic sharp
Mohr-Coulomb material at temperature one, seven state variables, only native
plane-expansion MPCs. Geometry and accepted material history remain frozen.
External force is reconstructed from captured stress and RHS, not independently
validated from the input loads. No trial is an accepted native equilibrium.

The independently assembled captured matrix must match the native matrix; base
stress/state must replay. Directional discrepancies are measurements, not a
pass/fail tangent test: a step can cross nonsmooth material branches.
"""
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np
from scipy import sparse

from newton_plane_replay import digest
from newton_stall import Snapshot, captured_constants, kinematics, unpack, relative_error


ALPHAS = (1., .5, .125, .03125, .00390625, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)


def assemble_stiffness(equations, B, volume, tangent, n):
    """Integrate engineering-strain tangents; eliminate prescribed DOFs."""
    C = tangent[:, :, [0, 1, 3], :][:, :, :, [0, 1, 3]]
    local = np.einsum('egai,egab,egbj,eg->eij', B, C, B, volume, optimize=True)
    rows = np.broadcast_to(equations[:, :, None], local.shape)
    cols = np.broadcast_to(equations[:, None, :], local.shape)
    valid = (rows >= 0) & (cols >= 0)
    return sparse.coo_matrix((local[valid], (rows[valid], cols[valid])), shape=(n, n)).tocsr()


@contextmanager
def native_material(library, ratio):
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError('positive finite cutoff ratio required')
    library = Path(library).resolve()
    if not library.is_file():
        raise ValueError('native point library required')
    # These are the default full-tangent physics plus the explicit cutoff.
    # The native routine caches options, so invoke this CLI in a fresh process.
    for key in list(os.environ):
        if key.startswith('CCX_'):
            del os.environ[key]
    os.environ.update(CCX_MC_TCUT_RATIO=str(ratio), CCX_MC_SOFT_TANGENT='1')
    wrapper = Path(__file__).with_name('material_batch.c')
    with tempfile.TemporaryDirectory(prefix='ccx-newton-direction-') as temp:
        shared = Path(temp)/'batch.so'
        subprocess.run(shlex.split(os.environ.get('CC', 'cc'))+[
            '-O2', '-shared', '-fPIC', str(wrapper), str(library),
            '-Wl,-rpath,'+str(library.parent), '-o', str(shared)], check=True, capture_output=True)
        handle = ct.CDLL(str(shared))
        function = handle.mc_batch
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        function.argtypes = [ct.c_int, array, ct.c_double]+[array]*6
        function.restype = None

        def update(constants, cohesion, strain, history):
            original = history.copy(); initial = history.copy()
            stress = np.zeros_like(strain); state = np.zeros_like(history)
            tangent = np.zeros((*strain.shape[:-1], 6, 6)); cut = np.zeros(strain.shape[:-1])
            function(stress.size//6, constants, cohesion, np.ascontiguousarray(strain),
                     initial, stress, state, tangent, cut)
            if not np.array_equal(initial, original):
                raise ValueError('native material mutated accepted history')
            if not all(np.isfinite(a).all() for a in (stress, state, tangent, cut)):
                raise ValueError('nonfinite material response')
            if np.any(cut < 1.):
                raise ValueError(f'{int(np.sum(cut < 1.))} material points requested cutback')
            return stress, state, tangent

        yield update


class FrozenOperator:
    def __init__(self, directory, update):
        self.snapshot = s = Snapshot(directory); m = s.meta
        if (m['itg_bytes'] != 4 or m['nmat'] != 1 or m['nstate'] != 7
                or m['ntmat'] != 2 or m['npmat'] != 1
                or (s.path/'riks_factors.bin').exists()):
            raise ValueError('expected a 32-bit load-control, single perfectly plastic material capture')
        elcon = s.read('elcon', (1, 2, m['ncmat']+1))
        rows = s.read('nelcon', (1, 2), s.integer)
        plicon = s.read('plicon', (1, 2, 3))
        counts = s.read('nplicon', (1, 3), s.integer)
        if (rows[0].tolist() != [-53, 2] or counts[0, 0] != 2 or counts[0, 2] != 1
                or elcon[0, 1, 0] != 1. or plicon[0, 1, 0] != 1.):
            raise ValueError('expected explicit temperature-one perfectly plastic material row')
        self.constants = captured_constants(elcon[0, 1, 1:])
        E, nu = self.constants[:2]; self.cohesion = float(plicon[0, 1, 1])
        if E <= 0 or self.cohesion <= 0 or not -1 < nu < .5:
            raise ValueError('invalid elastic constants or cohesion')
        self.elements, nodes, self.eq, self.B, self.volume = kinematics(s)
        material = s.read('ielmat', (m['ne'], m['matstride']), s.integer)
        if not np.all(material[self.elements, 0] == 1):
            raise ValueError('unexpected active material assignment')
        self.active = self.eq >= 0; self.n = m['n']; self.update = update
        G = E/(2*(1+nu))
        D = np.zeros((6, 6)); D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
        D[np.arange(3), np.arange(3)] += 2*G; D[3:, 3:] = 2*G*np.eye(3)
        shape = (m['ne'], 27, 6)
        pre = s.read('prestr', shape)[self.elements] if m['iprestr'] else np.zeros((len(self.elements), 27, 6))
        self.strain = np.linalg.solve(D, pre.reshape(-1, 6).T).T.reshape(pre.shape)
        v = s.read('vold', (m['nk'], m['mt']))[nodes, 1:3].reshape(-1, 16)
        self.strain[:, :, [0, 1, 3]] += np.einsum('egai,ei->ega', self.B, v)*[1., 1., .5]
        self.history = s.read('xstateini', (m['ne'], 27, 7))[self.elements].copy()
        self.native_stress = s.read('sti', shape)[self.elements]
        self.native_state = s.read('xstate', (m['ne'], 27, 7))[self.elements]
        self.native_tangent = unpack(s.read('xstiff', (m['ne'], 27, 42))[self.elements])
        self.rhs = s.read('rhs'); self.direction = s.read('correction')
        self.external = self.force(self.native_stress)+self.rhs
        self.native_matrix = s.matrix()

    def force(self, stress):
        local = np.einsum('egai,ega,eg->ei', self.B, stress[:, :, [0, 1, 3]], self.volume)
        result = np.zeros(self.n)
        np.add.at(result, self.eq[self.active], local[self.active])
        return result

    def matrix(self, tangent):
        return assemble_stiffness(self.eq, self.B, self.volume, tangent, self.n)

    def evaluate(self, correction):
        correction = np.asarray(correction, dtype=float)
        if correction.shape != (self.n,) or not np.isfinite(correction).all():
            raise ValueError('finite free-equation correction required')
        local = np.zeros(self.eq.shape); local[self.active] = correction[self.eq[self.active]]
        strain = self.strain.copy()
        strain[:, :, [0, 1, 3]] += np.einsum('egai,ei->ega', self.B, local)*[1., 1., .5]
        stress, state, tangent = self.update(self.constants, self.cohesion, strain, self.history)
        return self.external-self.force(stress), self.matrix(tangent), stress, state


def audit(operator, alphas=ALPHAS):
    alphas = tuple(alphas)
    if not alphas or not all(np.isfinite(a) and 0 < a <= 1 for a in alphas):
        raise ValueError('nonempty perturbation fractions in (0, 1] required')
    op = operator
    residual, _, stress, state = op.evaluate(np.zeros(op.n))
    baseline = float(residual@residual)
    action = op.native_matrix@op.direction
    scale = float(np.max(abs(action)))
    if baseline <= 0 or scale <= 0:
        raise ValueError('nonzero residual and Newton action required')
    rng = np.random.default_rng(20); probe = rng.normal(size=op.n)
    report = dict(meta=op.snapshot.meta, point_count=int(len(op.elements)*27),
        base_stress_error_over_c=relative_error(stress, op.native_stress, op.cohesion),
        base_state_error=float(np.max(abs(state-op.native_state))),
        base_rhs_relative_error=relative_error(residual, op.rhs),
        matrix_random_action_relative_error=relative_error(op.matrix(op.native_tangent)@probe, op.native_matrix@probe),
        native_linear_action_relative_error=relative_error(action, op.rhs), samples=[])
    if (report['base_stress_error_over_c'] > 1e-6 or report['base_state_error'] > 1e-8
            or report['base_rhs_relative_error'] > 1e-6
            or report['matrix_random_action_relative_error'] > 1e-8
            or report['native_linear_action_relative_error'] > 1e-6):
        raise ValueError(f'base capture/replay consistency failed: {report}')
    for alpha in alphas:
        sample = dict(alpha=float(alpha))
        try:
            trial, matrix, _, _ = op.evaluate(alpha*op.direction)
            change = (trial-residual)/alpha
            sample.update(residual_inf=float(np.max(abs(trial))),
                merit_ratio=float((trial@trial)/baseline),
                normalized_merit_slope=float((trial@trial-baseline)/(2*alpha*baseline)),
                native_action_error=relative_error(change, -action, scale),
                lookahead_action_error=relative_error(change, -matrix@op.direction, scale))
        except ValueError as error:
            sample['invalid_trial'] = str(error)
        report['samples'].append(sample)
    report['captured_files_sha256'] = {p.name: digest(p) for p in sorted(op.snapshot.path.iterdir())
                                       if p.suffix == '.bin' or p.name == 'meta.json'}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', type=Path, nargs='+')
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--cutoff-ratio', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output must be new')
    with native_material(args.library, args.cutoff_ratio) as update:
        results = [dict(snapshot=str(p), **audit(FrozenOperator(p, update))) for p in args.snapshots]
    report = dict(scope=__doc__, library_sha256=digest(args.library),
                  cutoff_ratio=args.cutoff_ratio, wrapper_sha256=digest(Path(__file__).with_name('material_batch.c')),
                  tool_sha256=digest(__file__), snapshots=results, full_original_model_accepted=False)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(f'{len(results)} snapshot audits recorded; these are diagnostic trials, not accepted solves.')
