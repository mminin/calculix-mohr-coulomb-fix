"""Generate a diagnostic initial correction by frozen-history flow continuation.

Only the pinned compact held-load r160 case is supported by this CLI. Intermediate
dilation angles change the iteration problem, never the accepted history. A seed
is emitted only after restoring the original flow coefficient and satisfying the
original residual and yield checks. This is not native or original-model
acceptance and does not change an installed solver.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_direction import FrozenOperator, audit, native_material
from newton_plane_replay import digest
from small_reproducer import FIXTURE, FIXTURE_SHA256, compact, profile


class BudgetExceeded(RuntimeError):
    pass


def coefficient(angle):
    if not math.isfinite(angle) or not 0 <= angle < 90:
        raise ValueError('dilation angle must be finite and in [0, 90)')
    sine = math.sin(math.radians(angle))
    return (1+sine)/(1-sine)


def degrees(value):
    if not math.isfinite(value) or value < 1:
        raise ValueError('expected flow/friction coefficient >= 1')
    return math.degrees(math.asin((value-1)/(value+1)))


def find_seed(op, start=30., step=1., timeout=90., max_evaluations=1500, notify=lambda _: None):
    """Return a seed only for a root of the unchanged original material law."""
    original = op.constants.copy(); target = degrees(original[3]); phi = degrees(original[2])
    if (not math.isfinite(start) or not target <= start <= phi+1e-12
            or not math.isfinite(step) or step <= 0 or not math.isfinite(timeout) or timeout <= 0
            or not isinstance(max_evaluations, int) or max_evaluations < 1
            or np.any(original[4:] != 0)):
        raise ValueError('sharp original flow, target <= start <= phi, and positive budgets required')
    started = time.monotonic(); evaluations = 0; history = op.history.copy()
    report = dict(original_dilation_degrees=target, start_dilation_degrees=start,
                  force_tolerance_newtons=.01, stages=[], original_physics_root_found=False)

    def evaluate(q):
        nonlocal evaluations
        if time.monotonic()-started >= timeout or evaluations >= max_evaluations:
            raise BudgetExceeded('global time/evaluation budget exhausted')
        evaluations += 1
        result = op.evaluate(q)
        if not np.array_equal(history, op.history):
            raise ValueError('accepted history changed')
        return result

    def solve(angle, initial):
        op.constants[3] = original[3] if angle == target else coefficient(angle)
        q = initial.copy(); stage = dict(dilation_degrees=angle, iterations=[], root_found=False)
        report['stages'].append(stage)
        try:
            residual, matrix, _, _ = evaluate(q)
            for iteration in range(60):
                row = dict(iteration=iteration, residual_inf=float(np.max(abs(residual))),
                           residual_l2=float(np.linalg.norm(residual)))
                stage['iterations'].append(row); notify(report)
                if row['residual_inf'] < report['force_tolerance_newtons']:
                    stage['root_found'] = True
                    return q, True
                with warnings.catch_warnings():
                    warnings.simplefilter('error', MatrixRankWarning)
                    correction = spsolve(matrix, residual)
                if not np.isfinite(correction).all():
                    raise ValueError('nonfinite Newton correction')
                merit = float(residual@residual)
                for trial in range(24):
                    alpha = 2.**(-trial)
                    try:
                        r, K, _, _ = evaluate(q+alpha*correction)
                    except ValueError:
                        continue  # Never accept a native material cutback.
                    if float(r@r) <= (1-1e-4*alpha)*merit:
                        q += alpha*correction; residual, matrix = r, K
                        row['alpha'] = alpha
                        break
                else:
                    stage['stop'] = 'no Armijo step'; break
            else:
                stage['stop'] = '60-iteration budget exhausted'
        except (ValueError, MatrixRankWarning) as error:
            stage['stop'] = str(error)
        return initial, False

    seed = None
    try:
        q, ok = solve(start, np.zeros(op.n))
        if ok:
            current = start; increment = step
            while current > target:
                angle = max(target, current-increment)
                trial, ok = solve(angle, q)
                if ok:
                    q = trial; current = angle; increment = min(step, 2*increment)
                else:
                    increment /= 2
                    if increment < step/128:
                        break
            report['last_root_dilation_degrees'] = current
            if current == target:
                op.constants[:] = original
                residual, _, stress, state = evaluate(q)
                report['final_residual_inf'] = float(np.max(abs(residual)))
                if report['final_residual_inf'] < report['force_tolerance_newtons']:
                    seed = dict(correction=q, residual=residual, stress=stress, state=state)
                    report['original_physics_root_found'] = True
    except BudgetExceeded as error:
        report['stop'] = str(error)
    finally:
        op.constants[:] = original
        report.update(evaluations=evaluations, elapsed_seconds=time.monotonic()-started,
                      accepted_history_unchanged=bool(np.array_equal(history, op.history)),
                      original_constants_restored=bool(np.array_equal(original, op.constants)))
    if not report['accepted_history_unchanged']:
        raise ValueError('accepted history changed')
    return report, seed


def yield_check(stress, constants, cohesion, ratio):
    tensor = np.zeros((*stress.shape[:-1], 3, 3))
    tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2] = np.moveaxis(stress[..., :3], -1, 0)
    for component, i, j in ((3, 0, 1), (4, 0, 2), (5, 1, 2)):
        tensor[..., i, j] = tensor[..., j, i] = stress[..., component]
    principal = np.linalg.eigvalsh(tensor)
    k = constants[2]
    return dict(max_mc_yield_over_c=float(np.max(k*principal[..., 2]-principal[..., 0]-2*cohesion*np.sqrt(k))/cohesion),
                max_cutoff_yield_over_c=float(np.max(principal[..., 2]-ratio*cohesion)/cohesion))


def run(args):
    if digest(FIXTURE) != FIXTURE_SHA256:
        raise ValueError('pinned fixture changed')
    expected = profile(compact(FIXTURE.read_text())[0], hold=True)
    if args.input.read_text() != expected:
        raise ValueError('the exact compact held-load input is required')
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = args.output/'results.json'
    base = dict(scope=__doc__, input_sha256=digest(args.input), library_sha256=digest(args.library),
                tool_sha256=digest(__file__), full_original_model_accepted=False)
    def save(progress):
        temp = receipt.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(base, continuation=progress), indent=2, allow_nan=False)+'\n')
        temp.replace(receipt)
    with native_material(args.library, args.cutoff_ratio) as update:
        op = FrozenOperator(args.snapshot, update); m = op.snapshot.meta
        if ([m[k] for k in ('step', 'inc', 'attempt', 'iteration', 'n', 'ne')]
                != [1, 1, 1, 1, 1154, 180] or args.cutoff_ratio != .2840254):
            raise ValueError('expected the initial compact held-load snapshot and original cutoff')
        base['base_audit'] = audit(op, (1e-5,))
        report, seed = find_seed(op, args.start_dilation, timeout=args.timeout,
                                 max_evaluations=args.max_evaluations, notify=save)
        if seed is not None:
            checks = yield_check(seed['stress'], op.constants, op.cohesion, args.cutoff_ratio)
            report['yield_check'] = checks
            # Native state[0] is PEEQ; states[1:7] are plastic-strain tensor entries.
            if max(checks.values()) > 1e-6 or np.any(seed['state'][..., 0] < op.history[..., 0]-1e-12):
                raise ValueError('original-physics yield/history check failed')
            np.savez(args.output/'root.npz', **seed)
            seed['correction'].astype('<f8').tofile(args.output/'seed.bin')
            base['seed_sha256'] = digest(args.output/'seed.bin')
    save(report)
    print(json.dumps(report, indent=2))
    return 0 if seed is not None else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--cutoff-ratio', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-dilation', type=float, default=30.)
    parser.add_argument('--timeout', type=float, default=90.)
    parser.add_argument('--max-evaluations', type=int, default=1500)
    raise SystemExit(run(parser.parse_args()))
