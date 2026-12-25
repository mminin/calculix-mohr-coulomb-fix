"""Bounded frozen-history residual continuation; original material law throughout.

The artificial force is removed only at lambda=1. Pseudo-arclength permits
turning points in lambda. Intermediate roots are never native acceptances.
This diagnostic supports the pinned compact held-load crop, not production.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky
from scipy.sparse.linalg import factorized, MatrixRankWarning, spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_direction import FrozenOperator, native_material, audit
from newton_plane_replay import digest
from flow_seed import yield_check
from frozen_loads import assemble
from small_reproducer import FIXTURE, FIXTURE_SHA256, compact, profile


class LimitExceeded(RuntimeError):
    pass


class InvalidTrial(ValueError):
    pass


def linear(matrix, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter('error', MatrixRankWarning)
        try:
            result = spsolve(matrix.tocsc(), rhs)
        except (MatrixRankWarning, RuntimeError) as error:
            raise InvalidTrial('singular trial linearization') from error
    if not np.isfinite(result).all():
        raise InvalidTrial('nonfinite trial correction')
    return result


def solve_root(op, elastic, timeout=60., max_evaluations=4000, max_arcs=1200,
               notify=lambda _: None):
    if (not math.isfinite(timeout) or not 0 < timeout <= 120
            or type(max_evaluations) is not int or not 1 <= max_evaluations <= 100000
            or type(max_arcs) is not int or not 1 <= max_arcs <= 10000
            or not 0 < op.n <= 2000):
        raise ValueError('bounded small-system time/work limits required')
    elastic = sparse.csc_matrix(elastic)
    if (elastic.shape != (op.n, op.n) or not np.isfinite(elastic.data).all()
            or sparse.linalg.norm(elastic-elastic.T) > 1e-12*sparse.linalg.norm(elastic)):
        raise ValueError('finite symmetric elastic metric required')
    try:
        cholesky(elastic.toarray(), lower=True)  # positive definite, not just invertible
    except np.linalg.LinAlgError as error:
        raise ValueError('positive definite elastic metric required') from error
    metric_solve = factorized(elastic)
    constants, history = op.constants.copy(), op.history.copy()
    started, evaluations = time.monotonic(), 0
    report = dict(original_physics_root_found=False, force_tolerance_newtons=.01,
                  initial_stages=[], arcs=[], evaluations=0)

    def evaluate(x):
        nonlocal evaluations
        if evaluations >= max_evaluations or time.monotonic()-started >= timeout:
            raise LimitExceeded('global time/evaluation bound exhausted')
        evaluations += 1
        try:
            result = op.evaluate(x)
        except ValueError as error:
            raise InvalidTrial(str(error)) from error
        finally:
            if not np.array_equal(op.history, history) or not np.array_equal(op.constants, constants):
                raise RuntimeError('accepted history or material constants changed')
        residual, matrix, stress, state = result
        if (np.shape(residual) != (op.n,) or matrix.shape != (op.n, op.n)
                or not all(np.isfinite(v).all() for v in (residual, matrix.data, stress, state))):
            raise InvalidTrial('nonfinite or malformed trial response')
        return result

    def energy(r):
        value = float(r@metric_solve(r))
        if not np.isfinite(value) or value < 0:
            raise InvalidTrial('invalid elastic residual energy')
        return value

    def target_root(x, target):
        r, K, stress, state = evaluate(x)
        for iteration in range(40):
            f = r-(1-target)*r0
            if abs(f).max() < .01:
                return x, r, K, stress, state, iteration
            p = linear(K, f); merit = float(f@f)
            for backtrack in range(24):
                alpha = 2.**(-backtrack)
                try:
                    rr, KK, ss, hh = evaluate(x+alpha*p)
                except InvalidTrial:
                    continue
                ff = rr-(1-target)*r0
                if float(ff@ff) <= (1-1e-4*alpha)*merit:
                    x = x+alpha*p; r, K, stress, state = rr, KK, ss, hh
                    break
            else:
                raise InvalidTrial('no residual-decreasing target step')
        raise InvalidTrial('target corrector iteration bound')

    root = None
    try:
        x = np.zeros(op.n); r, K, stress, state = evaluate(x); r0 = r.copy()
        if abs(r).max() < .01:
            load = 1.
        else:
            load = .1
            while True:
                entry = dict(load_fraction=load)
                report['initial_stages'].append(entry)
                try:
                    x, r, K, stress, state, iterations = target_root(np.zeros(op.n), load)
                    entry.update(converged=True, iterations=iterations)
                    break
                except InvalidTrial as error:
                    entry.update(converged=False, stop=str(error))
                    load *= .5
                    if load < 1e-6:
                        raise InvalidTrial('no initial force-continuation root')
            scale = np.sqrt(energy(r0))

            def inner(u, l, v, k):
                return float(u@(elastic@v)+scale**2*l*k)

            def augmented(K, tu, tl):
                return sparse.bmat([[K, sparse.csc_matrix(-r0.reshape(-1, 1))],
                    [sparse.csc_matrix((elastic@tu).reshape(1, -1)),
                     sparse.csc_matrix([[scale**2*tl]])]], format='csc')

            tu, tl = linear(K, r0), 1.
            length = np.sqrt(inner(tu, tl, tu, tl)); tu /= length; tl /= length
            ds = .05*scale
            for arc in range(max_arcs):
                xp, lp = x+ds*tu, load+ds*tl
                trial, fraction = xp.copy(), lp
                entry = dict(arc=arc, start_fraction=load, arc_length=ds)
                report['arcs'].append(entry)
                try:
                    rr, KK, ss, hh = evaluate(trial)
                    for iteration in range(30):
                        f = rr-(1-fraction)*r0
                        g = inner(tu, tl, trial-xp, fraction-lp)
                        merit = energy(f)+g*g
                        if abs(f).max() < .01 and abs(g) < 1e-8*ds:
                            break
                        delta = linear(augmented(KK, tu, tl), np.r_[f, -g])
                        for backtrack in range(20):
                            alpha = 2.**(-backtrack)
                            xx, ll = trial+alpha*delta[:-1], fraction+alpha*delta[-1]
                            try:
                                rrr, KKK, sss, hhh = evaluate(xx)
                            except InvalidTrial:
                                continue
                            ff = rrr-(1-ll)*r0; gg = inner(tu, tl, xx-xp, ll-lp)
                            if energy(ff)+gg*gg <= (1-1e-4*alpha)*merit:
                                trial, fraction = xx, ll
                                rr, KK, ss, hh = rrr, KKK, sss, hhh
                                break
                        else:
                            raise InvalidTrial('no arc-corrector descent step')
                    else:
                        raise InvalidTrial('arc-corrector iteration bound')
                except InvalidTrial as error:
                    entry.update(converged=False, stop=str(error))
                    ds *= .5
                    if ds < 1e-6*scale:
                        raise InvalidTrial('arc length exhausted')
                    continue
                entry.update(converged=True, load_fraction=float(fraction),
                             residual_inf=float(abs(rr-(1-fraction)*r0).max()),
                             iterations=iteration, evaluations=evaluations)
                old, old_load = x, load
                x, load, r, K, stress, state = trial, fraction, rr, KK, ss, hh
                if (old_load-1)*(load-1) <= 0:
                    start = old+(1-old_load)/(load-old_load)*(x-old)
                    x, r, K, stress, state, _ = target_root(start, 1.)
                    load = 1.
                    break
                tangent = linear(augmented(K, tu, tl), np.r_[np.zeros(op.n), 1.])
                uu, ll = tangent[:-1], float(tangent[-1])
                length = np.sqrt(inner(uu, ll, uu, ll)); uu /= length; ll /= length
                if inner(uu, ll, tu, tl) < 0:
                    uu, ll = -uu, -ll
                tu, tl = uu, ll
                if iteration < 4:
                    ds = min(.25*scale, ds*1.5)
                elif iteration > 10:
                    ds *= .5
                if arc % 20 == 0:
                    report.update(evaluations=evaluations, last_load_fraction=float(load))
                    notify(report)
            else:
                raise LimitExceeded('global arc count exhausted')
        # Only the true external force and exact original law can emit a root.
        r, K, stress, state = evaluate(x)
        report.update(last_load_fraction=float(load), final_residual_inf=float(abs(r).max()))
        if load != 1. or abs(r).max() >= .01:
            raise InvalidTrial('original-force equilibrium not reached')
        root = dict(correction=x, residual=r, stress=stress, state=state)
        report['original_physics_root_found'] = True
    except (LimitExceeded, InvalidTrial) as error:
        report['stop'] = str(error)
    finally:
        report.update(evaluations=evaluations, elapsed_seconds=time.monotonic()-started,
                      accepted_history_unchanged=np.array_equal(op.history, history),
                      original_constants_restored=np.array_equal(op.constants, constants),
                      original_constants_unchanged=np.array_equal(op.constants, constants))
    return report, root


def elastic_matrix(op):
    E, nu = op.constants[:2]; G = E/(2*(1+nu))
    D = np.zeros((6, 6)); D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
    D[np.arange(3), np.arange(3)] += 2*G; D[3:, 3:] = G*np.eye(3)
    return op.matrix(np.broadcast_to(D, op.native_tangent.shape))


def run(args):
    if digest(FIXTURE) != FIXTURE_SHA256:
        raise ValueError('pinned source fixture changed')
    expected = profile(compact(FIXTURE.read_text())[0], hold=True)
    if args.input.read_text() != expected or args.cutoff_ratio != .2840254:
        raise ValueError('exact compact held-load input and original cutoff required')
    args.output.mkdir(parents=True, exist_ok=False)
    base = dict(scope=__doc__, input_sha256=digest(args.input),
                library_sha256=digest(args.library), tool_sha256=digest(__file__),
                full_original_model_accepted=False, release_ready=False)
    verify = Path(__file__).resolve().parents[1]
    base['helpers_sha256'] = {str(p.relative_to(verify)): digest(p) for p in (
        verify/'issue020/frozen_loads.py', verify/'issue020/flow_seed.py',
        verify/'issue020/small_reproducer.py', verify/'newton_direction.py',
        verify/'newton_stall.py', verify/'material_batch.c', verify/'excavation_work.py')}

    def save(progress):
        p = args.output/'results.json'; temp = p.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(base, continuation=progress), indent=2, allow_nan=False)+'\n')
        temp.replace(p)

    with native_material(args.library, args.cutoff_ratio) as update:
        op = FrozenOperator(args.snapshot, update)
        if [op.snapshot.meta[k] for k in ('step', 'inc', 'attempt', 'iteration', 'n', 'ne')] != [1, 1, 1, 1, 1154, 180]:
            raise ValueError('expected the initial compact held-load snapshot')
        pin = json.loads((Path(__file__).resolve().parents[2]/
            'issues/evidence/020-small-flow-seed.json').read_text())
        fingerprints = pin['flow_seed']['base_audit']['captured_files_sha256']
        if any(digest(args.snapshot/name) != expected for name, expected in fingerprints.items()):
            raise ValueError('snapshot differs from the pinned initial held-state capture')
        base['base_audit'] = audit(op, (1e-5,))
        force, details = assemble(expected, op)
        error = float(abs(force-op.external).max()); scale = float(abs(force).max())
        details.update(native_reconstruction_error=error, reference_force_inf=scale,
                       relative_error=error/scale, passed=error <= 1e-10*scale)
        if not details['passed']:
            raise ValueError('independent input loads disagree with capture')
        base['independent_load_check'] = details
        op.external = force  # Subsequent residuals use independently assembled input loads.
        report, root = solve_root(op, elastic_matrix(op), args.timeout,
                                  args.max_evaluations, notify=save)
        if root is not None:
            checks = yield_check(root['stress'], op.constants, op.cohesion, args.cutoff_ratio)
            if max(checks.values()) > 1e-6 or np.any(root['state'][..., 0] < op.history[..., 0]-1e-12):
                raise ValueError('original yield/history check failed')
            report['yield_check'] = checks
            np.savez(args.output/'root.npz', **root)
            root['correction'].astype('<f8').tofile(args.output/'seed.bin')
            base['seed_sha256'] = digest(args.output/'seed.bin')
    save(report)
    print(json.dumps({k: report.get(k) for k in ('original_physics_root_found',
        'final_residual_inf', 'evaluations', 'elapsed_seconds', 'stop')}))
    return 0 if root is not None else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--cutoff-ratio', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--timeout', type=float, default=60.)
    p.add_argument('--max-evaluations', type=int, default=4000)
    a = p.parse_args(); raise SystemExit(run(a))
