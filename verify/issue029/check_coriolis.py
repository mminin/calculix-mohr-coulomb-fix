#!/usr/bin/env python3
"""Replay small captured Coriolis problems against the MT production patch.

Reconstruct the complete Fortran source from candidate 0030's full-context
patch; it is the same source that normal --mt builds apply. Check eigenpair
residuals in D-w*w*I+i*w*C and compare roots with an independently scaled
2N-dimensional companion formulation. Captured legacy eigenpairs are negative
controls. No finite-element mesh or solver acceptance tolerance is changed.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PATCH = '0030-converge-coriolis-eigenpairs-with-lapack-qz.patch'


def source(target, legacy=False):
    text = (ROOT/'patches'/target/'candidate'/PATCH).read_text()
    hunks = list(re.finditer(r'^@@ -1,(\d+) \+1,(\d+) @@.*\n', text, re.M))
    if len(hunks) != 1:
        raise ValueError('expected one complete-source patch hunk')
    result = []
    for line in text[hunks[0].end():].splitlines(keepends=True):
        if line[:1] in (' ', '-' if legacy else '+'):
            result.append(line[1:])
    if len(result) != int(hunks[0].group(1 if legacy else 2)):
        raise ValueError('incomplete reconstructed Fortran source')
    return ''.join(result)


def compile_library(target, output, qz_stub=None):
    output.mkdir(parents=True)
    f = output/'coriolissolve.f'; f.write_text(source(target))
    # ident2 only sorts the existing complex roots by real part. Include the
    # actual routine as a tiny fixture so this replay works without a build cache.
    identity = Path(__file__).parent/'coriolis/ident2.f'
    cmd = ['gfortran', '-O2', '-Wall', '-fPIC', '-shared', str(f), str(identity)]
    if qz_stub is None:
        cmd += ['-llapack', '-lblas']
    else:
        cmd.append(str(qz_stub))
    lib = output/'coriolis.so'
    subprocess.run([*cmd, '-o', str(lib)], check=True, capture_output=True, text=True)
    return lib


def solve(library, cc, d, requested, expected_modes=None):
    cc = np.array(cc, dtype=np.float64, order='F')
    d = np.array(d, dtype=np.float64)
    n = len(d)
    if cc.shape != (n, n) or not 0 < requested <= n:
        raise ValueError('invalid reduced problem shape')
    a, b, x, temp = [np.zeros((n, n), dtype=np.complex128, order='F') for _ in range(4)]
    alpha, beta, roots = [np.zeros(n, dtype=np.complex128) for _ in range(3)]
    iterations = np.zeros(n, dtype=np.int32)
    nn, count = ctypes.c_int(n), ctypes.c_int(requested)
    ptr = lambda z: z.ctypes.data_as(ctypes.c_void_p)
    lib = ctypes.CDLL(str(library.resolve()))
    lib.coriolissolve_.restype = None
    lib.coriolissolve_(ptr(cc), ctypes.byref(nn), ptr(a), ptr(b), ptr(x), ptr(alpha), ptr(beta),
                       ptr(roots), ptr(iterations), ptr(d), ptr(temp), ctypes.byref(count))
    expected = requested if expected_modes is None else expected_modes
    if count.value != expected:
        raise ValueError(f'returned {count.value} roots, expected {expected} (requested {requested})')
    return roots[:count.value], x[:, :count.value]


def residuals(cc, d, roots, vectors):
    cc, d = np.asarray(cc), np.asarray(d)
    if not np.isfinite(roots).all() or not np.isfinite(vectors).all():
        raise ValueError('nonfinite eigenpair')
    result = []
    for w, z in zip(roots, vectors.T):
        norm = (max(abs(d))+abs(w)**2+abs(w)*np.linalg.norm(cc, np.inf))*np.linalg.norm(z, np.inf)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('zero/nonfinite eigenpair normalization')
        r = (d-w*w)*z+1j*w*(cc@z)
        result.append(float(np.linalg.norm(r, np.inf)/norm))
    return result


def assess(library, cc, d, requested, expected_modes=None):
    cc, d = np.array(cc), np.array(d)
    roots, vectors = solve(library, cc, d, requested, expected_modes)
    residual = residuals(cc, d, roots, vectors)
    # Scaling keeps both companion blocks near unity. This solves a different
    # linearization from the production Newton/QZ corrections.
    scale = np.sqrt(max(abs(d)))
    n = len(d)
    h = np.block([[np.zeros((n, n)), np.eye(n)], [np.diag(d)/scale**2, 1j*cc/scale]])
    oracle = list(np.linalg.eigvals(h)*scale)
    errors = []
    for w in roots:
        index = int(np.argmin(abs(np.array(oracle)-w)))
        # Near-zero rotor roots are ill conditioned relative to their own
        # tiny value. Use the problem's frequency scale for this independent
        # normwise cross-check; the original polynomial residual still gates
        # every eigenpair at 1e-12, and release-output tolerances are unchanged.
        errors.append(float(abs(oracle.pop(index)-w)/scale))
    return dict(modes=len(roots), requested_modes=requested, residuals=residual, companion_scaled_errors=errors,
        roots=[[float(w.real), float(w.imag)] for w in roots],
        passed=bool(residual) and max(residual) <= 1e-12 and max(errors) <= 1e-10)


def fixture(path):
    data = json.loads(path.read_text())
    cc, d = np.array(data['cc']), np.array(data['d'])
    roots = np.array(data['legacy_roots'])
    vectors = np.array(data['legacy_vectors'])
    legacy = residuals(cc, d, roots[:, 0]+1j*roots[:, 1], vectors[:, :, 0]+1j*vectors[:, :, 1])
    return data, legacy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--target', choices=('2.21', 'master'), nargs='+', default=['2.21', 'master'])
    a = p.parse_args(); a.output.mkdir(parents=True)
    report = dict(scope=__doc__, targets={}, full_mt_qualified=False)
    for target in a.target:
        lib = compile_library(target, a.output/target)
        rows = []
        for path in sorted((Path(__file__).parent/'coriolis').glob('rotor*.json')):
            data, legacy = fixture(path)
            row = assess(lib, data['cc'], data['d'], data['requested_modes'], data.get('expected_modes'))
            row.update(fixture=path.name, fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       legacy_residuals=legacy, legacy_fails_accuracy=max(legacy)>1e-10)
            rows.append(row)
        report['targets'][target] = dict(cases=rows, source_sha256=hashlib.sha256(source(target).encode()).hexdigest(),
            passed=bool(rows) and all(r['passed'] and r['legacy_fails_accuracy'] for r in rows))
    report['passed'] = all(t['passed'] for t in report['targets'].values())
    (a.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({t: dict(passed=v['passed'], worst_residual=max(max(r['residuals']) for r in v['cases']))
                      for t, v in report['targets'].items()}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
