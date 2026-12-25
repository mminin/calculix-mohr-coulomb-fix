#!/usr/bin/env python3
"""Audit captured native relaxation masses against independent elastic stiffness.

Restricted to the small-strain, constant-isotropic-elasticity CPE8 capture used
for issue 027. Agreement with the captured assembled tangent is required before
interpreting any elastic stability estimate. This does not establish nonlinear
equilibrium, material unloading, or full-release capacity.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse import linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_stall import Snapshot, kinematics, unpack


def audit(directory, alpha, policy='current'):
    if not 0 <= alpha < 1:
        raise ValueError('local damping must be in [0,1)')
    snapshot = Snapshot(directory)
    meta = snapshot.meta
    elements, _, equations, B, volume = kinematics(snapshot)
    properties = snapshot.read('elcon', (meta['nmat'], meta['ntmat'], meta['ncmat']+1))
    material = snapshot.read('ielmat', (meta['ne'], meta['matstride']), snapshot.integer)[elements, 0]-1
    props = properties[:, -1, 1:3]
    for rows, reference in zip(properties, props):
        active = rows[:, 1:3][rows[:, 1] > 0]
        if not len(active) or not np.all(active == reference):
            raise ValueError('requires constant isotropic elastic properties')
    E, nu = props[material].T
    if not np.all((E > 0) & (nu > -1) & (nu < .5)):
        raise ValueError('invalid elastic properties')
    D = np.zeros((len(elements), 3, 3))
    factor = E/((1+nu)*(1-2*nu))
    D[:, 0, 0] = D[:, 1, 1] = factor*(1-nu)
    D[:, 0, 1] = D[:, 1, 0] = factor*nu
    D[:, 2, 2] = E/(2*(1+nu))
    rows = np.broadcast_to(equations[:, :, None], (len(elements), 16, 16))
    columns = np.broadcast_to(equations[:, None, :], rows.shape)
    valid = (rows >= 0) & (columns >= 0)

    def assemble(C):
        local = np.einsum('egai,egab,egbj,eg->eij', B, C, B, volume, optimize=True)
        return sparse.coo_matrix((local[valid], (rows[valid], columns[valid])),
                                 shape=(meta['n'], meta['n'])).tocsr()

    tangent = unpack(snapshot.read('xstiff', (meta['ne'], 27, 42))[elements])
    plane = tangent[:, :, [0, 1, 3]][:, :, :, [0, 1, 3]]
    native = snapshot.matrix()
    independent = assemble(plane)
    elastic = assemble(np.broadcast_to(D[:, None], plane.shape))
    delta = independent-native
    error = float(np.max(abs(delta.data))/np.max(abs(native.data))) if delta.nnz else 0.
    if not error < 1e-7:
        raise ValueError(f'captured tangent assembly mismatch: {error}')
    mass = snapshot.read('relax_mass')
    if len(mass) != meta['n'] or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError('invalid captured native masses')
    scale = 1.1*(1+alpha)/4
    reconstruction = scale*np.asarray(abs(native).sum(axis=1)).ravel()
    lower = scale*np.asarray(abs(elastic).sum(axis=1)).ravel()
    if policy == 'elastic-bound':
        reconstruction = np.maximum(reconstruction, lower)
    elif policy != 'current':
        raise ValueError('unknown mass policy')
    mass_error = float(np.max(abs(reconstruction-mass))/np.max(mass))
    if not mass_error < 1e-10:
        raise ValueError(f'native mass reconstruction mismatch: {mass_error}')
    if not np.all(lower > 0):
        raise ValueError('nonpositive independent elastic mass bound')
    ratio = mass/lower
    inverse = np.sqrt(1/mass)
    operator = linalg.LinearOperator(native.shape,
                                    matvec=lambda v: inverse*(elastic@(inverse*v)))
    values, vectors = linalg.eigsh(operator, k=1, which='LA', tol=1e-7, maxiter=500,
                                  v0=np.random.default_rng(0).normal(size=meta['n']))
    eigenvalue = float(values[-1])
    residual = float(np.linalg.norm(operator@vectors[:, 0]-eigenvalue*vectors[:, 0])/
                     max(1., abs(eigenvalue)))
    if not residual < 1e-6:
        raise ValueError(f'elastic eigenpair residual too large: {residual}')
    return dict(scope=__doc__, diagnostic_only=True, mass_policy=policy, step=meta['step'], increment=meta['inc'],
                equations=meta['n'], elements=len(elements), local_damping=alpha,
                properties_E_nu=props.tolist(), independent_current_matrix_relative_error=error,
                native_mass_reconstruction_relative_error=mass_error,
                quantile_probabilities=[0, .001, .01, .1, .5, 1],
                native_to_elastic_mass_ratio_quantiles=np.quantile(ratio, [0, .001, .01, .1, .5, 1]).tolist(),
                equations_below_elastic_bound=int(np.sum(ratio < 1-1e-8)),
                elastic_scaled_largest_eigenvalue=eigenvalue, eigen_residual=residual,
                unit_step_undamped_elastic_stability_threshold=4.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--alpha', type=float, default=.8)
    parser.add_argument('--policy', choices=('current', 'elastic-bound'), default='current')
    args = parser.parse_args()
    result = audit(args.snapshot, args.alpha, args.policy)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
