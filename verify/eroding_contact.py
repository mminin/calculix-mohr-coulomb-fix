"""Frictionless penalty-contact oracle on rebuilt C3D8 surfaces (issue 009).

This reference uses explicit slave/master candidates and planar triangles of
quadrilateral faces. It is not CalculiX contact, a broad-phase search, CCD or
massless contact. It reports the contact-only spectral time-step limit; a
solver must also include structural stiffness and its integration scheme.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Contact:
    forces: np.ndarray
    energy: float
    penetration: float
    critical_dt: float
    pairs: list


def project(point, triangle):
    a, b, c = triangle
    ab, ac = b-a, c-a
    normal = np.cross(ab, ac)
    norm = np.linalg.norm(normal)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("degenerate contact triangle")
    normal /= norm
    gap = (point-a) @ normal
    projected = point - gap*normal
    gram = np.array([[ab@ab, ab@ac], [ab@ac, ac@ac]])
    v, w = np.linalg.solve(gram, [ab@(projected-a), ac@(projected-a)])
    weights = np.array([1-v-w, v, w])
    if weights.min() < -1e-12:
        return None
    weights = np.maximum(weights, 0)
    weights /= weights.sum()
    return float(gap), normal, weights


def penalty(mesh, coordinates, slave_nodes, master_faces, stiffness):
    coordinates = np.asarray(coordinates, dtype=float)
    slaves = np.asarray(slave_nodes)
    if slaves.ndim == 1 and slaves.size == 0:
        slaves = np.array([], dtype=int)
    if (coordinates.shape != mesh.coordinates.shape or not np.isfinite(coordinates).all()
            or slaves.ndim != 1 or not np.issubdtype(slaves.dtype, np.integer)
            or len(set(slaves)) != len(slaves) or not np.isfinite(stiffness) or stiffness <= 0):
        raise ValueError("invalid contact coordinates, slave nodes or stiffness")
    if len(slaves) and (slaves.min() < 0 or slaves.max() >= len(coordinates)):
        raise ValueError("invalid slave node index")
    current_surface = set(mesh.surface())
    masters = list(master_faces)
    if len(set(masters)) != len(masters) or any(face not in current_surface for face in masters):
        raise ValueError("master faces must belong to the rebuilt active surface")
    mass = mesh.lumped_mass()
    if (mass[slaves] <= 0).any():
        raise ValueError("contact slave has no active mass")
    forces, matrix = np.zeros_like(coordinates), np.zeros((coordinates.size, coordinates.size))
    inverse_sqrt_mass = np.zeros(len(mass))
    inverse_sqrt_mass[mass > 0] = 1 / np.sqrt(mass[mass > 0])
    energy, penetration, pairs = 0.0, 0.0, []
    for slave in slaves:
        adjacent = [cell for cell in mesh.cells[mesh.active] if slave in cell]
        neighbours = set(np.concatenate(adjacent))
        candidates = []
        for face in masters:
            if neighbours.intersection(face.nodes):
                continue  # exclude local self-contact with the cell and its neighbours
            for local in ((0, 1, 2), (0, 2, 3)):
                nodes = np.array(face.nodes)[list(local)]
                hit = project(coordinates[slave], coordinates[nodes])
                if hit is not None:
                    gap, normal, weights = hit
                    # Choose the nearest projected surface before checking its sign.
                    candidates.append((abs(gap), gap, normal, nodes, weights, face))
        if not candidates:
            continue
        _, gap, normal, nodes, weights, face = min(candidates, key=lambda hit: hit[0])
        if gap >= 0:
            continue
        direction = np.zeros_like(coordinates)
        direction[slave] = normal
        direction[nodes] -= weights[:, None]*normal
        forces += -stiffness*gap*direction
        scaled = (direction*inverse_sqrt_mass[:, None]).ravel()
        matrix += stiffness*np.outer(scaled, scaled)
        energy += stiffness*gap*gap/2
        penetration = max(penetration, -gap)
        pairs.append((int(slave), face.element, face.side))
    maximum = np.linalg.eigvalsh(matrix)[-1] if pairs else 0.0
    critical_dt = 2 / np.sqrt(maximum) if maximum > 0 else np.inf
    return Contact(forces, energy, penetration, float(critical_dt), pairs)
