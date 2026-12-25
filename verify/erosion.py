"""C3D8 erosion bookkeeping reference for issues 008 and 009.

This prototype supplies acceptance oracles for a later CalculiX driver patch.
It does not implement a CalculiX keyword or change any solver binary. Mass is
reference-configuration lumped mass; deleted mass, momentum and kinetic energy
are recorded explicitly rather than being silently counted as conserved.
"""
from dataclasses import dataclass
import itertools

import numpy as np

NATURAL = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
# Outward node order, preserving CalculiX's S1...S6 face numbering.
FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
         (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


@dataclass(frozen=True)
class Face:
    element: int
    side: int
    nodes: tuple


class HexMesh:
    def __init__(self, coordinates, cells, density=1.0):
        self.coordinates = np.array(coordinates, dtype=float, copy=True)
        connectivity = np.asarray(cells)
        if (self.coordinates.ndim != 2 or self.coordinates.shape[1] != 3 or not np.isfinite(self.coordinates).all()
                or connectivity.ndim != 2 or connectivity.shape[1] != 8 or len(connectivity) == 0
                or not np.issubdtype(connectivity.dtype, np.integer)):
            raise ValueError("expected finite 3D coordinates and integer eight-node cells")
        self.cells = connectivity.copy()
        if (self.cells.min() < 0 or self.cells.max() >= len(self.coordinates) or any(len(set(c)) != 8 for c in self.cells)
                or len({tuple(sorted(c)) for c in self.cells}) != len(self.cells)):
            raise ValueError("invalid cell node indices")
        rho = np.broadcast_to(np.asarray(density, dtype=float), (len(self.cells),))
        if not np.isfinite(rho).all() or (rho <= 0).any():
            raise ValueError("density must be finite and positive")
        self.shape, self.derivative = [], []
        for point in itertools.product((-1 / np.sqrt(3), 1 / np.sqrt(3)), repeat=3):
            factors = (1 + NATURAL * point) / 2
            self.shape.append(factors.prod(axis=1))
            self.derivative.append(np.column_stack([
                NATURAL[:, axis] / 2 * factors[:, [j for j in range(3) if j != axis]].prod(axis=1)
                for axis in range(3)]))
        self.shape, self.derivative = np.array(self.shape), np.array(self.derivative)
        self.reference_det = self.jacobians(self.coordinates)
        if not np.isfinite(self.reference_det).all() or (self.reference_det <= 0).any():
            raise ValueError("initial cells must have positive Jacobians")
        self.cell_nodal_mass = rho[:, None] * (self.reference_det @ self.shape)
        self.active = np.ones(len(self.cells), dtype=bool)
        self.deleted_mass = 0.0
        self.deleted_momentum = np.zeros(3)
        self.deleted_kinetic_energy = 0.0

    def jacobians(self, coordinates):
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.shape != self.coordinates.shape or not np.isfinite(coordinates).all():
            raise ValueError("invalid current coordinates")
        return np.array([[np.linalg.det(d.T @ coordinates[cell]) for d in self.derivative] for cell in self.cells])

    def lumped_mass(self):
        mass = np.zeros(len(self.coordinates))
        np.add.at(mass, self.cells[self.active].ravel(), self.cell_nodal_mass[self.active].ravel())
        return mass

    def erode(self, peeq, threshold, velocities, *, accepted=True, fraction=1.0,
              coordinates=None, min_jacobian_ratio=1e-6):
        velocities = np.asarray(velocities, dtype=float)
        if velocities.shape != self.coordinates.shape or not np.isfinite(velocities).all():
            raise ValueError("invalid nodal velocities")
        selected = np.zeros(len(self.cells), dtype=bool)
        if accepted:
            peeq = np.asarray(peeq, dtype=float)
            if (peeq.shape != self.reference_det.shape or not np.isfinite(peeq[self.active]).all() or (peeq[self.active] < 0).any()
                    or not np.isfinite(threshold) or threshold < 0 or not 0 < fraction <= 1
                    or not np.isfinite(min_jacobian_ratio) or min_jacobian_ratio < 0):
                raise ValueError("invalid erosion criterion or integration-point state")
            selected = (peeq > threshold).mean(axis=1) >= fraction
            if coordinates is not None:
                selected |= (self.jacobians(coordinates) / self.reference_det <= min_jacobian_ratio).any(axis=1)
        selected &= self.active
        before = self.lumped_mass()
        removed = np.zeros(len(self.coordinates))
        np.add.at(removed, self.cells[selected].ravel(), self.cell_nodal_mass[selected].ravel())
        self.active[selected] = False
        after = self.lumped_mass()
        mass = float(removed.sum())
        momentum = (removed[:, None] * velocities).sum(axis=0)
        kinetic = float((removed[:, None] * velocities**2).sum() / 2)
        self.deleted_mass += mass
        self.deleted_momentum += momentum
        self.deleted_kinetic_energy += kinetic
        return {"elements": np.flatnonzero(selected), "orphan_nodes": np.flatnonzero((before > 0) & (after == 0)),
                "removed_mass": mass, "removed_momentum": momentum, "removed_kinetic_energy": kinetic}

    def surface(self):
        owners = {}
        for element in np.flatnonzero(self.active):
            for side, local in enumerate(FACES, 1):
                nodes = tuple(int(self.cells[element, n]) for n in local)
                owners.setdefault(tuple(sorted(nodes)), []).append(Face(int(element), side, nodes))
        if any(len(faces) > 2 for faces in owners.values()):
            raise ValueError("non-manifold face shared by more than two active cells")
        return [faces[0] for faces in owners.values() if len(faces) == 1]
