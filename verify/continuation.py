"""Displacement-only cylindrical arc-length reference for issue 006.

This is an executable algorithm prototype and analytical acceptance reference.
It does not add *STATIC,RIKS to CalculiX. The callback returns internal force
and its tangent for the current displacement; loads are proportional.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class State:
    displacement: np.ndarray
    load_factor: float
    arc_length: float
    iterations: int
    cutbacks: int


def trace(internal, reference_load, steps, initial_arc, min_arc=None, max_arc=None,
          max_iterations=25, tolerance=1e-10):
    """Trace equilibrium, committing state only after equilibrium and arc checks.

    The same tangent solves the residual and reference-load directions together.
    Root/predictor orientation follows the last accepted displacement increment.
    A failed correction halves the arc and restarts from the accepted state.
    """
    load = np.asarray(reference_load, dtype=float)
    minimum = initial_arc / 1024 if min_arc is None else min_arc
    maximum = initial_arc if max_arc is None else max_arc
    if (load.ndim != 1 or not np.isfinite(load).all() or np.linalg.norm(load) == 0
            or not 0 < minimum <= initial_arc <= maximum or steps <= 0 or max_iterations < 1 or tolerance <= 0):
        raise ValueError("invalid continuation load or controls")
    displacement, load_factor, previous = np.zeros_like(load), 0.0, None
    force, tangent = internal(displacement)
    if np.linalg.norm(force) > tolerance * np.linalg.norm(load):
        raise ValueError("initial zero displacement is not an equilibrium")
    results, arc = [], initial_arc
    for _ in range(steps):
        cutbacks = 0
        while True:
            trial, factor = displacement.copy(), load_factor
            accepted = False
            try:
                _, tangent = internal(displacement)
                direction = np.linalg.solve(tangent, load)
                direction_norm = np.linalg.norm(direction)
                if not np.isfinite(direction_norm) or direction_norm == 0:
                    raise ValueError("invalid predictor")
                sign = -1 if previous is not None and direction @ previous < 0 else 1
                predictor = sign * arc * (direction / direction_norm)
                trial += predictor
                factor += sign * arc / direction_norm
                for iteration in range(1, max_iterations + 1):
                    force, tangent = internal(trial)
                    residual = factor * load - force
                    increment = trial - displacement
                    if (np.linalg.norm(residual) <= tolerance * np.linalg.norm(load)
                            and abs(increment @ increment - arc * arc) <= tolerance * arc * arc):
                        accepted = True
                        break
                    # Two right-hand sides, one factorisation.
                    correction, direction = np.linalg.solve(tangent, np.column_stack((residual, load))).T
                    direction_norm = np.linalg.norm(direction)
                    if not np.isfinite(direction_norm) or direction_norm == 0:
                        raise ValueError("invalid correction direction")
                    unit = direction / direction_norm
                    base = increment + correction
                    projection = unit @ base
                    constant = base @ base - arc * arc
                    discriminant = projection * projection - constant
                    roundoff = 64 * np.finfo(float).eps * (projection * projection + abs(constant) + arc * arc)
                    if not np.isfinite(discriminant) or discriminant < -roundoff:
                        raise ValueError("the correction line does not intersect the arc")
                    root = np.sqrt(max(discriminant, 0.0))
                    candidates = (-projection + root, -projection - root)
                    z = max(candidates, key=lambda z: (base + z * unit) @ predictor)
                    trial += correction + z * unit
                    factor += z / direction_norm
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                accepted = False
            if accepted and np.isfinite(trial).all() and np.isfinite(factor):
                previous = trial - displacement
                displacement, load_factor = trial, float(factor)
                results.append(State(displacement.copy(), load_factor, arc, iteration, cutbacks))
                arc = min(maximum, max(minimum, arc * np.sqrt(4 / iteration)))
                break
            cutbacks += 1
            arc /= 2
            if arc < minimum:
                raise RuntimeError(f"continuation failed after {len(results)} accepted increments: arc below minimum")
    return results


def two_bar(displacement, half_span=1.0, height=0.2, axial_rigidity=1000.0):
    """Symmetric two-bar truss, downward apex displacement; engineering axial strain.

    P(d)=2EA/L0 * (L0/L - 1)*(h-d), L=sqrt(a^2+(h-d)^2).
    This constitutive convention must be matched by any later FE comparison.
    """
    y = height - float(displacement[0])
    length = np.hypot(half_span, y)
    initial = np.hypot(half_span, height)
    scale = 2 * axial_rigidity / initial
    force = scale * (initial / length - 1) * y
    tangent = scale * (1 - initial * half_span**2 / length**3)
    return np.array([force]), np.array([[tangent]])
