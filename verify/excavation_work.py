"""Independent Q8 equilibrium and virtual work for a constant-load mechanism.

Consume an exported NPZ of original plane nodes/connectivity and the two native
checkpoint states. Integrate all 27 CPE8 points with analytic Q8 shapes; no
CalculiX stiffness, force, shape routine or matrix numbering is used. Scope:
small strain, constant elastic constants/temperature/cohesion, fixed supports,
plane expansion constraints only, uniform gravity per element, and balancing
nodal forces released linearly with factor.
This checks an observed branch, not a global limit-analysis upper bound.

python3 verify/excavation_work.py FIELDS.npz --run RUN --original ORIGINAL.inp
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from riks_history import summarize
from excavation_fields import mesh_labels


def check_mesh(data, original):
    """Require the complete original mesh, in sorted original-label order."""
    nodes, elements = mesh_labels(Path(original))
    coordinates, connectivity = {}, {}
    mode = None
    with Path(original).open() as stream:
        for line in stream:
            text = line.strip()
            if not text or text.startswith("**"):
                continue
            if text.startswith("*"):
                keyword = text.split(",")[0].upper()
                mode = keyword if keyword in ("*NODE", "*ELEMENT") else None
                continue
            row = text.split(",")
            if mode == "*NODE":
                value = list(map(float, row[1:]))
                if len(value) not in (2, 3) or len(value) == 3 and value[2] != 0.:
                    raise ValueError("expected the original XY plane mesh")
                coordinates[int(row[0])] = value[:2]
            elif mode == "*ELEMENT":
                connectivity[int(row[0])] = list(map(int, row[1:]))
    index = {node: i for i, node in enumerate(nodes)}
    xy = np.array([coordinates[node] for node in nodes])
    conn = np.array([[index[node] for node in connectivity[el]] for el in elements])
    if not np.array_equal(data["coordinates"], xy) or not np.array_equal(data["connectivity"], conn):
        raise ValueError("export does not contain the complete original mesh")


def shape(xi, eta):
    """Q8 values and parent-coordinate derivatives in corner/midside order."""
    values, derivatives = [], []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        values.append(.25*(1+sx*xi)*(1+sy*eta)*(sx*xi+sy*eta-1))
        derivatives.append([.25*sx*(1+sy*eta)*(2*sx*xi+sy*eta),
                            .25*sy*(1+sx*xi)*(sx*xi+2*sy*eta)])
    values.extend([.5*(1-xi*xi)*(1-eta), .5*(1+xi)*(1-eta*eta),
                   .5*(1-xi*xi)*(1+eta), .5*(1-xi)*(1-eta*eta)])
    derivatives.extend([[-xi*(1-eta), -.5*(1-xi*xi)],
                        [.5*(1-eta*eta), -eta*(1+xi)],
                        [-xi*(1+eta), .5*(1-xi*xi)],
                        [-.5*(1-eta*eta), -eta*(1-xi)]])
    return np.array(values), np.array(derivatives).T


def audit(data):
    coordinates = np.asarray(data["coordinates"])
    connectivity = np.asarray(data["connectivity"])
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("expected original plane-node coordinates")
    if (connectivity.ndim != 2 or connectivity.shape[1] != 8
            or connectivity.dtype.kind not in "iu" or not connectivity.size
            or connectivity.min() < 0 or connectivity.max() >= len(coordinates)
            or any(len(set(row)) != 8 for row in connectivity)):
        raise ValueError("invalid Q8 connectivity")
    nn, ne = len(coordinates), len(connectivity)
    expected = {"coordinates": (nn, 2), "u_initial": (nn, 2), "u_final": (nn, 2),
                "balancing_force": (nn, 2), "fixed": (nn, 2), "gravity": (2,),
                "thickness": (ne,), "density": (ne,), "elastic": (ne, 2),
                "yield_parameters": (ne, 3), "stress_initial": (ne, 27, 6),
                "stress_final": (ne, 27, 6), "state_initial": (ne, 27, 7),
                "state_final": (ne, 27, 7), "factor": ()}
    arrays = {}
    for key, size in expected.items():
        arrays[key] = np.asarray(data[key])
        if arrays[key].shape != size or not np.isfinite(arrays[key]).all():
            raise ValueError(f"invalid or nonfinite {key}")
    if arrays["fixed"].dtype.kind != "b":
        raise ValueError("fixed DOFs must be boolean")
    E, nu = arrays["elastic"].T
    phi, cohesion, ratio = arrays["yield_parameters"].T
    if (np.any(E <= 0.) or np.any(nu <= -1.) or np.any(nu >= .5)
            or np.any(cohesion <= 0.) or np.any(phi < 0.) or np.any(phi >= 90.)
            or np.any(ratio < 0.) or np.any(arrays["thickness"] <= 0.) or np.any(arrays["density"] < 0.)):
        raise ValueError("invalid material, density or thickness")
    du = arrays["u_final"]-arrays["u_initial"]
    free = ~arrays["fixed"]
    if not np.any(np.abs(du[free]) > 0.) or np.max(np.abs(du[~free]), initial=0.) > 1.e-12:
        raise ValueError("missing mechanism displacement or moving support")
    initial, final = arrays["state_initial"], arrays["state_final"]
    dp = final[:, :, 0]-initial[:, :, 0]
    dep = (final[:, :, 1:]-initial[:, :, 1:])*[1., 1., 1., 2., 2., 2.]
    if np.min(initial[:, :, 0]) < 0. or np.min(dp) < -1.e-10 or np.max(dp) <= 0.:
        raise ValueError("missing or decreasing plastic history")
    norm = np.sqrt(2/3*np.sum(dep*dep*[1., 1., 1., .5, .5, .5], axis=2))
    if np.min(dp-norm) < -1.e-10:
        raise ValueError("PEEQ increment is smaller than the plastic-strain norm")

    internal = np.zeros((nn, 2)); internal_initial = np.zeros_like(internal)
    gravity = np.zeros_like(internal)
    plastic_work = elastic_work = internal_work = 0.
    strain_error = yield_error = 0.
    points = (-np.sqrt(3/5), 0., np.sqrt(3/5))
    weights = (5/9, 8/9, 5/9)
    for el, nodes in enumerate(connectivity):
        xy = coordinates[nodes]
        D = np.zeros((6, 6)); G = E[el]/(2*(1+nu[el]))
        D[:3, :3] = E[el]*nu[el]/((1+nu[el])*(1-2*nu[el]))
        D[np.arange(3), np.arange(3)] += 2*G
        D[3:, 3:] = G*np.eye(3)  # engineering shear
        s0, s = arrays["stress_initial"][el], arrays["stress_final"][el]
        all_stress = np.vstack((s0, s))
        tensor = np.zeros((54, 3, 3))
        tensor[:, np.arange(3), np.arange(3)] = all_stress[:, :3]
        for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
            tensor[:, i, j] = tensor[:, j, i] = all_stress[:, k]
        principal = np.linalg.eigvalsh(tensor)
        k = (1+np.sin(np.deg2rad(phi[el])))/(1-np.sin(np.deg2rad(phi[el])))
        violation = np.maximum(k*principal[:, -1]-principal[:, 0]-2*cohesion[el]*np.sqrt(k),
                               principal[:, -1]-ratio[el]*cohesion[el])
        yield_error = max(yield_error, float(np.max(violation)/cohesion[el]))
        elastic_increment = np.linalg.solve(D, (s-s0).T).T
        for iy, eta in enumerate(points):
            for ix, xi in enumerate(points):
                N, derivative = shape(xi, eta)
                jacobian = derivative@xy
                determinant = np.linalg.det(jacobian)
                if not np.isfinite(determinant) or determinant <= 0.:
                    raise ValueError("nonpositive element Jacobian")
                gradient = np.linalg.solve(jacobian, derivative)
                strain = np.zeros(6)
                strain[0] = gradient[0]@du[nodes, 0]
                strain[1] = gradient[1]@du[nodes, 1]
                strain[3] = gradient[1]@du[nodes, 0]+gradient[0]@du[nodes, 1]
                for iz in range(3):
                    gp = ix+3*iy+9*iz
                    w = weights[ix]*weights[iy]*weights[iz]*determinant*arrays["thickness"][el]/2
                    stress = s[gp]
                    internal[nodes, 0] += w*(gradient[0]*stress[0]+gradient[1]*stress[3])
                    internal[nodes, 1] += w*(gradient[0]*stress[3]+gradient[1]*stress[1])
                    internal_initial[nodes, 0] += w*(gradient[0]*s0[gp, 0]+gradient[1]*s0[gp, 3])
                    internal_initial[nodes, 1] += w*(gradient[0]*s0[gp, 3]+gradient[1]*s0[gp, 1])
                    gravity[nodes] += (w*arrays["density"][el]*N)[:, None]*arrays["gravity"]
                    mean = .5*(stress+s0[gp])
                    internal_work += w*(stress@strain)
                    plastic_work += w*(mean@dep[el, gp])
                    elastic_work += w*(mean@elastic_increment[gp])
                    strain_error = max(strain_error, float(np.max(np.abs(strain-dep[el, gp]-elastic_increment[gp]))))
    balance = arrays["balancing_force"]
    factor = float(arrays["factor"])
    external = (1-factor)*balance+factor*gravity
    residual = (external-internal)[free]
    wi = float(np.sum(internal*du)); we = float(np.sum(external*du))
    wb = float(np.sum(balance*du)); wg = float(np.sum(gravity*du))
    if abs(wg-wb) < 1.e-20 or max(abs(wi), abs(we)) < 1.e-20:
        raise ValueError("zero reference or mechanism work")
    relative_residual = float(np.linalg.norm(residual)/max(np.linalg.norm(external[free]), 1.e-30))
    initial_residual = (external-internal_initial)[free]
    relative_initial_residual = float(np.linalg.norm(initial_residual)/max(np.linalg.norm(external[free]), 1.e-30))
    work_error = abs(wi-we)/max(abs(wi), abs(we))
    energy_error = abs(wi-plastic_work-elastic_work)/max(abs(wi), 1.e-30)
    work_factor = (wi-wb)/(wg-wb)
    if (relative_residual > 1.e-8 or relative_initial_residual > 1.e-8 or work_error > 1.e-8
            or energy_error > 1.e-8 or abs(work_factor-factor) > 1.e-8
            or abs(wi-internal_work) > 1.e-8*max(abs(wi), 1.e-30)
            or strain_error > 1.e-10 or yield_error > 1.e-6 or plastic_work <= 0.):
        raise ValueError(f"mechanism audit failed: equilibrium {relative_residual:.3g}, work {work_error:.3g}, "
                         f"strain {strain_error:.3g}, yield {yield_error:.3g}")
    return dict(passed=True, original_nodes=nn, active_elements=ne, integration_points=27*ne,
                mechanical_dofs=int(free.sum()), physical_factor=factor, virtual_work_factor=work_factor,
                relative_l2_residual=relative_residual, maximum_independent_residual=float(np.max(abs(residual))),
                relative_initial_l2_residual=relative_initial_residual,
                relative_virtual_work_error=work_error, internal_work=wi, external_work=we,
                relative_energy_identity_error=energy_error,
                plastic_work=plastic_work, elastic_work=elastic_work,
                maximum_constitutive_strain_error=strain_error, maximum_yield_excess_over_cohesion=yield_error,
                minimum_peeq_increment=float(dp.min()), maximum_peeq_increment=float(dp.max()))


def audit_archive(path, run, original):
    path, run, original = Path(path), Path(run), Path(original)
    status = json.loads((run/"status.json").read_text())
    if (type(status.get("exit")) is not int or status["exit"] != 0
            or status.get("timeout") is not False or status.get("interrupted", False)):
        raise ValueError("run did not complete successfully")
    manifest = json.loads((run/"manifest.json").read_text())
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        sources = {"input_sha256": run/"job.inp", "checkpoint_sha256": run/"job.rin",
                   "restart_sha256": run/"job.rout", "original_sha256": original}
        for key, source in sources.items():
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if metadata[key] != digest or key in manifest and manifest[key] != digest:
                raise ValueError(f"changed source: {key}")
        if metadata["binary_sha256"] != manifest["binary_sha256"]:
            raise ValueError("solver provenance differs from the run manifest")
        ratio = float(manifest["CCX_MC_TCUT_RATIO"])
        if not np.allclose(data["yield_parameters"][:, 2], ratio, rtol=0., atol=1.e-15):
            raise ValueError("cutoff ratio differs from the run manifest")
        check_mesh(data, original)
        offset = manifest["physical_start"]
        history = summarize(run, manifest["arc_goal"], offset=offset, scale=1-offset,
                            max_factor=manifest["max_factor"], target=1.)
        factors = offset+(1-offset)*np.atleast_2d(np.loadtxt(run/"job.riks"))[:, 3]
        if (not history["segment_complete"] or np.max(abs(factors-offset)) > 1.e-10
                or abs(float(data["factor"])-history["mapped_last_factor"]) > 1.e-12):
            raise ValueError("incomplete or nonconstant-load continuation")
        result = audit(data)
    result["provenance"] = metadata
    result["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit_archive(args.archive, args.run, args.original), indent=2, allow_nan=False))
