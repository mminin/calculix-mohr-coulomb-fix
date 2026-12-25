"""Numerical static load bound from a compatible Q8 fragment velocity.

For every admissible stress, sigma:epsilon <= support(epsilon). Thus equilibrium
with F(lambda)=(1-lambda)*B+lambda*G requires
lambda <= (integral support - B.v)/((G-B).v), provided (G-B).v > 0.
This necessary condition uses the yield surface, not an assumed flow rule or
an observed solution branch. It applies to this discrete small-strain model;
it is not a capacity calculation for the unmeshed physical cavity.

The deliberately narrow input reader accepts the original two-step excavation
format only. It reads geometry, supports, loads and final-temperature yield
parameters directly. The witness supplies node-compatible velocities, never
loads or stresses. No optimizer, solver binary or checkpoint is needed.

python3 verify/fragment_limit.py ORIGINAL.inp WITNESS.json --output REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from excavation_work import shape


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_deck(path, connector=None):
    """Reject loads/constraints outside the small supported input vocabulary."""
    blocks = []
    step = 0
    for line in Path(path).read_text().splitlines():
        text = line.strip()
        if not text or text.startswith("**"):
            continue
        if text.startswith("*"):
            fields = [x.strip().upper() for x in text.split(",")]
            key = fields[0]
            options = dict(x.split("=", 1) for x in fields[1:] if "=" in x)
            require(all("=" in x for x in fields[1:]), "unsupported keyword flag")
            if key == "*STEP":
                step += 1
            blocks.append((step, key, options, []))
        else:
            require(bool(blocks), "data before first keyword")
            blocks[-1][3].append([x.strip() for x in text.split(",") if x.strip()])
    allowed = {"*NODE", "*ELEMENT", "*NSET", "*ELSET", "*MATERIAL", "*ELASTIC",
               "*MOHR COULOMB", "*MOHR COULOMB HARDENING", "*DENSITY",
               "*SOLID SECTION", "*AMPLITUDE", "*BOUNDARY", "*INITIAL CONDITIONS",
               "*STEP", "*STATIC", "*TEMPERATURE", "*CLOAD", "*DLOAD",
               "*EL PRINT", "*NODE PRINT", "*END STEP"}
    require(step == 2 and all(k in allowed for _, k, _, _ in blocks),
            "expected supported two-step small-strain deck")

    def one(key, at=None):
        matches = [(o, r) for s, k, o, r in blocks if k == key and (at is None or s == at)]
        require(len(matches) == 1, f"expected one {key} block at step {at}")
        return matches[0]

    node_options, rows = one("*NODE", 0)
    require(set(node_options) == {"NSET"}, "unsupported node coordinates/options")
    nodes = {}
    for row in rows:
        n = int(row[0]); xy = np.array(list(map(float, row[1:])))
        require(n not in nodes and len(xy) in (2, 3) and np.isfinite(xy).all()
                and (len(xy) == 2 or xy[2] == 0.), "invalid or duplicate plane node")
        nodes[n] = xy[:2]
    element_options, rows = one("*ELEMENT", 0)
    require(set(element_options) == {"TYPE", "ELSET"} and element_options["TYPE"] == "CPE8",
            "expected full-integration CPE8")
    elements = {}
    for row in rows:
        e = int(row[0]); ns = list(map(int, row[1:]))
        require(e not in elements and len(ns) == len(set(ns)) == 8
                and all(n in nodes for n in ns), "invalid or duplicate Q8 element")
        elements[e] = ns
    require(nodes and elements, "empty mesh")
    sets = {node_options["NSET"]: set(nodes)}
    for s, k, options, rows in blocks:
        if k == "*NSET":
            require(s == 0 and set(options) == {"NSET"}, "unsupported node set")
            name = options["NSET"]
            require(name not in sets, "duplicate node set")
            sets[name] = {int(n) for row in rows for n in row}
            require(sets[name] <= nodes.keys(), "unknown set node")
    fixed = set()
    options, rows = one("*BOUNDARY", 0)
    require(not options, "unsupported boundary options")
    for target, first, last, value in rows:
        require(float(value) == 0. and 1 <= int(first) <= int(last) <= 2,
                "expected fixed plane supports")
        ids = sets.get(target.upper(), {int(target)} if target.isdigit() else set())
        require(bool(ids) and ids <= nodes.keys(), "unknown boundary target")
        fixed.update((n, d-1) for n in ids for d in range(int(first), int(last)+1))
    require(sum(k == "*BOUNDARY" for _, k, _, _ in blocks) == 1,
            "changing supports are unsupported")
    # Multiple strengths are allowed, with common density and thickness. All
    # cells except the connector have zero strain, so only the connector's
    # yield support enters. Still validate a complete, unambiguous assignment.
    element_sets = {element_options["ELSET"]: set(elements)}
    material_blocks = {}; current = None; sections = []
    for s, key, options, rows in blocks:
        if key == "*ELSET":
            require(s == 0 and set(options) == {"ELSET"}
                    and options["ELSET"] not in element_sets, "unsupported element set")
            ids = {int(x) for row in rows for x in row}
            require(ids and ids <= elements.keys(), "unknown set element")
            element_sets[options["ELSET"]] = ids
        elif key == "*MATERIAL":
            require(set(options) == {"NAME"} and options["NAME"] not in material_blocks,
                    "invalid or duplicate material")
            current = options["NAME"]; material_blocks[current] = {}
        elif key in {"*MOHR COULOMB", "*MOHR COULOMB HARDENING", "*DENSITY"}:
            require(current is not None and not options and key not in material_blocks[current],
                    "invalid or duplicate material property")
            material_blocks[current][key] = rows
        elif key == "*SOLID SECTION":
            require(set(options) == {"ELSET", "MATERIAL"} and len(rows) == 1
                    and len(rows[0]) == 1, "unsupported material assignment")
            sections.append((options, float(rows[0][0])))
    properties = {}
    for name, rows in material_blocks.items():
        require(set(rows) == {"*MOHR COULOMB", "*MOHR COULOMB HARDENING", "*DENSITY"},
                "incomplete material")
        mc = np.array(rows["*MOHR COULOMB"], dtype=float)
        require(mc.shape == (2, 3) and np.isfinite(mc).all()
                and np.array_equal(mc[:, 2], [0., 1.]) and mc[0, 0] == mc[1, 0],
                "expected temperature-independent friction at temperatures 0 and 1")
        hardening = np.array(rows["*MOHR COULOMB HARDENING"], dtype=float)
        require(hardening.shape == (2, 3) and np.isfinite(hardening).all()
                and np.array_equal(hardening[:, 1:], [[0., 0.], [0., 1.]]),
                "expected perfect plasticity at each temperature")
        density_rows = rows["*DENSITY"]
        require(len(density_rows) == len(density_rows[0]) == 1, "expected constant density")
        phi, cohesion, density = mc[1, 0], hardening[1, 0], float(density_rows[0][0])
        require(np.isfinite([phi, cohesion, density]).all() and 0. < phi < 90.
                and cohesion > 0. and density >= 0., "invalid material parameters")
        properties[name] = phi, cohesion, density
    assignments = {}; thicknesses = set()
    for options, thickness in sections:
        name, elset = options["MATERIAL"], options["ELSET"]
        require(name in properties and elset in element_sets, "unknown section material or set")
        for e in element_sets[elset]:
            require(e not in assignments, "overlapping material assignments")
            assignments[e] = name
        thicknesses.add(thickness)
    require(assignments.keys() == elements.keys() and len(thicknesses) == 1
            and len({v[2] for v in properties.values()}) == 1,
            "expected complete assignments with common density and thickness")
    if connector is None:
        require(len(properties) == 1, "connector required for multiple materials")
        name = next(iter(properties))
    else:
        require(connector in assignments, "unknown connector")
        name = assignments[connector]
    phi, cohesion, density = properties[name]
    thickness = next(iter(thicknesses))
    require(np.isfinite([thickness, density, phi, cohesion]).all()
            and thickness > 0. and density >= 0. and 0. < phi < 90. and cohesion > 0.,
            "invalid material parameters")
    # No nonlinear geometry, unsupported procedures or extra load blocks.
    for s in (1, 2):
        options, _ = one("*STEP", s)
        require(set(options) <= {"INC"}, "expected small-strain steps")
        options, rows = one("*STATIC", s)
        require(not options and len(rows) == 1 and float(rows[0][1]) == 1.,
                "expected unit-duration ordinary static steps")
        one("*END STEP", s)
    require(all(s == 0 for s, k, _, _ in blocks if k in {
        "*NODE", "*ELEMENT", "*NSET", "*ELSET", "*MATERIAL", "*ELASTIC", "*MOHR COULOMB",
        "*MOHR COULOMB HARDENING", "*DENSITY", "*SOLID SECTION", "*AMPLITUDE",
        "*BOUNDARY", "*INITIAL CONDITIONS"}), "changing model data unsupported")
    amplitudes = {}
    for _, key, options, rows in blocks:
        if key == "*AMPLITUDE":
            require(set(options) == {"NAME"} and options["NAME"] not in amplitudes,
                    "unsupported amplitude")
            amplitudes[options["NAME"]] = list(map(float, sum(rows, [])))
    def amplitude(options, expected):
        require(set(options) == {"AMPLITUDE"}
                and amplitudes.get(options["AMPLITUDE"]) == expected,
                "unsupported load or temperature amplitude")
    options, rows = one("*TEMPERATURE", 2)
    amplitude(options, [0., 1., 1., 1.])
    require(len(rows) == 1 and sets.get(rows[0][0].upper()) == set(nodes)
            and float(rows[0][1]) == 1., "expected uniform final temperature 1")
    options, rows = one("*DLOAD", 2)
    amplitude(options, [0., 0., 1., 1.])
    require(len(rows) == 1 and len(rows[0]) == 6 and rows[0][0].upper() == element_options["ELSET"]
            and rows[0][1].upper() == "GRAV", "expected one uniform gravity load")
    magnitude, gx, gy, gz = map(float, rows[0][2:])
    require(np.isfinite([magnitude, gx, gy, gz]).all() and magnitude >= 0.
            and gz == 0. and abs(gx*gx+gy*gy-1.) < 1.e-12, "invalid plane gravity")
    gravity = magnitude*np.array([gx, gy])
    require(sum(k == "*DLOAD" for _, k, _, _ in blocks) == 1,
            "extra distributed loads unsupported")
    forces = {}
    options, rows = one("*CLOAD", 2)
    amplitude(options, [0., 1., 1., 0.])
    for node, direction, value in rows:
        n, d, f = int(node), int(direction)-1, float(value)
        require(n in nodes and d in (0, 1) and np.isfinite(f) and (n, d) not in forces,
                "invalid or duplicate release force")
        forces[n, d] = f
    require(sum(k == "*CLOAD" for _, k, _, _ in blocks) == 2,
            "extra concentrated loads unsupported")
    return dict(nodes=nodes, elements=elements, fixed=fixed, density=density,
                thickness=thickness, phi=phi, cohesion=cohesion, gravity=gravity, forces=forces)


def support(trace, radius, phi, cohesion, ratio):
    """Support of all six M-C and three Rankine principal-stress planes.

    Put sigma_i=T-p_i, p_i>=0, m=min(p). The M-C planes imply
    max(p)-m <= A+(k-1)*m, A=2*c*sqrt(k)-(k-1)*T. Maximizing
    sigma:epsilon gives T*trace+A*h + m*((k-1)*h-trace), where
    h=sum negative strain eigenvalue magnitudes. In plane strain
    h=max(0,(radius-trace)/2). Finiteness requires trace>=sin(phi)*radius.
    T is reduced to the M-C apex if the specified Rankine cap is higher.
    """
    sine = np.sin(np.deg2rad(phi)); k = (1+sine)/(1-sine)
    cap = min(cohesion*ratio, 2*cohesion*np.sqrt(k)/(k-1))
    coefficient = max(0., 2*cohesion*np.sqrt(k)-(k-1)*cap)
    return cap*trace+coefficient*np.maximum(0., .5*(radius-trace))


def audit(path, witness):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(witness["original_sha256"] == digest, "changed original input")
    model = read_deck(path, witness["connector"])
    nodes, elements = model["nodes"], model["elements"]
    connector, fragment_list = witness["connector"], witness["fragment"]
    require(type(connector) is int and all(type(e) is int for e in fragment_list),
            "expected integer cell labels")
    fragment = set(fragment_list)
    require(fragment and len(fragment) == len(fragment_list) and connector not in fragment
            and fragment | {connector} <= elements.keys(), "invalid fragment cells")
    fragment_nodes = {n for e in fragment for n in elements[e]}
    main_nodes = {n for e, ns in elements.items() if e not in fragment | {connector} for n in ns}
    require(fragment_nodes.isdisjoint(main_nodes), "fragment touches stationary mesh")
    exclusive = sorted(set(elements[connector])-fragment_nodes-main_nodes)
    center = np.asarray(witness["center"], dtype=float)
    length = float(witness["rotation_scale"])
    q = np.asarray(witness["velocity_parameters"], dtype=float)
    ratio = float(witness["cutoff_ratio"])
    require(center.shape == (2,) and q.shape == (3+2*len(exclusive),)
            and np.isfinite(center).all() and np.isfinite(q).all()
            and np.isfinite([length, ratio]).all() and length > 0. and ratio >= 0.,
            "invalid velocity witness or cutoff ratio")
    velocity = {}
    for n in fragment_nodes | set(exclusive):
        if n in fragment_nodes:
            x, y = nodes[n]-center
            velocity[n] = q[:2]+q[2]*np.array([-y, x])/length
        else:
            j = exclusive.index(n)
            velocity[n] = q[3+2*j:5+2*j]
    require(all(velocity.get(n, np.zeros(2))[d] == 0. for n, d in model["fixed"]),
            "moving prescribed support")
    # A node belongs to exactly one velocity expression. Q8 reproduces affine
    # rigid motion exactly, so only the connector contributes strain power.
    wb = sum(f*velocity.get(n, np.zeros(2))[d] for (n, d), f in model["forces"].items())
    wg = dissipation = 0.
    margins = []
    points = (-np.sqrt(3/5), 0., np.sqrt(3/5)); weights = (5/9, 8/9, 5/9)
    strain_scale = 1.
    for e in sorted(fragment | {connector}):
        ns = elements[e]; xy = np.array([nodes[n] for n in ns])
        v = np.array([velocity.get(n, np.zeros(2)) for n in ns])
        for iy, eta in enumerate(points):
            for ix, xi in enumerate(points):
                N, derivative = shape(xi, eta)
                jacobian = derivative@xy; determinant = np.linalg.det(jacobian)
                require(np.isfinite(determinant) and determinant > 0., "nonpositive Q8 Jacobian")
                w = weights[ix]*weights[iy]*determinant*model["thickness"]
                wg += w*model["density"]*np.dot(N@v, model["gravity"])
                if e != connector:
                    continue  # analytically rigid, zero strain
                gradient = np.linalg.solve(jacobian, derivative)
                ex, ey = gradient[0]@v[:, 0], gradient[1]@v[:, 1]
                shear = gradient[1]@v[:, 0]+gradient[0]@v[:, 1]
                trace, radius = ex+ey, np.hypot(ex-ey, shear)
                margins.append(trace-np.sin(np.deg2rad(model["phi"]))*radius)
                strain_scale = max(strain_scale, abs(trace), radius)
                dissipation += w*support(trace, radius, model["phi"], model["cohesion"], ratio)
    # Deliberately require a positive margin; this rejects boundary witnesses
    # whose floating-point errors could turn an unbounded support into a bound.
    require(min(margins) > 1.e-10*strain_scale, "velocity outside strict finite-support cone")
    reference = wg-wb
    require(np.isfinite([wg, wb, dissipation]).all() and reference > 0.,
            "nonpositive or nonfinite reference work")
    bound = (dissipation-wb)/reference
    return dict(passed=True, original_sha256=digest, original_nodes=len(nodes),
                original_elements=len(elements), connector=connector, fragment=sorted(fragment),
                exclusive_nodes=exclusive, cutoff_ratio=ratio, friction=model["phi"],
                cohesion=model["cohesion"], minimum_dual_cone_margin=min(margins),
                required_margin=1.e-10*strain_scale, balancing_work=wb, gravity_work=wg,
                dissipation=dissipation, reference_work=reference, numerical_upper_bound=bound,
                # A rounded-up reporting value, not an interval-arithmetic proof.
                reported_upper_bound=float(np.ceil((bound+1.e-6)*1.e6)/1.e6),
                scope="Necessary static yield/equilibrium bound for the supported discrete "
                "small-strain CPE8 model at final temperature; numerical, not interval certified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("witness", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.original, json.loads(args.witness.read_text()))
    result["witness_sha256"] = hashlib.sha256(args.witness.read_bytes()).hexdigest()
    text = json.dumps(result, indent=2)+"\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
