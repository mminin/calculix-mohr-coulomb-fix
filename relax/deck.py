"""Reader for the CalculiX keyword subset used by the 2D plane-strain relaxation prototype.

Supported: *NODE, *ELEMENT (CPE8, CPE4), *NSET, *ELSET, *MATERIAL with *ELASTIC, *MOHR COULOMB
(optionally HYPERBOLIC), *MOHR COULOMB HARDENING and *DENSITY (temperature columns), *SOLID SECTION,
*BOUNDARY (constant values), *AMPLITUDE, *INITIAL CONDITIONS TYPE=TEMPERATURE/STRESS, *STEP/*STATIC,
*TEMPERATURE, *DLOAD (GRAV, P1-P4), *CLOAD, *END STEP. Output requests are ignored. Anything else that
would change the mechanics raises an error rather than being silently skipped.
"""
import numpy as np

IGNORED = {"*HEADING", "*NODEPRINT", "*ELPRINT", "*NODEFILE", "*ELFILE", "*NODEOUTPUT", "*ELEMENTOUTPUT",
           "*CONTACTPRINT", "*OUTPUT", "*RESTART"}


def _blocks(path):
    """Keyword blocks: (keyword, params, data rows). Keywords are upper-cased without spaces."""
    blocks, current = [], None
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("**"):
                continue
            if line.startswith("*"):
                parts = [p.strip() for p in line.split(",")]
                key = parts[0].upper().replace(" ", "")
                params = {}
                for p in parts[1:]:
                    if not p:
                        continue
                    k, _, v = p.partition("=")
                    params[k.strip().upper().replace(" ", "")] = v.strip()
                current = (key, params, [])
                blocks.append(current)
            elif current is not None:
                current[2].append([x.strip() for x in line.rstrip(",").split(",")])
    return blocks


def _num(x):
    return float(x.replace("d", "e").replace("D", "E")) if x else 0.0


class Deck:
    def __init__(self, path):
        self.path = path
        self.nodes = {}                 # id -> (x, y)
        self.elements = {}              # id -> (type, [node ids])
        self.nsets, self.elsets = {}, {}
        self.materials = {}             # name -> dict
        self.sections = []              # (elset, material, thickness)
        self.boundaries = []            # (node ids, first dof, last dof, value)
        self.amplitudes = {}            # name -> (times, values)
        self.temperature0 = {}          # node -> value
        self.stress0 = {}               # element -> {ip: 6 values}
        self.steps = []
        self._read()

    def nodes_of(self, name):
        if name.upper() in self.nsets:
            return self.nsets[name.upper()]
        return [int(name)]

    def elements_of(self, name):
        if name.upper() in self.elsets:
            return self.elsets[name.upper()]
        return [int(name)]

    def _read(self):
        material, step = None, None
        for key, params, rows in _blocks(self.path):
            if key == "*NODE":
                ids = []
                for r in rows:
                    self.nodes[int(r[0])] = (_num(r[1]), _num(r[2]) if len(r) > 2 else 0.0)
                    ids.append(int(r[0]))
                if "NSET" in params:
                    self.nsets.setdefault(params["NSET"].upper(), []).extend(ids)
            elif key == "*ELEMENT":
                etype = params["TYPE"].upper()
                if etype not in ("CPE8", "CPE4"):
                    raise ValueError(f"unsupported element type {etype}")
                n = 8 if etype == "CPE8" else 4
                ids, pending = [], []
                for r in rows:
                    pending += [int(x) for x in r if x]
                    while len(pending) >= n + 1:
                        self.elements[pending[0]] = (etype, pending[1:n + 1])
                        ids.append(pending[0])
                        pending = pending[n + 1:]
                if "ELSET" in params:
                    self.elsets.setdefault(params["ELSET"].upper(), []).extend(ids)
            elif key in ("*NSET", "*ELSET"):
                name = params["NSET" if key == "*NSET" else "ELSET"].upper()
                target = self.nsets if key == "*NSET" else self.elsets
                ids = []
                if "GENERATE" in params:
                    for r in rows:
                        a, b = int(r[0]), int(r[1])
                        s = int(r[2]) if len(r) > 2 and r[2] else 1
                        ids += list(range(a, b + 1, s))
                else:
                    for r in rows:
                        for x in r:
                            if not x:
                                continue
                            ids += (self.nsets if key == "*NSET" else self.elsets).get(x.upper(), None) or [int(x)]
                target.setdefault(name, []).extend(ids)
            elif key == "*MATERIAL":
                material = params["NAME"].upper()
                self.materials[material] = {"elastic": [], "mc": None, "hyperbolic": False,
                                            "hardening": [], "density": []}
            elif key == "*ELASTIC":
                if params.get("TYPE", "ISO").upper() != "ISO":
                    raise ValueError("only isotropic elasticity")
                self.materials[material]["elastic"] = [[_num(x) for x in r] for r in rows]
            elif key == "*MOHRCOULOMB":
                m = self.materials[material]
                m["mc"] = [[_num(x) for x in r] for r in rows]
                m["hyperbolic"] = "HYPERBOLIC" in params
            elif key == "*MOHRCOULOMBHARDENING":
                self.materials[material]["hardening"] = [[_num(x) for x in r] for r in rows]
            elif key == "*DENSITY":
                self.materials[material]["density"] = [[_num(x) for x in r] for r in rows]
            elif key == "*SOLIDSECTION":
                thickness = _num(rows[0][0]) if rows and rows[0][0] else 1.0
                self.sections.append((params["ELSET"].upper(), params["MATERIAL"].upper(), thickness))
            elif key == "*AMPLITUDE":
                v = [_num(x) for r in rows for x in r if x]
                self.amplitudes[params["NAME"].upper()] = (np.array(v[0::2]), np.array(v[1::2]))
            elif key == "*INITIALCONDITIONS":
                kind = params["TYPE"].upper()
                if kind == "TEMPERATURE":
                    for r in rows:
                        for n in self.nodes_of(r[0]):
                            self.temperature0[n] = _num(r[1])
                elif kind == "STRESS":
                    for r in rows:
                        self.stress0.setdefault(int(r[0]), {})[int(r[1])] = np.array([_num(x) for x in r[2:8]])
                else:
                    raise ValueError(f"unsupported initial condition {kind}")
            elif key == "*BOUNDARY":
                if step is not None:
                    raise ValueError("*BOUNDARY inside a step is not supported")
                for r in rows:
                    first = int(r[1])
                    last = int(r[2]) if len(r) > 2 and r[2] else first
                    value = _num(r[3]) if len(r) > 3 else 0.0
                    self.boundaries.append((self.nodes_of(r[0]), first, last, value))
            elif key == "*STEP":
                if "NLGEOM" in params and params["NLGEOM"].upper() not in ("NO",):
                    raise ValueError("NLGEOM is not supported")
                step = {"procedure": None, "controls": [], "temperature": [], "dload": [], "cload": [],
                        "params": params}
            elif key == "*STATIC":
                if params:
                    raise ValueError(f"*STATIC parameters {params} are not supported by the prototype")
                step["procedure"] = "STATIC"
                step["controls"] = [_num(x) for x in rows[0]] if rows else [1.0, 1.0]
            elif key == "*TEMPERATURE":
                amp = params.get("AMPLITUDE", "").upper() or None
                for r in rows:
                    step["temperature"].append((self.nodes_of(r[0]), _num(r[1]), amp))
            elif key == "*DLOAD":
                amp = params.get("AMPLITUDE", "").upper() or None
                for r in rows:
                    kind = r[1].upper()
                    if kind == "GRAV":
                        step["dload"].append(("GRAV", self.elements_of(r[0]), _num(r[2]),
                                              np.array([_num(r[3]), _num(r[4])]), amp))
                    elif kind in ("P1", "P2", "P3", "P4"):
                        step["dload"].append((kind, self.elements_of(r[0]), _num(r[2]), None, amp))
                    else:
                        raise ValueError(f"unsupported *DLOAD type {kind}")
            elif key == "*CLOAD":
                amp = params.get("AMPLITUDE", "").upper() or None
                for r in rows:
                    for n in self.nodes_of(r[0]):
                        step["cload"].append((n, int(r[1]), _num(r[2]), amp))
            elif key == "*ENDSTEP":
                self.steps.append(step)
                step = None
            elif key in IGNORED or key in ("*SECTIONPRINT",):
                continue
            else:
                raise ValueError(f"unsupported keyword {key}")

    def material_at(self, name, temperature):
        """Constants at a temperature (linear interpolation, constant extrapolation), as CalculiX does."""
        m = self.materials[name]

        def interp(rows, ncols):
            rows = [r + [0.0] * (ncols + 1 - len(r)) for r in rows]
            if len(rows) == 1:
                return np.array(rows[0][:ncols])
            t = np.array([r[ncols] for r in rows])
            vals = np.array([r[:ncols] for r in rows])
            return np.array([np.interp(temperature, t, vals[:, j]) for j in range(ncols)])

        E, nu = interp(m["elastic"], 2)
        out = {"E": float(E), "nu": float(nu), "mc": m["mc"] is not None, "hyperbolic": m["hyperbolic"],
               "density": float(interp(m["density"], 1)[0]) if m["density"] else 0.0}
        if m["mc"] is not None:
            phi, psi = interp(m["mc"], 2)
            out["phi"], out["psi"] = float(phi), float(psi)
            # hardening rows: cohesion, PEEQ, temperature; group by temperature, interpolate each PEEQ point
            rows = [r + [0.0] * (3 - len(r)) for r in m["hardening"]]
            temps = sorted({r[2] for r in rows})
            tables = {t: sorted((r[1], r[0]) for r in rows if r[2] == t) for t in temps}
            if len(temps) == 1:
                table = tables[temps[0]]
            else:
                t = min(max(temperature, temps[0]), temps[-1])
                k = max(i for i, tt in enumerate(temps) if tt <= t) if t > temps[0] else 0
                k = min(k, len(temps) - 2)
                t0, t1 = temps[k], temps[k + 1]
                w = (t - t0) / (t1 - t0)
                a, b = tables[t0], tables[t1]
                if [p for p, _ in a] != [p for p, _ in b]:
                    raise ValueError("hardening tables with different PEEQ points per temperature")
                table = [(p, (1 - w) * ca + w * cb) for (p, ca), (_, cb) in zip(a, b)]
            out["hardening"] = table
        return out
