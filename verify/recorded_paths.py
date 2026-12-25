"""Export complete integration-point paths for issue 007, checking .sta coverage.

Material constants are supplied explicitly; the exporter does not infer the
constitutive law or silently accept a truncated recording. The resulting JSON
can be passed to material_point.py check --recording.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import socket

import numpy as np

from mc_reference import MohrCoulomb


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(dat, sta, element, ips, material, description):
    data, order, mode, time = {}, [], None, None
    ips = tuple(ips)
    if element < 1 or not ips or min(ips) < 1 or len(set(ips)) != len(ips):
        raise ValueError("expected a positive element and distinct positive integration points")
    with open(dat) as f:
        for line in f:
            if "for set" in line:
                text = line.lstrip()
                mode = ("S" if text.startswith("stresses (") else "E" if text.startswith("strains (")
                        else "P" if text.startswith("equivalent plastic strain") else None)
                if mode:
                    match = re.search(r"\btime\s+(\S+)", line)
                    if not match:
                        raise ValueError("missing time in integration-point heading")
                    time = float(match.group(1))
                continue
            row = line.split()
            if (mode and len(row) >= 3 and row[0].isdigit() and row[1].isdigit()
                    and int(row[0]) == element and int(row[1]) in ips):
                values = [float(v) for v in row[2:]]
                if len(values) != (1 if mode == "P" else 6) or not np.isfinite(values).all():
                    raise ValueError("invalid integration-point record")
                key = mode, time, int(row[1])
                if key in data and data[key] != values:
                    raise ValueError("ambiguous duplicate printed time or integration-point record")
                data[key] = values
                if mode == "S" and time not in order:
                    order.append(time)
    converged = []
    with open(sta) as f:
        for line in f:
            row = line.split()
            if len(row) == 7 and row[0].isdigit() and row[1].isdigit() and row[2].isdigit():
                converged.append(float(row[4]))
    if (len(order) < 2 or len(order) != len(converged) or not np.isfinite(order).all()
            or not np.isfinite(converged).all() or not np.all(np.diff(order) > 0)
            or not np.allclose(order, converged, rtol=5e-6, atol=1e-12)):
        raise ValueError(f"incomplete or mismatched recording: {len(order)} printed states, {len(converged)} converged increments")
    m = material
    elastic = MohrCoulomb(m["E"], m["nu"], m["phi"], m["psi"], m["c"]).D6()
    paths = []
    for ip in ips:
        try:
            stresses = np.array([data["S", t, ip] for t in order])
            peeq = np.array([data["P", t, ip][0] for t in order])
        except KeyError as error:
            raise ValueError(f"missing stress or PEEQ for integration point {ip}") from error
        if peeq[0] != 0:
            raise ValueError("a nonzero initial plastic state cannot be reconstructed from PEEQ alone")
        strain = []
        for i, t in enumerate(order):
            if ("E", t, ip) in data:
                strain.append(data["E", t, ip])
            elif i == 0:
                strain.append([np.nan] * 6)
            else:
                raise ValueError(f"missing strain for integration point {ip} at time {t}")
        strain = np.array(strain)
        calibration = next((i for i in range(len(order)) if np.isfinite(strain[i]).all() and peeq[i] == 0), None)
        if calibration is None:
            raise ValueError("an elastic printed stress/strain pair is required for prestress calibration")
        strain += np.linalg.solve(elastic, stresses[calibration]) - strain[calibration]
        strain[0] = np.linalg.solve(elastic, stresses[0])
        paths.append({"name": f"recorded_{element}_ip{ip}", "element": element, "integration_point": ip,
                      "recorded_times": order, "strain": strain.tolist(),
                      "recorded_stress": stresses.tolist(), "recorded_peeq": peeq.tolist(),
                      "recorded_end_stress": stresses[-1].tolist(), "recorded_end_peeq": float(peeq[-1])})
    return {"schema": 1, "material": material, "source": {
        "host": socket.gethostname(), "dat": str(Path(dat).resolve()), "sta": str(Path(sta).resolve()),
        "dat_sha256": checksum(dat), "sta_sha256": checksum(sta), "recorded_law": description,
        "converged_records": len(order), "last_converged_time": order[-1],
        "initialization": "Equivalent elastic prestress; offset calibrated from the first printed elastic pair.",
    }, "paths": paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat")
    parser.add_argument("sta")
    parser.add_argument("output")
    parser.add_argument("--element", type=int, required=True)
    parser.add_argument("--ips", type=int, nargs="+", required=True)
    parser.add_argument("--material-file", required=True, help="JSON containing the material constants under 'material'")
    parser.add_argument("--description", required=True, help="actual recorded constitutive law and any replay differences")
    args = parser.parse_args()
    with open(args.material_file) as f:
        material = json.load(f)["material"]
    result = extract(args.dat, args.sta, args.element, args.ips, material, args.description)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"exported {len(result['paths'])} paths, {result['source']['converged_records']} complete states each")
