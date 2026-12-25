"""Audit complete two-step CPE8 excavation outputs, including every printed point.

Requires PEEQ at all 27 expanded integration points for every accepted state,
and U at every original node for every accepted release state. A successful
process, exact terminal time and complete finite fields are separate checks.
python3 verify/excavation_fields.py RUN_DIRECTORY
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from newton_history import numeric_rows


def mesh_labels(path):
    nodes, elements = set(), set()
    mode = None
    with path.open() as source:
        for line in source:
            text = line.strip().upper()
            if text.startswith("**") or not text:
                continue
            if text.startswith("*"):
                keyword = text.split(",")[0]
                mode = nodes if keyword == "*NODE" else elements if keyword == "*ELEMENT" else None
                if mode is elements and "TYPE=CPE8" not in text.replace(" ", "").split(","):
                    raise ValueError("field audit requires full-integration CPE8 elements")
            elif mode is not None:
                label = int(text.split(",")[0])
                if label in mode:
                    raise ValueError("duplicate input node or element label")
                mode.add(label)
    if not nodes or not elements:
        raise ValueError("missing input nodes or elements")
    return sorted(nodes), sorted(elements)


def audit(directory):
    directory = Path(directory)
    status = json.loads((directory/"status.json").read_text())
    if (type(status.get("exit")) is not int or status["exit"] != 0 or status.get("timeout") is not False
            or status.get("interrupted", False)):
        raise ValueError("process did not complete successfully")
    manifest = json.loads((directory/"manifest.json").read_text())
    digest = hashlib.sha256((directory/"job.inp").read_bytes()).hexdigest()
    if manifest["input_sha256"] != digest:
        raise ValueError("input differs from run manifest")
    rows = numeric_rows(directory/"job.sta", 7)
    if (not rows or rows[-1][0] != 2 or abs(rows[-1][4]-2.) > 1e-9
            or abs(rows[-1][5]-1.) > 1e-9
            or any(row[0] not in (1, 2) for row in rows)):
        raise ValueError("original two-step run did not reach exact full release")
    keys = [(int(row[0]), int(row[1])) for row in rows]
    if (keys != [(1, 1)]+[(2, i) for i in range(1, len(rows))]
            or abs(rows[0][4]-1.) > 1e-9
            or any(b[4] <= a[4] or b[6] <= 0. for a, b in zip(rows, rows[1:]))):
        raise ValueError("missing, repeated or unordered accepted states")
    nodes, elements = mesh_labels(directory/"job.inp")
    node_index = {label: i for i, label in enumerate(nodes)}
    element_index = {label: i for i, label in enumerate(elements)}
    expected_times = {"P": [row[4] for row in rows],
                      "U": [row[4] for row in rows if row[0] == 2]}
    counts = {"P": 0, "U": 0}
    last_time = {}
    maxima = {"P": 0., "U": 0.}
    previous = None
    minimum_increment = 0.
    kind, time, values, seen = None, None, None, None

    def finish():
        nonlocal previous, minimum_increment
        if kind is None:
            return
        frame = counts[kind]
        if frame >= len(expected_times[kind]) or not np.isfinite(time):
            raise ValueError("extra or nonfinite field frame")
        # STA prints fewer digits than DAT: compare within its rounding error.
        if abs(time-expected_times[kind][frame]) > 5.1e-6:
            raise ValueError("field frame does not match accepted STA state")
        if not seen.all() or not np.isfinite(values).all():
            raise ValueError("incomplete or nonfinite field")
        maxima[kind] = max(maxima[kind], float(np.max(abs(values))))
        if kind == "P":
            if np.min(values) < 0.:
                raise ValueError("negative PEEQ")
            if previous is not None:
                minimum_increment = min(minimum_increment, float(np.min(values-previous)))
                if minimum_increment < -1e-10:
                    raise ValueError("PEEQ decreases between accepted states")
            previous = values
        counts[kind] += 1
        last_time[kind] = time

    with (directory/"job.dat").open() as source:
        for line in source:
            new = ("P" if "equivalent plastic strain" in line else
                   "U" if "displacements (" in line else None)
            if new:
                finish()
                kind, time = new, float(line.split()[-1])
                size = len(elements)*27 if kind == "P" else len(nodes)
                values = np.empty(size if kind == "P" else (size, 3))
                seen = np.zeros(size, dtype=bool)
                continue
            row = line.split()
            if not row or not row[0].isdigit() or kind is None:
                continue
            if len(row) != (3 if kind == "P" else 4):
                raise ValueError("malformed numeric field record")
            label = int(row[0])
            if kind == "P":
                point = int(row[1])
                if label not in element_index or not 1 <= point <= 27:
                    raise ValueError("unexpected integration point")
                index = element_index[label]*27+point-1
                value = float(row[2])
            else:
                if label not in node_index:
                    raise ValueError("unexpected displacement node")
                index, value = node_index[label], [float(x) for x in row[1:]]
            if seen[index]:
                raise ValueError("duplicate field record")
            values[index], seen[index] = value, True
    finish()
    if counts != {key: len(value) for key, value in expected_times.items()}:
        raise ValueError("missing accepted field frames")
    if any(abs(last_time[key]-2.) > 1e-9 for key in ("P", "U")):
        raise ValueError("final fields do not reach exact full release")
    return dict(last_time=last_time, passed=True, input_sha256=digest, binary_sha256=manifest["binary_sha256"],
                active_elements=len(elements), integration_points=len(elements)*27,
                original_nodes=len(nodes), frames=counts, all_fields_finite=True,
                maximum_printed_peeq=maxima["P"], minimum_printed_peeq_increment=minimum_increment,
                maximum_absolute_printed_displacement=maxima["U"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), indent=2, allow_nan=False))
