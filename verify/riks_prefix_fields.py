"""Audit accepted Riks history and sampled fields without qualifying a full run.

Requires explicit process status and input provenance. Checks all 27 Gauss
PEEQ values per original CPE8 cell in each complete printed frame, and every
original-node displacement in each complete DISP frame. Output frequency may
be sparse. An interrupted final partial frame is recorded separately. This
tool always reports full_release_accepted=false; whole-run acceptance is a
separate check. A load reversal alone is not proof of physical capacity.

python3 verify/riks_prefix_fields.py RUN --maximum-force-ratio 1e-8 --output REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from excavation_fields import mesh_labels
from newton_history import numeric_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory, maximum_force_ratio=None):
    d = Path(directory)
    status = json.loads((d/'status.json').read_text())
    require(type(status.get('timeout')) is bool
            and type(status.get('interrupted', False)) is bool, 'explicit process status required')
    interrupted = status['timeout'] or status.get('interrupted', False)
    require(type(status.get('exit')) is int or
            ('exit' in status and status['exit'] is None and interrupted
             and status.get('native_exit_observed') is False
             and type(status.get('supervisor_exit')) is int),
            'explicit native status or observed supervisor interruption required')
    manifest = json.loads((d/'manifest.json').read_text())
    digest = hashlib.sha256((d/'job.inp').read_bytes()).hexdigest()
    require(manifest['input_sha256'] == digest, 'input differs from manifest')
    nodes, elements = mesh_labels(d/'job.inp')
    ei = {e:i for i,e in enumerate(elements)}
    H = numeric_rows(d/'job.riks', 9)
    require(bool(H) and all(len(x) == 9 and x[0].is_integer() and x[1].is_integer() for x in H)
            and len({x[0] for x in H}) == 1
            and [x[1] for x in H] == list(range(1, len(H)+1))
            and all(b[2] > a[2] for a,b in zip(H, H[1:])), 'unordered Riks history')
    accepted = {(int(x[0]), int(x[1])):x for x in numeric_rows(d/'job.sta', 7)}
    trajectory = {(int(x[0]), int(x[1])):x for x in H}
    cvg = numeric_rows(d/'job.cvg', 7)
    forces = []
    for row in H:
        require((int(row[0]), int(row[1])) in accepted, 'Riks row lacks accepted STA state')
        a = accepted[int(row[0]), int(row[1])]
        matches = [x for x in cvg if x[:4] == a[:4]]
        require(len(matches) == 1, 'accepted iteration does not match CVG')
        forces.append(matches[0][5])
    if maximum_force_ratio is not None:
        require(np.isfinite(maximum_force_ratio) and maximum_force_ratio > 0, 'invalid force ratio')
        require(max(forces) <= 100*maximum_force_ratio*1.0005, 'accepted force ratio exceeds requested bound')
    P, U, truncated, excluded = [], [], [], []
    previous = values = seen = None
    step = inc = frame_step = frame_inc = None
    def finish(final=False):
        nonlocal previous, values, seen
        if values is None:
            return
        if not seen.all() and final and interrupted:
            truncated.append(dict(kind='Gauss PEEQ', step=frame_step, increment=frame_inc,
                                  values=int(np.sum(seen)), expected=len(seen)))
            values = seen = None
            return
        require(seen.all() and np.isfinite(values).all(), 'incomplete or nonfinite PEEQ frame')
        require(np.min(values) >= 0, 'negative Gauss PEEQ')
        require((frame_step, frame_inc) in accepted, 'PEEQ frame is not accepted')
        require(not P or (frame_step, frame_inc) > (P[-1]['step'], P[-1]['increment']),
                'unordered or repeated PEEQ frame')
        delta = values-previous if previous is not None else np.zeros_like(values)
        require(np.min(delta) >= -1e-10, 'Gauss PEEQ decreases')
        row = trajectory.get((frame_step, frame_inc))
        P.append(dict(step=frame_step, increment=frame_inc, load_factor=row[3] if row else None,
                      points=len(values), maximum_peeq=float(np.max(values)),
                      minimum_change=float(np.min(delta)), maximum_change=float(np.max(delta)),
                      points_increasing=int(np.sum(delta > 1e-10))))
        previous = values; values = seen = None
    with (d/'job.dat').open() as stream:
        for line in stream:
            match = re.search(r'S T E P\s+(\d+)', line)
            if match:
                step = int(match[1])
            match = re.search(r'INCREMENT\s+(\d+)', line)
            if match:
                inc = int(match[1])
            if 'equivalent plastic strain' in line:
                finish(); frame_step, frame_inc = step, inc
                values = np.empty(len(elements)*27); seen = np.zeros(len(values), dtype=bool)
                continue
            fields = line.split()
            if values is not None and len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
                if not line.endswith('\n') and interrupted:
                    break
                e, gp = int(fields[0]), int(fields[1])
                require(e in ei and 1 <= gp <= 27, 'unexpected PEEQ label')
                index = 27*ei[e]+gp-1
                require(not seen[index], 'duplicate Gauss point')
                values[index] = float(fields[2].replace('D', 'E')); seen[index] = True
    finish(final=True)
    current = key = None
    with (d/'job.frd').open() as stream:
        for line in stream:
            if line.startswith('    1PSTEP'):
                fields = line.split(); key = (int(fields[3]), int(fields[2]))
            if line.startswith(' -4'):
                require(current is None, 'unterminated displacement frame')
                current = {} if line.split()[1] == 'DISP' else None
            if line.startswith(' -1') and current is not None:
                if not line.endswith('\n') and interrupted:
                    break
                node = int(line[3:13]); require(node not in current, 'duplicate displacement node')
                current[node] = [float(line[13+12*i:25+12*i]) for i in range(3)]
            if line.startswith(' -3') and current is not None:
                require(sorted(current) == nodes, 'incomplete original-node displacement frame')
                v = np.array([current[n] for n in nodes]); require(np.isfinite(v).all(), 'nonfinite displacement')
                if key not in trajectory:
                    require(status['exit'] != 0, 'unexpected nonaccepted displacement frame')
                    excluded.append(dict(kind='DISP', step=key[0], increment=key[1]))
                else:
                    row = trajectory[key]
                    require(not U or key > (U[-1]['step'], U[-1]['increment']),
                            'unordered or repeated displacement frame')
                    require(int(row[5]) in current, 'missing monitored node')
                    require(np.max(abs(np.array(current[int(row[5])])-row[6:9])) < 5.1e-6,
                            'FRD monitor displacement differs from accepted Riks history')
                    U.append(dict(step=key[0], increment=key[1], load_factor=row[3], nodes=len(v),
                                  maximum_component=float(np.max(abs(v))),
                                  maximum_norm=float(np.max(np.linalg.norm(v, axis=1)))))
                current = None
    if current is not None:
        require(interrupted, 'unterminated displacement frame')
        truncated.append(dict(kind='DISP', step=key[0], increment=key[1],
                              values=len(current), expected=len(nodes)))
    require(bool(P) and bool(U), 'no complete printed PEEQ or displacement frames')
    return dict(scope=__doc__.split('\n\n')[1], status=status, manifest=manifest,
                accepted_history_valid=True, accepted_Riks_states=len(H), accepted_history=H,
                maximum_accepted_force_percent=max(forces), maximum_force_ratio_checked=maximum_force_ratio,
                peak=max(H, key=lambda x:x[3]), negative_factor_states=sum(x[3] < 0 for x in H),
                peeq_frames=P, displacement_frames=U, truncated_final_frames=truncated,
                excluded_nonaccepted_frames=excluded, full_release_accepted=False,
                files_sha256={name:hashlib.sha256((d/name).read_bytes()).hexdigest() for name in
                              ('job.inp', 'job.dat', 'job.frd', 'job.riks', 'job.sta', 'job.cvg')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--maximum-force-ratio', type=float)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.directory, args.maximum_force_ratio)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('accepted_history', 'files_sha256')}, indent=2))
