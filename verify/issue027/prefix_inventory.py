"""Inventory retained DAT fields and equilibrium summaries of ended A/015 runs.

This reads outputs only. Missing accepted-state fields remain explicit; neither
a complete inventory nor a native equilibrium summary establishes physical
acceptance, stability or full release. No jobs are resumed or modified.
"""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

VERIFY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VERIFY))
from excavation_fields import mesh_labels
sys.path.insert(0, str(VERIFY/'issue020'))
from run_small import accepted_rows, relaxation_history
sys.path.insert(0, str(VERIFY/'issue029'))
from compare_frd import read_frd

HEADER = re.compile(r'(equivalent plastic strain|stresses|displacements) \(.*?for set (\S+) and time\s+(\S+)')
KINDS = {'equivalent plastic strain': 'PEEQ', 'stresses': 'S', 'displacements': 'U'}


def field_inventory(lines, accepted, nodes, elements, nip=27):
    """Stream complete finite fields; retain every missing accepted-state key."""
    keys = [tuple(map(int, r[:3])) for r in accepted]
    times = [Decimal(r[4]) for r in accepted]
    if not keys or len(set(keys)) != len(keys) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('accepted history is empty, repeated or unordered')
    indices = {'U': {n: i for i, n in enumerate(nodes)},
               'S': {e: i for i, e in enumerate(elements)},
               'PEEQ': {e: i for i, e in enumerate(elements)}}
    frames, present, previous = [], set(), None
    kind, values, seen, matched = None, None, None, None

    def finish():
        nonlocal previous
        if kind is None:
            return
        if not seen.all() or not np.isfinite(values).all():
            raise ValueError('incomplete or nonfinite printed field')
        frame = dict(kind=kind, accepted_key=keys[matched], records=int(len(values)),
                     maximum_absolute_value=float(np.max(abs(values))))
        if kind == 'PEEQ':
            change = 0. if previous is None else float(np.min(values-previous))
            if np.min(values) < 0 or change < -1e-10:
                raise ValueError('negative or decreasing retained PEEQ')
            frame['minimum_increment_from_previous_retained_frame'] = change
            previous = values
        frames.append(frame)

    for line in lines:
        match = HEADER.search(line)
        if match:
            finish()
            name, label, text_time = match.groups(); kind = KINDS[name]
            if label != ('NALL' if kind == 'U' else 'EALL'):
                raise ValueError('only complete NALL/EALL fields are supported')
            time = Decimal(text_time.replace('D', 'E'))
            if not time.is_finite():
                raise ValueError('nonfinite field time')
            matches = [i for i, t in enumerate(times) if abs(t-time) <= Decimal('0.0000051')]
            if len(matches) != 1:
                raise ValueError('field time has no unique accepted state')
            matched = matches[0]; key = kind, keys[matched]
            if key in present or any(f['kind'] == kind and tuple(f['accepted_key']) > keys[matched] for f in frames):
                raise ValueError('repeated or unordered field frame')
            present.add(key)
            size = len(nodes) if kind == 'U' else len(elements)*nip
            values = np.empty((size, {'U': 3, 'S': 6, 'PEEQ': 1}[kind]))
            seen = np.zeros(size, dtype=bool)
            continue
        row = line.split()
        if kind is None or not row or not row[0].isdigit():
            continue
        width = {'U': 4, 'S': 8, 'PEEQ': 3}[kind]
        if len(row) != width or int(row[0]) not in indices[kind]:
            raise ValueError('malformed or unknown printed field identity')
        index = indices[kind][int(row[0])]
        if kind != 'U':
            point = int(row[1])
            if not 1 <= point <= nip:
                raise ValueError('unexpected integration point')
            index = index*nip+point-1
        if seen[index]:
            raise ValueError('repeated printed field identity')
        values[index] = [float(s.replace('D', 'E')) for s in row[1 if kind == 'U' else 2:]]
        seen[index] = True
    finish()
    # Qualification needs PEEQ for preload and S/U/PEEQ for each release state,
    # even when the historical input requested less frequent output.
    missing = {k: [key for key in keys if (k == 'PEEQ' or key[0] > 1)
                    and (k, key) not in present] for k in ('S', 'U', 'PEEQ')}
    return dict(frames=frames, missing_accepted_keys=missing,
                field_scope='DAT only; FRD and restart checkpoints are not assessed here.',
                complete_required_prefix_fields=not any(missing.values()),
                all_retained_frames_complete_and_finite=True,
                peeq_nondecreasing_between_retained_frames=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def frd_frames_inventory(frames, accepted, nodes):
    """Assess retained nodal fields separately from integration-point DAT."""
    keys = [tuple(map(int, r[:3])) for r in accepted]
    times = [Decimal(r[4]) for r in accepted]
    present, records, last = set(), [], {}
    for frame in frames:
        if frame.modal or frame.quantity not in ('DISP', 'PE', 'STRESS'):
            raise ValueError('unsupported prefix FRD field')
        header = next((s for s in frame.header if s.startswith('  100C')), None)
        if header is None:
            raise ValueError('missing FRD time')
        time = Decimal(header[12:24].replace('D', 'E').strip())
        if not time.is_finite():
            raise ValueError('nonfinite FRD time')
        matches = [i for i, t in enumerate(times) if abs(t-time) <= Decimal('0.0000051')]
        if len(matches) != 1:
            raise ValueError('FRD frame has no unique accepted state')
        key = frame.quantity, keys[matches[0]]
        width = {'DISP': 3, 'PE': 1, 'STRESS': 6}[frame.quantity]
        if (key in present or last.get(key[0], (-1,)) >= key[1]
                or len(frame.ids) != len(nodes) or set(frame.ids) != set(nodes)
                or frame.values.shape != (len(nodes), width) or not np.isfinite(frame.values).all()):
            raise ValueError('repeated, incomplete or nonfinite FRD frame')
        present.add(key)
        last[key[0]] = key[1]
        records.append(dict(quantity=frame.quantity, accepted_key=key[1], nodes=len(nodes),
                            minimum_value=float(frame.values.min()),
                            maximum_absolute_value=float(np.max(abs(frame.values)))))
    missing = {q: [k for k in keys if k[0] > 1 and (q, k) not in present]
               for q in ('DISP', 'PE', 'STRESS')}
    return dict(frames=records, missing_accepted_release_keys=missing,
                complete_release_displacements=not missing['DISP'],
                field_scope='Nodal FRD only. PE is recovered nodal PEEQ and cannot replace integration-point history.',
                complete_prefix_qualification=False)


def inventory_frd(root):
    receipt = json.loads((root/'acceptance.json').read_text())
    if receipt['state'] != 'runs_finished_acceptance_review_required':
        raise ValueError('FRD inventory requires the ended-run collection')
    result = dict(scope='Nodal FRD coverage of ended A/015 runs; no physical acceptance.',
                  full_original_model_accepted=False, cases={})
    for name, status in receipt['cases'].items():
        d = root/name
        if sha(d/'lc.inp') != status['input_sha256'] or sha(d/'lc.log') != status['log_sha256']:
            raise ValueError('input/log differs from ended-run receipt')
        accepted = accepted_rows((d/'lc.sta').read_text())
        if len(accepted) != status['accepted_increments']:
            raise ValueError('accepted-state count differs from ended-run receipt')
        nodes, _ = mesh_labels(d/'lc.inp'); _, frames = read_frd(d/'lc.frd')
        result['cases'][name] = dict(fields=frd_frames_inventory(frames, accepted, nodes),
            artifacts_sha256={f: sha(d/f) for f in ('lc.inp', 'lc.log', 'lc.sta', 'lc.frd')})
    return result


def inventory(root):
    receipt = json.loads((root/'acceptance.json').read_text())
    if receipt['state'] != 'runs_finished_acceptance_review_required':
        raise ValueError('only the retained ended-run collection is supported')
    result = dict(scope=__doc__, full_original_model_accepted=False, cases={})
    for name, status in receipt['cases'].items():
        if not status['timeout'] or status['solver_exit'] != -15:
            raise ValueError('unexpected ended-run process status')
        d = root/name
        if sha(d/'lc.inp') != status['input_sha256'] or sha(d/'lc.log') != status['log_sha256']:
            raise ValueError('retained input/log differs from ended-run receipt')
        accepted = accepted_rows((d/'lc.sta').read_text())
        if len(accepted) != status['accepted_increments']:
            raise ValueError('accepted-state count differs from ended-run receipt')
        nodes, elements = mesh_labels(d/'lc.inp')
        with (d/'lc.dat').open() as source:
            fields = field_inventory(source, accepted, nodes, elements)
        attempts = relaxation_history((d/'lc.log').read_text(),
                                      [r for r in accepted if int(r[0]) > 1], 1e-5, 200000)
        result['cases'][name] = dict(accepted_states=len(accepted),
            last_accepted_release=status['last_accepted_release'], fields=fields,
            native_relaxation_attempts=attempts,
            all_accepted_release_states_have_native_equilibrium_summary=True,
            artifacts_sha256={f: sha(d/f) for f in ('lc.inp', 'lc.log', 'lc.dat', 'lc.sta', 'lc.cvg')},
            complete_prefix_qualification=False)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--frd-only', action='store_true', help='inventory nodal FRD without repeating the DAT audit')
    args = p.parse_args(); report = inventory_frd(args.root) if args.frd_only else inventory(args.root)
    with args.output.open('x') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
