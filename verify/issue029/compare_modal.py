#!/usr/bin/env python3
"""Compare modal output using coupled-sign and direct-field certificates.

An eigenvector of a simple eigenvalue is unique up to one real factor. With the
mass normalization checked (1PGM), that factor is a single sign shared by every
field linear in the mode. The sign certificate applies only to:

* frames with 1PHID -1 (no cyclic symmetry);
* modes whose frames are only DISP/STRESS (odd in the mode) and ERROR
  (invariant under the sign), with at least one odd field;
* finite positive generalized mass and frequency consistent with the
  eigenvalue (invalid metadata fails, it is never skipped);
* positive eigenvalues not below 1e-6 of the step's largest computed
  eigenvalue (rigid-body/near-zero modes are excluded);
* modes with relative eigenvalue gap >= 1e-3 to every other computed mode of
  the same step in both outputs, excluding the lowest and highest computed
  mode, whose uncomputed neighbor may be arbitrarily close.

One sign is chosen per mode from all its odd fields together and applied to
all of them; any field disagreeing with it fails. Eigenvalue, frequency and
generalized mass are compared at 1e-6 relative for every non-cyclic mode with a
positive non-negligible eigenvalue, including repeated ones. Fields use the
fixed compare_frd.py tolerance (1e-12 absolute + 1e-6 per reference component).
Without a field certificate, output stays explicitly unassessed. A pass is
narrower than MT qualification.

Complete, directly matching reported fields can also be certified without a
uniqueness/sign assumption: this covers endpoint/repeated modes and paired
complex or zero-frequency responses. No phase or basis fitting is used for
these certificates. A changed basis still needs a separate assessment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_frd import UnsupportedFRD, read_frd  # noqa: E402

ODD = ('DISP', 'STRESS')
EVEN = ('ERROR',)
GAP = 1e-3
NONRIGID = 1e-6
RELATIVE = 1e-6
CONSISTENT = 1e-5  # printed 1PGK has 7 significant digits


def metadata(frame):
    """Return identity, numeric values and a numeric-free header."""
    values, generic = {}, []
    for line in frame.header:
        key = line.split()[0]
        name = 'frequency' if key == '100CL' else key
        if name in values:
            raise ValueError(f'duplicate {key} modal header')
        if key in ('1PGK', '1PGM'):
            values[key] = float(line[10:].split()[0])
            generic.append(key)
        elif key == '100CL':
            values['frequency'] = float(line[12:24])
            generic.append(line[:12]+' '*12+line[24:])
        else:
            generic.append(line)
            if key in ('1PSTEP', '1PMODE', '1PHID'):
                values[key] = line[10:].split()
    if 'frequency' not in values or not {'1PSTEP', '1PMODE'} <= values.keys():
        raise ValueError('modal frame lacks step, mode or 100CL header')
    if len(values['1PSTEP']) < 3 or not values['1PMODE']:
        raise ValueError('malformed 1PSTEP or 1PMODE header')
    step = int(values['1PSTEP'][2])
    hid = int(values['1PHID'][0]) if '1PHID' in values else None
    return (step, int(values['1PMODE'][0])), hid, values, tuple(generic)


def close(a, b):
    return bool(np.isfinite([a, b]).all() and abs(a-b) <= RELATIVE*abs(b))


def valid(values):
    """Simple real mode: finite positive eigenvalue, mass and frequency, and a
    frequency consistent with sqrt(eigenvalue)/(2 pi) at header precision."""
    try:
        gk, gm, f = values['1PGK'], values['1PGM'], values['frequency']
    except KeyError:
        return False
    return bool(np.isfinite([gk, gm, f]).all() and min(gk, gm, f) > 0
                and abs(f-np.sqrt(gk)/(2*np.pi)) <= CONSISTENT*f)


def direct_metadata(values):
    """The native writer also labels forced/zero-frequency responses MODAL."""
    try:
        gk, gm, f = values['1PGK'], values['1PGM'], values['frequency']
    except KeyError:
        return False
    return bool(np.isfinite([gk, gm, f]).all() and gm > 0 and min(gk, f) >= 0
                and ((gk == 0 and f == 0) or
                     (gk > 0 and f > 0 and abs(f-np.sqrt(gk)/(2*np.pi)) <= CONSISTENT*f)))


def direct_family(group):
    """Recognize complete field families; unknown/missing pairs cannot pass."""
    names = {' '.join(x.quantity.split()): x for _, x, _ in group['frames']}
    if len(names) != len(group['frames']) or group['hid'] is None:
        return False
    if group['hid'] == -1 and set(names) <= set(ODD+EVEN) and set(names) & set(ODD):
        return True
    pairs = {'DISP': 'DISPI', 'STRESS': 'STRESSI', 'EMFE': 'EMFEI', 'EMFB': 'EMFBI'}
    pairs.update({f'DOR1 R{axis}': f'DOR1 R{axis}I' for axis in 'xyz'})
    if not names or not set(names) <= set(pairs) | set(pairs.values()):
        return False
    for real, imaginary in pairs.items():
        if real in names or imaginary in names:
            if real not in names or imaginary not in names:
                return False
            a, b = names[real], names[imaginary]
            if a.ids != b.ids or a.components != b.components or a.values.shape != b.values.shape:
                return False
    return True


def direct_fields(label, group):
    checks = []
    for index, x, y in group['frames']:
        for column, component in enumerate(x.components):
            error = float(np.max(abs(x.values[:, column]-y.values[:, column])))
            scale = float(np.max(abs(y.values[:, column])))
            checks.append(dict(label, kind='field', frame=index, quantity=x.quantity,
                component=component, rows=len(x.ids), sign=1., sign_consistent=True,
                mac=None, strategy='direct reported fields', maximum_absolute_error=error,
                reference_scale=scale, passed=error <= 1e-12+RELATIVE*scale))
    return checks


def classify(groups):
    """Decide per (step, mode) whether eigenvalue/eigenvector checks apply."""
    status = {}
    steps = {}
    for key, g in groups.items():
        steps.setdefault(key[0], []).append(key)
    for step, keys in steps.items():
        lam = {k: (groups[k]['ref'].get('1PGK'), groups[k]['act'].get('1PGK')) for k in keys}
        known = [k for k in keys if None not in lam[k] and groups[k]['hid'] == -1]
        top = max((max(lam[k]) for k in known), default=0.)
        order = sorted(known, key=lambda k: lam[k][0])
        for k in keys:
            g = groups[k]
            reason = None
            if g['hid'] != -1:
                reason = 'cyclic-symmetry or unlabelled mode; needs phase/MAXS assessment'
            elif None in lam[k]:
                reason = 'no eigenvalue header'
            elif not (np.isfinite(lam[k]).all() and min(lam[k]) > 0 and top > 0
                      and min(lam[k]) >= NONRIGID*top):
                reason = 'zero, negative or near-rigid eigenvalue'
            eigen = reason is None
            if reason is None and not (valid(g['ref']) and valid(g['act'])):
                reason = 'invalid generalized mass or frequency; metadata check failed'
            elif reason is None and not set(g['quantities']) <= set(ODD+EVEN):
                reason = 'quantity without a defined real-sign convention'
            elif reason is None and not set(g['quantities']) & set(ODD):
                reason = 'no sign-carrying field'
            elif reason is None and k in (order[0], order[-1]):
                reason = 'lowest/highest computed mode; uncomputed neighbour gap unknown'
            elif reason is None:
                for side in (0, 1):
                    gap = min(abs(lam[k][side]-lam[j][side]) for j in known if j != k)
                    if gap < GAP*lam[k][side]:
                        reason = 'repeated or near-repeated eigenvalue; eigenspace basis not unique'
            status[k] = (eigen, reason)
    return status


def compare(actual, reference):
    mesh, a = read_frd(actual)
    refmesh, b = read_frd(reference)
    if mesh != refmesh:
        raise ValueError('FRD mesh differs; geometry/connectivity require assessment')
    if len(a) != len(b):
        raise ValueError('FRD frame count differs')
    groups = {}
    for index, (x, y) in enumerate(zip(a, b), 1):
        if (x.quantity != y.quantity or x.descriptors != y.descriptors
                or x.ids != y.ids or x.values.shape != y.values.shape
                or x.modal != y.modal):
            raise ValueError(f'FRD frame {index} quantity, descriptors or node IDs differ')
        if not x.modal:
            continue
        key, hid, act, generic = metadata(x)
        refkey, refhid, ref, refgeneric = metadata(y)
        if (key, hid, generic) != (refkey, refhid, refgeneric):
            raise ValueError(f'FRD frame {index} modal identity or metadata differ')
        g = groups.setdefault(key, dict(hid=hid, act=act, ref=ref, frames=[], quantities=[]))
        if any(new.get(k) != old.get(k) for new, old in ((act, g['act']), (ref, g['ref']))
               for k in ('1PGK', '1PGM', 'frequency')):
            raise ValueError(f'FRD frame {index} disagrees with its mode header')
        g['frames'].append((index, x, y))
        g['quantities'].append(x.quantity)
    assessed, unassessed = [], []
    for key, (eigen, reason) in classify(groups).items():
        g = groups[key]
        label = dict(step=key[0], mode=key[1])
        if eigen:
            for name in ('1PGK', '1PGM', 'frequency'):
                if name not in g['ref'] or name not in g['act']:
                    raise ValueError(f'mode {key} lacks {name}')
                assessed.append(dict(label, kind='eigenvalue', quantity=name,
                                     actual=g['act'][name], reference=g['ref'][name],
                                     passed=close(g['act'][name], g['ref'][name])
                                     and valid(g['act']) and valid(g['ref'])))
        if reason:
            # Direct equality is sufficient even when the eigenbasis is not
            # unique. Require the entire coupled group and valid normalization;
            # do not align forced phases or accept incomplete complex pairs.
            if (direct_family(g) and direct_metadata(g['act']) and direct_metadata(g['ref'])
                    and all(close(g['act'][name], g['ref'][name])
                            for name in ('1PGK', '1PGM', 'frequency'))):
                direct = direct_fields(label, g)
                if direct and all(check['passed'] for check in direct):
                    if not eigen:
                        for name in ('1PGK', '1PGM', 'frequency'):
                            assessed.append(dict(label, kind='metadata', quantity=name,
                                actual=g['act'][name], reference=g['ref'][name], passed=True))
                    assessed.extend(direct)
                    continue
            unassessed.append(dict(label, quantities=g['quantities'], reason=reason))
            continue
        # One sign for the whole mode: sum of per-field cosines on raw values.
        # Per-component scaling would let round-off-level components (e.g.
        # in-plane noise of an out-of-plane mode) outvote the actual shape.
        dots = {}
        for index, x, y in g['frames']:
            if x.quantity in ODD:
                u, v = x.values.ravel(), y.values.ravel()
                norm = float(np.linalg.norm(u))*float(np.linalg.norm(v))
                dots[index] = float(u @ v)/norm if norm else 0.
        total = sum(dots.values())
        sign = 1. if total > 0 else -1. if total < 0 else 0.
        consistent = sign != 0 and all(d*sign >= 0 for d in dots.values())
        for index, x, y in g['frames']:
            factor = sign if x.quantity in ODD else 1.
            mac = None
            if x.quantity == 'DISP':
                u, v = x.values.ravel(), y.values.ravel()
                denominator = float(u @ u)*float(v @ v)
                mac = float(u @ v)**2/denominator if denominator else None
            for column, component in enumerate(x.components):
                error = float(np.max(abs(factor*x.values[:, column]-y.values[:, column])))
                scale = float(np.max(abs(y.values[:, column])))
                assessed.append(dict(label, kind='field', frame=index, quantity=x.quantity,
                                     component=component, rows=len(x.ids), sign=factor,
                                     sign_consistent=consistent, mac=mac,
                                     strategy='coupled real sign',
                                     maximum_absolute_error=error, reference_scale=scale,
                                     passed=consistent and error <= 1e-12+RELATIVE*scale))
    return assessed, unassessed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actual', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = dict(scope=__doc__, gap=GAP, nonrigid=NONRIGID,
                  tolerance='eigen 1e-6 relative; fields 1e-12 absolute + 1e-6 per reference component',
                  files=[], qualification='OPEN: simple real modes and direct reported-field certificates; unresolved basis/phase cases remain unassessed.')
    for ref in sorted(args.reference.glob('*.frd')):
        actual = args.actual/ref.name
        try:
            if not any(f.modal for f in read_frd(ref)[1]):
                continue
        except UnsupportedFRD:
            continue
        except ValueError as error:
            report['files'].append(dict(file=ref.name, error=f'reference: {error}'))
            continue
        entry = dict(file=ref.name)
        report['files'].append(entry)
        if not actual.is_file():
            entry['error'] = 'missing actual output'
            continue
        entry.update(actual_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                     reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
        try:
            entry['assessed'], entry['unassessed'] = compare(actual, ref)
        except UnsupportedFRD as error:
            entry['unassessed'] = [dict(reason=str(error))]
        except (ValueError, OverflowError) as error:
            entry['error'] = str(error)
    checks = [x for f in report['files'] for x in f.get('assessed', [])]
    failed = [dict(file=f['file'], **x) for f in report['files']
              for x in f.get('assessed', []) if not x['passed']]
    errors = [f['file'] for f in report['files'] if 'error' in f]
    modes = {(f['file'], x['step'], x['mode']) for f in report['files']
             for x in f.get('assessed', []) if x['kind'] == 'field'}
    simple = {(f['file'], x['step'], x['mode']) for f in report['files']
              for x in f.get('assessed', []) if x.get('strategy') == 'coupled real sign'}
    report.update(modal_files=len(report['files']), assessed_checks=len(checks),
                  assessed_eigenvector_modes=len(simple),
                  assessed_reported_mode_groups=len(modes),
                  failed_checks=len(failed), failed=failed, file_errors=errors,
                  unassessed_modes=sum(len(f.get('unassessed', [])) for f in report['files']),
                  supported_modal_subset_matches=bool(modes) and not failed and not errors)
    report['complete_reported_modal_coverage'] = bool(modes) and not failed and not errors \
        and report['unassessed_modes'] == 0
    with args.output.open('x') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in (
        'modal_files', 'assessed_checks', 'assessed_eigenvector_modes', 'failed_checks',
        'assessed_reported_mode_groups', 'file_errors', 'unassessed_modes',
        'supported_modal_subset_matches', 'complete_reported_modal_coverage')}, indent=2))
    raise SystemExit(0 if report['supported_modal_subset_matches'] else 1)


if __name__ == '__main__':
    main()
