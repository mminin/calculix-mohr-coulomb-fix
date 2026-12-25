"""Audit accepted static displacement-correction percentages in native CVG/STA.

Joins each accepted STA state to its exact final CVG iteration. Failed attempts
are excluded explicitly. This reports printed correction bounds, not physical
equilibrium, complete fields, a native exit, or full-release acceptance.
"""
from decimal import Decimal, InvalidOperation
import math


def audit(cvg, sta, maximum_percent=1., allow_empty=False):
    if not math.isfinite(maximum_percent) or maximum_percent < 0:
        raise ValueError('invalid correction bound')
    history, last, accepted, seen = {}, {}, [], set()
    for line in cvg.splitlines():
        f = line.split()
        if not f or not f[0].lstrip('+-').isdigit(): continue
        if len(f) != 9 or not all(x.isdigit() for x in f[:5]):
            raise ValueError('malformed CVG numeric row')
        key = tuple(map(int, f[:4]))
        try: values = [Decimal(s.replace('D', 'E')) for s in f[5:]]
        except InvalidOperation: raise ValueError('invalid CVG value')
        if (any(k <= 0 for k in key) or any(not v.is_finite() or v < 0 for v in values)
                or key in history or key[3] <= last.get(key[:3], 0)):
            raise ValueError('nonfinite, negative or repeated CVG row')
        history[key] = (f[5], f[6]); last[key[:3]] = key[3]
    for line in sta.splitlines():
        f = line.split()
        if not f or not f[0].lstrip('+-').isdigit(): continue
        if len(f) != 7: raise ValueError('malformed STA numeric row')
        if f[2].endswith('U') and f[2][:-1].isdigit(): continue
        if not all(x.isdigit() for x in f[:4]): raise ValueError('malformed STA accepted state')
        key = tuple(map(int, f[:4]))
        if any(k <= 0 for k in key) or key[:3] in seen or key not in history or last[key[:3]] != key[3]:
            raise ValueError('accepted state lacks a unique matching final CVG iteration')
        seen.add(key[:3]); force, correction = history[key]
        value = Decimal(correction.replace('D', 'E'))
        half_place = Decimal(1).scaleb(value.as_tuple().exponent)/2
        loose = value > Decimal(str(maximum_percent))+half_place
        accepted.append(dict(step=key[0], increment=key[1], attempt=key[2], iteration=key[3],
                             printed_force_percent=float(force.replace('D', 'E')), printed_correction_percent=float(value),
                             exceeds_printed_bound=loose))
    if not accepted and not allow_empty: raise ValueError('no accepted native states')
    return dict(accepted_states=accepted, accepted_count=len(accepted),
                maximum_printed_correction_percent=max((s['printed_correction_percent'] for s in accepted), default=None),
                loose_count=sum(s['exceeds_printed_bound'] for s in accepted), maximum_percent=maximum_percent,
                full_release_accepted=False)
