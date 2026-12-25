"""Classify one issue-015 viscous run from its audit (hold_audit.py) and run metadata; write the receipt.

(a) solver failure, fixed: exit 0, release and hold complete, final overstress < 1e-6 c, yield and tension
    excess < 1e-5 c, unbalanced force < 1e-4 of the largest applied nodal force, and the hold displacement
    rate has decayed (last/first < 1e-3).
    Also (a) when the run hit its wall limit during the hold after at least 1e3 first hold increments
    (1e4 tau) and the audited last state passes all the checks above.
(b) physical collapse: hold at constant load keeps flowing: after at least two decades of hold time
    (>= 1e3 tau; the first hold increment is 10 tau) the overstress is still > 1e-2 c and the displacement
    rate over the last decade of hold time has not decayed (rate at the end / rate at a tenth of the
    hold time > 0.9). Relaxation towards a balanced state decays exponentially; steady flow does not.
    Flow that decelerates over the last decade (ratio 0.5-0.9) is also (b) when the rate levels off at a
    nonzero value: within 5 % over the last half-decade, and changing less in that half-decade than in the
    one before, over a hold of at least 1e6 tau. Otherwise it is (c): it could still arrest after a large but finite slip.
    A near-limit state can relax far more slowly than a material point (README, c0ceaa3), so slow decay
    over a short hold is not collapse; holds are 1e5-1e6 tau.
(c) everything else (timeout, failure in release, ambiguous hold); reason recorded.
usage: classify.py RUN_DIR OUT.json   (RUN_DIR holds audit.json, meta.txt, exit.txt, time.txt, job.sta)
"""
import json
from pathlib import Path
import sys


def first_increment(r):
    hold = [d for d in r.get('displacement_tables', []) if 'hold_u_change_max_m' in d]
    return hold[0]['dt'] if hold else float('inf')


def classify(r, exit_code, period):
    s = r.get('stress_audit') or {}
    hold_done = abs(r.get('hold_time_reached', 0.)-period) < 1e-9*period
    rel = r.get('release_reached', 0.)
    ov = r.get('hold_final_overstress_over_c')
    ratio = r.get('hold_rate_last_over_first')
    settled = (rel == r['level'] and ov is not None and ov < 1e-6 and s and not s.get('incomplete_table')
               and s['shear_yield_excess_over_c'] < 1e-5 and s['tension_excess_over_c'] < 1e-5
               and s['unbalanced_over_applied_max'] < 1e-4 and ratio is not None and ratio < 1e-3)
    if settled and exit_code == 0 and hold_done:
        return 'a', 'release and hold complete; hold state satisfies the original material and balances'
    held = (s.get('total_time', 0.)-1-r['level']) if s else 0.
    if settled and held >= 1e3*first_increment(r):
        return 'a', (f'release complete; the run hit its limit (exit {exit_code}) in the hold at hold time {held:.3g} '
                     f'(>= 1e4 tau), after the state had settled; that state satisfies the original material and balances')
    hold = [d for d in r.get('displacement_tables', []) if 'hold_u_change_max_m' in d]
    decades = (hold[-1]['time']-1-r['level'])/hold[0]['dt'] if hold and hold[0]['dt'] > 0 else 0.
    r['hold_time_span_over_first_increment'] = decades
    ov0 = next((h['overstress_over_c'] for h in r.get('increments', []) if h['step'] == 3), None)
    late = half = None; saturating = False
    if hold and hold[-1]['dt'] > 0:
        t0 = 1+r['level']; t_end = hold[-1]['time']-t0
        rate = [(d['time']-t0, d['du_max_m']/d['dt']) for d in hold if d['dt'] > 0]
        at = lambda t: min(rate, key=lambda x: abs(x[0]-t))[1]
        early, mid = at(t_end/10), at(t_end/10**.5)
        late = rate[-1][1]/early if early > 0 else None
        half = rate[-1][1]/mid if mid > 0 else None
        r['hold_rate_last_over_rate_at_tenth_of_hold_time'] = late
        r['hold_rate_last_over_rate_at_third_of_hold_time'] = half
        # saturating: the rate settles towards a nonzero constant (second half-decade changes less than the first)
        saturating = (late is not None and half is not None and half > .95 and early > 0 and mid > 0
                      and rate[-1][1]/mid > mid/early)
        r['hold_rate_saturating'] = saturating
    if ov is not None and ov > 1e-2 and late is not None and .5 < late <= .9 and decades >= .99e5 and saturating:
        return 'b', (f'constant-load hold keeps flowing over {decades:.3g} x the first hold increment and the rate '
                     f'levels off at a nonzero value: over the last decade x{late:.3g}, over the last half-decade '
                     f'x{half:.3g}; overstress {ov0:.3g} -> {ov:.3g} c, moved {r.get("hold_u_change_max_m", 0):.3g} m'
                     + ('' if exit_code == 0 else f' (run ended, exit {exit_code})'))
    if ov is not None and ov > 1e-2 and late is not None and .5 < late <= .9 and decades >= 99.:
        return 'c', (f'decelerating flow: over the last decade of hold the rate fell to {late:.3g} of its value, '
                     f'overstress {ov0:.3g} -> {ov:.3g} c, hold movement {r.get("hold_u_change_max_m", 0):.3g} m; needs a longer hold')
    if ov is not None and ov > 1e-2 and late is not None and late > .9 and decades >= 99.:
        return 'b', (f'constant-load hold keeps flowing over {decades:.3g} x the first hold increment: overstress '
                     f'{ov0:.3g} -> {ov:.3g} c, rate last/first {ratio:.3g}, over the last decade {late:.3g}'
                     + ('' if exit_code == 0 else f' (run ended, exit {exit_code})'))
    if exit_code == 124:
        return 'c', f'timeout (2700 s) at release {rel:.6g}' + (f', hold time {r["hold_time_reached"]:.4g}' if 'hold_time_reached' in r else '')
    return 'c', f'exit {exit_code}, release {rel:.6g}, hold final overstress {ov}, rate ratio {ratio}'


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    meta = {}
    for l in (run/'meta.txt').read_text().splitlines():
        k, _, v = l.partition(' ')
        meta[k] = v
    kv = meta.pop('ratio').split()
    meta['ratio'] = kv[0]; meta.update(dict(zip(kv[1::2], kv[2::2])))
    exit_code = int((run/'exit.txt').read_text().split()[0])
    t = (run/'time.txt').read_text().split()
    wall = float(t[t.index('s')-1]) if 's' in t else None
    r = json.loads((run/'audit.json').read_text())
    cls, why = classify(r, exit_code, float(meta['hold_period']))
    rec = dict(issue=15, patch='0033', classification=cls, reason=why, exit=exit_code, wall_s=wall,
               max_rss_kB=int(t[t.index('KB')-1]) if 'KB' in t else None, meta=meta, audit=r)
    out.write_text(json.dumps(rec, indent=1)+'\n')
    print(cls, why)


if __name__ == '__main__':
    main()
