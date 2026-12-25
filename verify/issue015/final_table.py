"""Final per-deck classification for issue #15/#16/#20 B-D from issues/evidence/015-visc-*.json.

One row per deck at full release. A later run (suffix -t1e-3, then batch 2 -h1e6: hold 1e6 tau) replaces
an earlier (c); an (a)/(b) is never replaced by a later (c). Partial-release holds (suffix -L<level>) are listed separately. Prints markdown and writes JSON.
usage (repo root): final_table.py OUT.json
"""
import json
from pathlib import Path
import sys

ORIG = {}  # last accepted release of the original failing run (inventory)
for l in Path('_work/issue015-visc/inventory.txt').read_text().splitlines():
    f = l.split()
    ORIG[f[0].replace('_rel0007', '')] = float(f[3])


def load(p):
    d = json.loads(p.read_text())
    r = d.get('audit') or {}
    s = r.get('stress_audit') or {}
    meta = d.get('meta', {})
    tau = meta.get('tau') or (meta.get('ratio', '').split()[4] if 'tau' in meta.get('ratio', '') else '1e-4')
    if isinstance(tau, str) and ' ' in tau:
        tau = tau.split()[0]
    hold = r.get('hold_time_reached')
    first = float(meta.get('first_increment', '1e-3') if isinstance(meta.get('first_increment'), str) else 1e-3)
    return dict(cls=d['classification'], reason=d['reason'], tau=tau, exit=d.get('exit'), wall=d.get('wall_s'),
                release=r.get('release_reached', d.get('release_reached')), hold=hold,
                ov=r.get('hold_final_overstress_over_c'), move=r.get('hold_u_change_max_m'),
                late=r.get('hold_rate_last_over_rate_at_tenth_of_hold_time'),
                unb=None if s.get('incomplete_table') else s.get('unbalanced_over_applied_max'),
                yex=None if not s or s.get('incomplete_table') else max(s['shear_yield_excess_over_c'], s['tension_excess_over_c']),
                bin=meta.get('bin_sha256', '')[:12], file=p.name)


def evidence(v):
    f = lambda x, fmt='.2g': '—' if x is None else format(x, fmt)
    if v['cls'] == 'a':
        return f"settles: overstress {f(v['ov'])} c, yield excess {f(v['yex'])} c, unbalanced {f(v['unb'])} of load, hold movement {f(v['move'], '.2g')} m"
    if v['cls'] == 'b':
        ht = None if v['hold'] is None else v['hold']/float(v['tau'])
        return f"flows at constant load: overstress {f(v['ov'])} c after a hold of {f(ht, '.2g')} τ, rate over last decade ×{f(v['late'])}, moved {f(v['move'], '.3g')} m"
    return v['reason']


def main():
    runs = {}
    if not sorted(Path('issues/evidence').glob('015-visc-*.json')):
        raise SystemExit('no receipts in issues/evidence/015-visc-*.json; the run records are kept in the development repository')
    for p in sorted(Path('issues/evidence').glob('015-visc-*.json')):
        if p.name == '015-visc-final.json':
            continue
        name = p.stem.replace('015-visc-', '')
        runs[name] = load(p)
    rows, partial = {}, []
    rank = lambda n: 2 if n.endswith('-h1e6') else 1 if n.endswith('-t1e-3') else 0   # later batches first
    for name, v in sorted(runs.items(), key=lambda kv: rank(kv[0])):
        if '-L0' in name:
            partial.append((name, v)); continue
        base = name.replace('-t1e-3', '').replace('-h1e6', '')
        if base in rows and v['cls'] == 'c' and rows[base][1]['cls'] != 'c':
            continue  # never replace an (a)/(b) by a later (c)
        rows[base] = (name, v)
    out = {}
    print('| deck | original stop | τ | class | evidence |')
    print('|---|---|---|---|---|')
    for base in sorted(rows):
        name, v = rows[base]
        o = ORIG.get(base)
        first = runs.get(base)
        note = '' if name == base else f" ({'batch 2' if name.endswith('-h1e6') else 'rerun'}; first run: {first['cls']}, {first['reason'][:60]})" if first else ''
        print(f"| {base} | {'—' if o is None else format(o, '.4g')} | {v['tau']} | **{v['cls']}** | {evidence(v)}{note} |")
        out[base] = dict(v, run=name, original_stop=o)
    for name, v in partial:
        print(f"| {name} (partial-release hold) | | {v['tau']} | settles | {evidence(v)} |")
        out[name] = v
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
    c = [v['cls'] for k, v in out.items() if '-L0' not in k]
    print('\ncounts', {k: c.count(k) for k in 'abc'}, 'decks', len(c))


if __name__ == '__main__':
    main()
