"""Markdown table of the issue-015 viscous receipts (issues/evidence/015-visc-*.json).

For each run: class, release reached, first release level with overstress >= 0.01 c, hold final overstress,
hold rate last/first, hold movement, unbalanced force / applied, worst yield excess, wall time.
usage (repo root): summary.py [--json OUT.json]
"""
import json
from pathlib import Path
import sys


def first_over(r, thr=.01):
    for h in r.get('increments', []):
        if h['step'] == 2 and h['overstress_over_c'] >= thr:
            return h['step_time']
    return None


def row(p):
    d = json.loads(p.read_text())
    r = d.get('audit') or dict(level=1., release_reached=d.get('release_reached'), increments=[])
    s = r.get('stress_audit') or {}
    name = p.stem.replace('015-visc-', '')
    f = lambda v, fmt='.2g': '—' if v is None else format(v, fmt)
    return name, d['classification'], dict(
        level=r['level'], release=r.get('release_reached'), first_over_1pct=first_over(r),
        hold_overstress=r.get('hold_final_overstress_over_c'), rate_ratio=r.get('hold_rate_last_over_first'),
        hold_move_m=r.get('hold_u_change_max_m'), unbalanced=s.get('unbalanced_over_applied_max'),
        yield_excess=max(s.get('shear_yield_excess_over_c', -1), s.get('tension_excess_over_c', -1)) if s and not s.get('incomplete_table') else None,
        wall_s=d.get('wall_s'), exit=d['exit'], reason=d['reason']), f


def main():
    if not sorted(Path('issues/evidence').glob('015-visc-*.json')):
        raise SystemExit('no receipts in issues/evidence/015-visc-*.json; the run records are kept in the development repository')
    rows = [row(p) for p in sorted(Path('issues/evidence').glob('015-visc-*.json')) if p.name != '015-visc-final.json']
    print('| deck | held at | class | release reached | overstress ≥ 0.01 c from | hold final overstress / c | hold rate last/first | hold movement (m) | unbalanced / applied | yield excess / c | wall (s) |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for name, cls, v, f in rows:
        print(f"| {name.split('-L')[0]} | {v['level']:g} | **{cls}** | {f(v['release'], '.6g')} | {f(v['first_over_1pct'], '.4g')} | "
              f"{f(v['hold_overstress'])} | {f(v['rate_ratio'])} | {f(v['hold_move_m'], '.3g')} | {f(v['unbalanced'])} | "
              f"{f(v['yield_excess'])} | {f(v['wall_s'], '.0f')} |")
    if '--json' in sys.argv:
        Path(sys.argv[sys.argv.index('--json')+1]).write_text(json.dumps({n+'|'+str(v['level']): dict(cls=c, **v) for n, c, v, _ in rows}, indent=1)+'\n')


if __name__ == '__main__':
    main()
