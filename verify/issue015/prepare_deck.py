"""Copy an excavation release deck and append a constant-load hold step (issue #15, patch 0033).

The release step (step 2) is unchanged except for output: PEEQ is printed once, at its end;
displacements at every increment; *NODE FILE / *EL FILE output is dropped. With --level L < 1 the
release step stops at step time L (amplitudes UP/DOWN are step-time ramps over 0..1), and the hold
keeps gravity L*g and the balancing forces (1-L)*B. The hold step prints U at every increment and
S, PEEQ at its end. Material, temperature, supports, loads and tolerances are not changed.

usage: prepare_deck.py IN.inp OUT.inp HOLD_PERIOD FIRST_INCREMENT [--level L]
"""
import argparse
from pathlib import Path


def main():
    a = argparse.ArgumentParser()
    a.add_argument('src'); a.add_argument('out')
    a.add_argument('period', type=float); a.add_argument('first', type=float)
    a.add_argument('--level', type=float, default=1.)
    a.add_argument('--hold-max', type=float, default=None, help='maximum hold increment')
    a.add_argument('--restart', action='store_true', help='write *RESTART files: release every 10, hold every 5 increments')
    o = a.parse_args()
    L = o.level
    if not 0. < L <= 1.:
        raise SystemExit('level must be in (0, 1]')
    lines = Path(o.src).read_text().rstrip('\n').split('\n')
    up = lambda s: s.strip().upper()
    steps = [i for i, l in enumerate(lines) if up(l).startswith('*STEP')]
    ends = [i for i, l in enumerate(lines) if up(l).startswith('*END STEP')]
    if len(steps) != 2 or len(ends) != 2 or ends[1] != len(lines)-1:
        raise SystemExit('expected a two-step deck')
    head, step2 = lines[:steps[1]], lines[steps[1]:ends[1]]
    out, i, grav, cload, temp = [], 0, None, [], None
    while i < len(step2):
        l = step2[i]; u = up(l)
        if u.startswith('*') and not u.startswith('**'):
            j = i+1
            while j < len(step2) and not (step2[j].startswith('*') and not step2[j].startswith('**')):
                j += 1
            data = step2[i+1:j]
            if u.startswith('*EL PRINT') or u.startswith('*NODE PRINT') or u.startswith('*NODE FILE') or u.startswith('*EL FILE'):
                pass  # replaced below
            elif u.startswith('*STATIC'):
                f = [x.strip() for x in data[0].split(',')]
                if float(f[1]) != 1.:
                    raise SystemExit('expected unit release step period')
                f[1] = repr(L) if L < 1 else f[1]
                out += [l, ', '.join(f)] + data[1:] + (['*RESTART, WRITE, FREQUENCY=10'] if o.restart else [])
            else:
                if u.startswith('*DLOAD'):
                    if 'AMPLITUDE=UP' not in u.replace(' ', '') or len(data) != 1:
                        raise SystemExit('unexpected gravity load')
                    grav = data[0]
                elif u.startswith('*CLOAD'):
                    if 'AMPLITUDE=DOWN' not in u.replace(' ', ''):
                        raise SystemExit('unexpected release load')
                    cload += data
                elif u.startswith('*TEMPERATURE'):
                    if 'AMPLITUDE=ONE' not in u.replace(' ', '') or len(data) != 1:
                        raise SystemExit('unexpected temperature')
                    temp = data[0]
                out += [l] + data
            i = j
        else:
            out.append(l); i += 1
    if grav is None or temp is None or not cload:
        raise SystemExit('release step lacks gravity, temperature or release forces')
    out += ['*EL PRINT, ELSET=Eall, FREQUENCY=100000', 'PEEQ',
            '*NODE PRINT, NSET=Nall, FREQUENCY=1', 'U', '*END STEP']
    g = [x.strip() for x in grav.split(',')]
    g[2] = repr(float(g[2])*L)
    hold = ['*STEP, INC=2000', '*STATIC', f'{o.first:g},{o.period:g},,' + ('' if o.hold_max is None else f'{o.hold_max:g}')] + (['*RESTART, WRITE, FREQUENCY=5'] if o.restart else []) + [
            '*TEMPERATURE, AMPLITUDE=ONE', temp,
            '*DLOAD, OP=NEW, AMPLITUDE=ONE', ', '.join(g)]
    if L < 1:
        hold.append('*CLOAD, OP=NEW, AMPLITUDE=ONE')
        for r in cload:
            f = [x.strip() for x in r.split(',')]
            hold.append(f'{f[0]}, {f[1]}, {float(f[2])*(1-L):.9e}')
    else:
        hold.append('*CLOAD, OP=NEW')
    hold += ['*EL PRINT, ELSET=Eall, FREQUENCY=100000', 'S, PEEQ',
             '*NODE PRINT, NSET=Nall, FREQUENCY=1', 'U', '*END STEP']
    Path(o.out).write_text('\n'.join(head+out+hold)+'\n')


if __name__ == '__main__':
    main()
