"""Append a hold step to a case-A style deck (issue #49): full gravity, no cavity forces, constant load.

With CCX_MC_VISCOSITY set, the hold lets the viscous overstress of the release step decay.
usage: add_hold_step.py IN.inp OUT.inp HOLD_PERIOD FIRST_INCREMENT
"""
from pathlib import Path
import sys

src, out, period, first = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
lines = src.read_text().rstrip('\n').split('\n')
k = [i for i, l in enumerate(lines) if l.upper().startswith('*DLOAD, AMPLITUDE=UP')]
t = [i for i, l in enumerate(lines) if l.upper().startswith('*TEMPERATURE, AMPLITUDE=ONE')]
if len(k) != 1 or len(t) != 1 or not lines[-1].upper().startswith('*END STEP'):
    sys.exit('unexpected deck layout')
lines += ['*STEP, INC=2000', '*STATIC', f'{first:g},{period:g},,', '*TEMPERATURE, AMPLITUDE=ONE', lines[t[0]+1],
          '*DLOAD, OP=NEW, AMPLITUDE=ONE', lines[k[0]+1], '*CLOAD, OP=NEW',
          '*EL PRINT, ELSET=Eall, FREQUENCY=100000', 'S, PEEQ',
          '*NODE PRINT, NSET=Nall, FREQUENCY=100000', 'U',
          '*NODE FILE, FREQUENCY=100000', 'U', '*EL FILE, FREQUENCY=100000', 'S,PEEQ', '*END STEP']
out.write_text('\n'.join(lines)+'\n')
