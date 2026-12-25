"""Write stiini.bin (accepted stress at the increment start) into a native first-iteration capture. #49, 2026-12-22.

verify/issue020/capture_deck.py needs it to build a restart deck. The capture saves the accepted history
(xstateini) and the accepted displacement (vini.bin; vold is CalculiX's extrapolated first iterate), not the
accepted stress. With no plastic-strain hardening the accepted stress is the material update at vini with that
history. Printed checks: (1) its forces balance the deck's loads at the start release, (2) the update adds no
plastic strain (the accepted state is reproduced, not a new return).
usage (repo root): accepted_stress.py SNAPSHOT INPUT.inp
"""
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from newton_direction import FrozenOperator, native_material
from check_root import LIB, RATIO, deck_loads

snap, inp = Path(sys.argv[1]), sys.argv[2]
if not (snap/'vini.bin').is_file():
    raise SystemExit('capture lacks vini.bin; rebuild the capture binary with the current verify/newton_snapshot.py')
tmp = Path(tempfile.mkdtemp(prefix='accepted-'))
for f in snap.iterdir():
    if f.is_file(): (tmp/f.name).symlink_to(f.resolve())
(tmp/'vold.bin').unlink(); (tmp/'vold.bin').symlink_to((snap/'vini.bin').resolve())
with native_material(LIB, RATIO) as update:
    op = FrozenOperator(tmp, update)
    lam0, dlam, lam1 = np.fromfile(snap/'load_fraction.bin')
    gravity, cload = deck_loads(op, inp)
    r, K, stress, state = op.evaluate(np.zeros(op.n))
    unbalance = float(np.max(abs(lam0*gravity+(1-lam0)*cload-op.force(stress))))
    peeq_change = float(np.max(abs(state[..., 0]-op.history[..., 0])))
    m = op.snapshot.meta
    full = np.zeros((m['ne'], m['mint'], 6)); full[op.elements] = stress
    full.tofile(snap/'stiini.bin')
shutil.rmtree(tmp)
print(f'start release {lam0!r}: unbalance {unbalance:.3g} N, PEEQ change {peeq_change:.3g} -> {snap}/stiini.bin')
