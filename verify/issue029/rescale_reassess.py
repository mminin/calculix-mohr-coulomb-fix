"""Outside-strict components of an MT suite under the per-component and per-tensor scales (no solver runs)."""
import json, sys
from pathlib import Path
# usage: rescale_reassess.py TOOLS_DIR MT_SUITE SERIAL_SUITE OLD_ORDINARY_REPORT.json
tools = Path(sys.argv[1]); sys.path.insert(0, str(tools))
import check_ordering_null as control
mt, ser, old = Path(sys.argv[2]), Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text())
decks = sorted({f.stem for e in ('dat', 'frd') for f in ser.glob(f'*.{e}') if (ser/f'{f.stem}.inp').is_file()})
outside, assessed = [], 0
for deck in decks:
    rows, _ = control.errors(mt, ser, deck); assessed += len(rows)
    outside += [(f'{deck}.{k[0]}', k[1], k[2]) for k, v in rows.items() if not v[2]]
old_out = {(r['file'], r['index'], r['component']) for r in old['results'] if 'structure' not in r}
new = set(outside)
print(json.dumps(dict(assessed=assessed, old_outside=len(old_out), new_outside=len(new),
    new_not_in_old=sorted(new-old_out), left_strict=sorted(old_out-new),
    old_blocks=[(r['file'], r['component'], r['error'], r['scale']) for r in old['results'] if r['verdict']=='BLOCKS'],
    blocks_still_outside=[r['file'] for r in old['results'] if r['verdict']=='BLOCKS' and (r['file'], r['index'], r['component']) in new]), indent=1))
