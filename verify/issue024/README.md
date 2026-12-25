# Issue 024 working scripts

- `mkpatch.py`: writes `patches/<target>/0025-*.patch` from a scratch tree patched through
  0023 (`src.0023`) and the edited tree (`src`). The paths inside are from the original session.
- `build_host.sh`: builds `ccx-<target>-0025` on buildhost with the flags of `scripts/build.sh`.
- `bitid_compare.sh`: with the option absent, compares the through-0023 and 0025 binaries byte for
  byte on mohr1–6 and r160.
- `run_cases.sh`: the case A–D load-control runs with `ECCENTRICITY=0.1` (2.21, 3 h cap).
- `add_diag_mw.py`: diagnostic-only edit (never distributed) that logs each material call's state
  (elastic, MC, cap, both). Count the log with
  `~/work/issue022_hyperbolic/diag_count.py`.

Run artifacts are on buildhost in `~/work/issue024_abaqus/`.


Current reproducible return controls (2026-12-15):

- `constructed_returns.py LIB.so NEW.json --rotations --tangents`: known admissible
  returns, complete stress/plastic state, rotations, tangent and active-surface
  equality. `--expect-cutbacks` is an explicit old-code negative control.
- `generate_constructed_returns.py NEW.json`: optional 80-digit fixture generation
  with mpmath 1.3.0. Normal verification reads the committed JSON and needs no
  precision-library dependency.
- `regen_0025.py CACHE_ROOT`: safe regeneration from pinned 8afac91 plus
  `return_roots.diff`, with no-fuzz source validation for all four configurations
  on both targets. The historical `mkpatch.py` above is not used for this revision.
