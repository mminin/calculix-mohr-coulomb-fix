# Private exact-MODALSTRESS candidate: reproduction guide

This documents the private experimental tooling in this directory for the
exact-derivative `dgdu` candidate behind issue 029's modal-stress sensitivity
work. It is not a distributed CalculiX patch and makes no release-readiness
claim. All paths below are placeholders for your own local trees.
Run the commands from this directory (`cd verify/issue029/modalstress` from
the repository root).

## The problem: fixed-displacement finite-difference cancellation

`sens_modalstress` sensitivity numbers (`dgdu`) are computed with a forward
finite difference using a FIXED absolute displacement step (`dispmin=1e-8`,
see `objectivemain_se.c` and `stress_sen_dv.c`). Mass-normalized modes have
magnitudes `|u| ~ 6e3`, so the relative step is about `1.5e-12`. Subtracting
almost identical recovered von Mises stresses (of order `1e8`) loses precision:
cancellation noise of about `1e-4` per entry, amplified by the close-eigenvalue
factor `1/(lambda3-lambda4)` to about `1e-2`. A scaled-step sweep reduces the
error only linearly before hitting a roundoff floor.

The private remedy avoids the subtraction entirely: recover the stress of the
unit displacement field alone (linear results/extrapolation, no subtraction of
O(1e8) stresses) and differentiate von Mises stress analytically,
`dsigma_vm = 1.5 (s:dS)/sigma_vm`, with the KS weight taken at the unperturbed
modal stress. The derivative lives in `modalstress_exact.c`;
`exact_vm_patch.py` produces the patched `stress_sen_dv.c`.

The exact branch supports **linear-elastic small-strain modal stress only**.
With the opt-in enabled it fails closed (`*ERROR ... exit 201`) for unsupported
domains: temperature/prestress, NLGEOM, user elements, and non-linear-elastic
or plastic materials.

## Build an isolated candidate with `build_exact.sh`

```sh
# 2.21
sh ./build_exact.sh /absolute/2.21/patched-mt/src /absolute/new-exact-221 ccx_2.21.a ccx_2.21.o
# master
EXTRA_CFLAGS=-fopenmp sh ./build_exact.sh /absolute/master/patched-mt/src /absolute/new-exact-master CalculiX.a CalculiX.o
```

- `SRC_DIR`: an ALREADY BUILT MT source tree. The script does not configure or
  compile the whole of CalculiX; it recompiles only `stress_sen_dv.c` plus
  `modalstress_exact.c` and relinks against the pinned objects in `SRC_DIR`.
  It also resolves the sibling SPOOLES tree at `SRC_DIR/../../../SPOOLES.2.2`
  (needs `MT/src/spoolesMT.a` built), so an arbitrary clean source directory
  does NOT suffice.
- `OUT_DIR`: a NEW output directory (the script creates it). Do not point it
  at an existing `_install` tree or overwrite production sources; the original
  `stress_sen_dv.c` is copied to `stress_sen_dv.orig.c` inside `OUT_DIR` and
  the candidate diff is kept as `candidate.diff`.
- Use absolute `SRC_DIR` and `OUT_DIR` paths: the script changes directory
  before compiling and linking. It uses the exact SPOOLES archives described
  above; it does not automatically select the normal build's separate
  `SPOOLES.2.2-mt` tree or qualify changes to that library.
- Archive/main-object names differ per target:
  - CalculiX 2.21: `ARCHIVE=ccx_2.21.a`, `MAINOBJ=ccx_2.21.o`, no extra flags.
  - master: `ARCHIVE=CalculiX.a`, `MAINOBJ=CalculiX.o`,
    `EXTRA_CFLAGS=-fopenmp`.

The script writes `fingerprints.sha256` for the pinned sources, the patched
source and the produced `ccx` binary.

## Run the native controls with `run_controls.py`

```sh
python3 run_controls.py CANDIDATE_BIN PRODUCTION_MT_BIN TEST_DIRECTORY NEW_OUTPUT_DIR
```

- `CANDIDATE_BIN`: the `ccx` binary built by `build_exact.sh`.
- `PRODUCTION_MT_BIN`: the production MT reference binary.
- `TEST_DIRECTORY`: an upstream CalculiX test directory containing the small
  control decks (`sens_freq_orien`, `beam_sens_stress_coord1`,
  `beam_sens_ps13`, `plate2dpeeq`, `sensitivity_V`, `opt3`, and the mandatory
  `sens_modalstress`). Target-specific decks that are absent (for example
  `plate2dpeeq` on master) are recorded as explicit skips, not passes.
- `NEW_OUTPUT_DIR`: a NEW directory; it must not exist yet.

The harness runs the production reference (1 thread), the candidate default,
and the candidate opt-in per deck. Non-`sens_modalstress` decks must produce
identical parsed FRD frames and `.dat` bytes in every mode. For
`sens_modalstress` it additionally checks the forward-difference fallback,
the explicit-zero flag, two four-thread repeats through the unchanged strict
`compare_frd.py` / `compare_modal.py` gates, and an opt-in plastic-material
negative control that must fail closed with exit 201. The tool exits nonzero
unless every present deck passes and always writes a `controls.json` receipt,
including partial receipts on exceptions.

## Environment switches

- `MODALSTRESS_EXACT_DGDU=1`: opt in to the exact derivative. Without it the
  candidate behaves exactly like production (original forward difference).
- `MODALSTRESS_EXACT_DGDU=0`: explicit zero; retains the original behavior.
- `MODALSTRESS_DIAG_FD=1`: forces the original forward difference even when
  the exact branch is requested (diagnostic only; it disables the exact branch,
  so it only takes effect together with `MODALSTRESS_EXACT_DGDU=1`).

## Domain guards: `check_domain.py`

```sh
python3 check_domain.py CANDIDATE_BIN PRODUCTION_MT_BIN SENS_MODALSTRESS_INP NEW_OUTPUT_DIR
```

`SENS_MODALSTRESS_INP` is the path to the pinned `sens_modalstress.inp` file,
not its containing test directory. This differs from `run_controls.py` above.

Bounded native controls for the domain guards: the original positive control
plus unsupported variants (temperature, prestress, NLGEOM, plastic material)
on both targets, each requiring successful production/default/explicit-zero
controls and a specific opt-in rejection error. The committed receipt
issues/evidence/029-modalstress-domain-controls.json
records 40 expected native outcomes. User elements and other material
combinations remain unassessed; a corrected Neo-Hooke pilot still wrote
nonfinite reference FRD fields despite exit 0 and is NOT qualified. The NLGEOM
diagnostic uses a fixed large KS stress scale to reach the guard and
establishes no numerical accuracy.

## What is verified, and what is not

Verified narrow result: on both targets (2.21 and master), two observed
four-thread repeats pass the unchanged strict supported field/modal comparisons
on the small `sens_modalstress` example. Receipts:

- 029-modalstress-exact-derivative.json
- 029-modalstress-exact-hardening.json
- 029-modalstress-integration-review.json

Deliberately unresolved (do not read this tooling as closing them):

- serial translation spread (~5e-6, likely from coordinate FD `dgdx`);
- pre-existing target-to-target (2.21 vs master) sensitivity differences;
- rounded MT nondeterminism between four-thread repeats;
- the static `MISESSTRESS` objective;
- broader MT qualification and publication-level qualification.

No strict failure is waived. This is private experimental tooling supporting
issue 029, not a distributed patch or a release-readiness claim.
