# Testing

The targets are CalculiX **2.21** and upstream **master pinned in [UPSTREAM](UPSTREAM)**.
Default builds apply patches 0001–0021, 0023–0026 and 0031–0034; 0011 is
2.21-only. `--forecast` adds candidate 0022, and `--mt` adds 0027, 0030 and the
SPOOLES patch; both create separately named binaries. Patches 0028–0029 are
retired.

## Qualification of 0.1.1

All four build configurations (default, `--forecast`, `--mt` and
`--forecast --mt`) of the 0.1.1 patch series were qualified on both targets on
2026-12-23 and 2026-12-24, on Ubuntu 24.04 x86-64 with gcc/gfortran 13.3, from
clean `git archive` exports. Between the qualified development commit and this
release, the patch bodies and build scripts are unchanged; only the author
address in 15 patch headers and the text of `patches/README-candidates.md`
differ, and neither reaches the compiled source. The default patched and stock
binaries rebuilt from these patches and scripts are byte-identical to the
qualified ones apart from the build timestamp and the GNU build ID.

| Check | Result |
|---|---|
| Python tests (`python3 -m unittest discover -s tests`) | 494 passed, 2 skipped (496 run) on the release tree |
| Full upstream example suites (`scripts/test.sh TARGET --full`) | all 593 (2.21) and 642 (master) jobs run with their expected exits, and outputs match the stock solver, in the default and `--forecast` builds |
| Benchmark families (`scripts/benchmarks.sh`) | 2.21: 101 pass, 13 negative controls, 2 expected failures; master: 100, 13 and 3; in the default, `--forecast` and `--mt` builds. Riks families: 49 pass and 12 controls per target |
| Independent implementations | code_aster circular opening and material points, MFront material points: 22 pass and 21 negative controls per target, in the default, `--forecast` and `--mt` builds |
| Forecast candidate (0022) | 7 native convergence decisions and 3 failing old-policy controls pass on both targets |
| Relaxation controls (0024, 0034) | attempt control (STEPS 200/2000), elastic-unloading and temperature-change mass bounds pass on both targets |
| Abaqus-style flow potential (0025) | all 47 reference paths and 255 constructed returns per target pass |
| Viscosity (0033) | point check at 4,000 material points and the case-A crop benchmark pass; end state within 0.43 % and 0.045 % of the plain Newton displacement at relaxation times 1e-5 and 1e-6 |
| Multithreaded builds | plain `--mt` and `--forecast --mt` pass the multithreaded rule of [RELEASING.md](RELEASING.md) on both targets; 0 wrong of 16,000 repeated solves and 32,000 factorizations per target |
| Restart (0024; recorded 2026-12-15, before 0031–0034) | interrupted relaxation restarts preserve the plastic state, stresses and displacements bitwise; matched-grid split and single runs agree within 2.89e-6 |

The excavation decks of [KNOWN_ISSUES.md](KNOWN_ISSUES.md) are not release
tests. Long original-model runs are not used as acceptance tests.

## What the checks establish

| Check | Compared with | Command |
|---|---|---|
| Six Mohr–Coulomb regression decks | corrected numerical references | `sh scripts/test.sh TARGET` |
| Single elements, hardening and load/unload/rotation paths; viscous mixture (0033) at 4,000 material points | independently coded active-set reference and closed forms; Duvaut-Lions mixture and central differences | `sh scripts/verify.sh TARGET` |
| Full upstream suite | stock executable, expected process exits, required outputs; selected temperature corrections must also match numerical references | `sh scripts/test.sh TARGET --full` |
| State, assignment, NLGEOM, uniaxial/apex, continuation, erosion, contact and circular opening | analytical solutions, continuous/restarted runs and stock negative controls | `sh scripts/benchmarks.sh TARGET` |
| Optional viscosity (0033): case-A crop released and held with `CCX_MC_VISCOSITY` 1e-5 and 1e-6 | plain Newton end state; no overstress left, difference falls with the relaxation time | `sh scripts/benchmarks.sh TARGET only=viscosity` (in the default set) |
| Material points | code_aster's own Mohr–Coulomb implementation | `sh scripts/benchmarks.sh TARGET only=aster` |
| Circular opening with excavation/reload | code_aster on the same mesh | `sh scripts/benchmarks.sh TARGET only=aster_tunnel` |
| Material points and shear convention | TFEL/MFront implementation | `TFEL_DIR=... sh scripts/benchmarks.sh TARGET only=mfront` |
| Validation tooling | missing/stale outputs, process failures, bad caches, patch selection and numerical controls | `python3 -m pytest tests` |
| Fast excavation diagnostics | held/ramped cropped initial state, short relaxation budgets and a closed-form positive control | `python3 verify/issue020/run_small.py BINARY NEW_OUTPUT` |

`verify/mc_reference.py` uses an independent algorithm but shares the project's
interpretation of the model. code_aster and MFront provide implementations by
other authors. Stress is compared at every requested increment; equivalent
plastic strain conventions differ between codes. MFront's edge/apex smoothing
is handled with documented tolerances.

A negative control must reproduce the bug or expected failure; two failed
solvers are not a successful comparison. Expected singular mechanisms are
accepted only by the benchmark's explicit checks. Timeouts, missing output,
nonfinite values and arbitrary crashes are not successful solves.

## Repeat the default checks

Use a clean committed export, as described in [RELEASING.md](RELEASING.md),
and run these for each target:

```sh
sh scripts/build.sh TARGET --stock
sh scripts/test.sh TARGET
sh scripts/verify.sh TARGET
python3 verify/issue027/check_attempts.py _install/bin/ccx-TARGET-patched _work/TARGET/attempt-control
sh scripts/test.sh TARGET --full
sh scripts/benchmarks.sh TARGET
sh scripts/benchmarks.sh TARGET only=aster,aster_tunnel
TFEL_DIR=/path/to/tfel sh scripts/benchmarks.sh TARGET only=mfront
python3 -m pytest tests
```

Replace TARGET with `2.21` or `master`. The external checks need the configured
code_aster Docker image and TFEL installation. Capture the image digest,
compiler versions, command exits, binary/input/output hashes and run directory.
A missing dependency leaves a gate pending; it does not turn it into a pass.

## Candidate and feature checks

For the separately selected forecast candidate:

```sh
sh scripts/build.sh TARGET --forecast
python3 verify/convergence_forecast.py _work/TARGET/patched-forecast/src \
  --reference-source _work/TARGET/patched/src --sanitize
```

The default source is the old-policy control. These seven decisions do not
prove that the candidate cures a whole-model convergence failure.

`verify/issue026/check_rebase.py` checks stabilization against an independent
C3D8 stiffness/mass recursion, separate-step mode transitions, parser rejection
and output identity. Its baseline must be the stated through-0025 build.
`verify/riks_prefix_fields.py` audits accepted histories and complete printed
fields of interrupted Riks runs; it always reports full-release acceptance as
false. `verify/excavation_fields.py` retains the stricter complete-run gate.

Newton snapshots, all-point material replays, fragment bounds and their exact
commands are described in the READMEs under `verify/`. The retired residual
continuation candidate (0028–0029) is described in
[verify/issue020/RESIDUAL_ARC.md](verify/issue020/RESIDUAL_ARC.md).
