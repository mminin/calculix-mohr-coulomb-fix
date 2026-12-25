# Small excavation reproducer

For bounded continuation with the original material law unchanged throughout,
see the [frozen residual-arc diagnostic](RESIDUAL_ARC.md). It independently
assembles input loads and follows artificial-force turning points before
requiring equilibrium with the artificial force completely removed.

Use this for bounded convergence experiments. The original large acceptance
jobs have ended at their wall bounds. The model has **180 CPE8 elements, 623 input nodes and 4,860
integration points**. It is the committed r160 crop from case A's recorded
starting state at release **0.5726776862144468**.

The builder compacts sparse original IDs to consecutive labels. Coordinates,
connectivity, all 27 initial stress tensors per element, material parameters,
nodal loads, temperatures and supports retain their original numeric payloads.
No mesh coarsening or constitutive change is involved. A manifest records the
pinned source hash, profile hashes and original-to-compact label maps. Native
allocation estimates drop from 6,900 element slots to 180; the physical element
count was already 180 in the crop.
Paired sparse/compact Newton runs retain byte-identical STA and CVG histories
on both tested targets, so the tested convergence behavior survives compaction.

Run the default diagnostic suite with an explicitly supplied solver:

```sh
python3 verify/issue020/run_small.py /path/to/ccx-patched _work/small-repro-001
```

The output directory must be new. Cases run sequentially with a default
60-second wall bound each, including process-group cleanup on timeout. The
tested default suite takes approximately **38 seconds on 2.21** and **52 seconds
on master** on the qualification machine; runtime varies with the machine/load.

| Case | Purpose |
|---|---|
| `newton-ramp` | Original remaining release path, with complete accepted S/PEEQ/U output |
| `newton-hold` | Keep both force amplitudes constant at their starting values; test the starting state without adding release |
| `relaxation-ramp-20`, `relaxation-ramp-200` | Observe short relaxation attempts and their cutback behavior on the continuing path |
| `relaxation-hold-20`, `relaxation-hold-200` | The same short-budget checks with held loads |
| `elastic-control` | One-element unloading case with known stress, displacement and zero plastic state; must converge |

Relaxation diagnostics retain the 1e-5 equilibrium ratio and allow one cutback.
The small pseudo-step budgets are deliberate work limits, not a claim that an
equilibrium should be reached in 20 or 200 steps. The positive elastic control
uses its own 1e-8 ratio and 2,000-step budget. Each case gets a clean environment:
the crop explicitly restores its original tension-cutoff ratio; the elastic
control uses its original material law without that excavation-specific cutoff.

For a shorter experiment, repeat `--case` as needed:

```sh
python3 verify/issue020/run_small.py BINARY NEW_OUTPUT \
  --case newton-ramp --case newton-hold
```

Optional `relaxation-ramp-2000` and `relaxation-hold-2000` profiles permit a budget
study under the same wall bound. Increase `--timeout` explicitly if needed.
The initial development probe with six native attempts and 2,000 steps exhausted
its 60-second bounds; its files remain retained. The default suite limits both
pseudo-steps and retries to provide fast feedback.

To compare the private issue-021 safeguard, supply its generated private binary
and add `--actual-correction`. The runner rejects binaries lacking that candidate
and rejects accepted corrections above the printed bound when it is requested.
Ordinary installed binaries do not acquire the candidate through this runner.

Probe the existing optional residual line search explicitly with Newton cases:

```sh
python3 verify/issue020/run_small.py BINARY NEW_OUTPUT --line-search \
  --case newton-hold --case newton-ramp --case elastic-newton-control
```

The last case uses the unloading fixture with increased cohesion to remain
elastic and ordinary Newton stepping. Its exact stress/displacement and zero
plastic state must pass. The runner rejects unsupported binaries and relaxation
profiles for this probe, and records backtracking counts and minimum logged
step lengths. On both tested targets, line search still accepts no crop
increment; master changes from a completed baseline ramp to a convergence stop.
The elastic Newton control passes on both. This is a diagnostic comparison,
not qualification to enable line search by default. See the
line-search receipt (`issues/evidence/020-small-linesearch.json`).

To inspect inputs without solving:

```sh
python3 verify/issue020/small_reproducer.py NEW_INPUT_DIRECTORY
```

`results.json` records native exits, wall times, environment settings, input and
artifact hashes, complete accepted-field checks and relaxation attempt histories.
Accepted STA rows must match final CVG iterations. Every accepted state requires
all original-node U values and all 27 S/PEEQ point values per element, with finite
fields and nondecreasing PEEQ. Relaxation acceptances must have native equilibrium
evidence. Native exit 201 remains a convergence stop; a timeout, crash, invalid
input or missing output is an invalid experiment. **Runner exit 0 means the
diagnostic checks were consistent; inspect each native outcome to see whether
that solve converged.** The report never declares original-model acceptance.

On both targets the held-load Newton case fails. On 2.21 the ramp also fails;
master completes the ramp, and its baseline includes oversized accepted
corrections. The private safeguard removes these oversized corrections while
the held-load failure persists. Short relaxation cases exhaust their budgets
and cut back; the elastic control passes on both targets. The 2.21 ramp and hold
show the same largest printed XY residual near (-102.6, -19.4), about 5 MN, at
an interior node rather than a cut node. Reproduce that inspection with:

```sh
python3 verify/issue020/residual_where.py RUN/newton-hold/job.inp \
  RUN/newton-hold/job.frd 5
```

The crop has artificial clamped cut boundaries. A failed held-load solve does
not prove that no equilibrium exists, and this fixture does not establish the
mechanism at the large run's later 80% trial or the capacity of the original
cavity. Its role is a reproducible, bounded diagnostic of the earlier convergence
obstruction. Keep original-model validation as a separate acceptance step.

Receipt: 020-small-reproducer.json.

For raw Newton captures from `verify/newton_snapshot.py`, audit one-sided
changes along the native corrections in a fresh process:

```sh
python3 verify/newton_direction.py SNAPSHOT_1 SNAPSHOT_2 \
  --library NATIVE_POINT_LIBRARY.so --cutoff-ratio .2840254 --output NEW_REPORT.json
```

Build the capture binary from a separate built 2.21 source tree:

```sh
python3 verify/newton_snapshot.py SOURCE NEW_CAPTURE_BUILD --spooles SPOOLES \
  --step 1 --increment 1 --attempt 1 --first 1 --last 4
```

Run its `ccx-snapshot` against the generated `newton-hold.inp`, with explicit
single-thread settings, the cutoff ratio above, and `CCX_DIAG_DIR` pointing to
an empty capture directory. Exit 86 after the fourth snapshot is intentional.
The [material-point helper](../material_point.py) builds the matching native
point library from the same source. Use the existing
`tests/data/newton_snapshot.inp` as an elastic capture control.

The directional audit independently assembles the captured matrix and replays
base stress/state before measuring finite corrections. It reports both the
captured action and the tangent evaluated on the perturbed branch. At an exact
corner these can differ without proving a wrong generalized tangent. Later
held-state matrices agree for small perturbations, while full steps can increase
squared residual by hundreds or thousands. The elastic control follows the
analytic linear curve. External force is reconstructed from captured stress/RHS;
input loading is not independently verified by this tool. Trials use frozen
geometry/history and cannot establish native equilibrium or original capacity.
See directional evidence (`issues/evidence/020-small-held-direction.json`).

Generate a diagnostic starting correction with fixed-history flow continuation:

```sh
python3 verify/issue020/flow_seed.py INITIAL_SNAPSHOT --input HELD_JOB.inp \
  --library NATIVE_POINT_LIBRARY.so --cutoff-ratio .2840254 --output NEW_SEED
```

This CLI requires the exact compact held-load input and its first snapshot.
Starting from zero correction, it solves temporary dilation angles from 30° back
to the original 15°. Every material evaluation uses the same accepted history;
intermediate plastic states are discarded. Only a root with the exact original
constants restored can produce `seed.bin`. The final residual must be below
.01 N, both yield inequalities must pass, and PEEQ cannot decrease. Global
defaults bound the search to 90 seconds and 1,500 evaluations. Failure emits no
seed. `--start-dilation 15` provides the direct-solve control, which stalls on
this fixture despite backtracking.

Validate the seed using the separately built private
[actual-correction safeguard](../issue021/README.md):

```sh
python3 verify/issue020/validate_seed.py --source PRIVATE_2_21_SOURCE \
  --spooles SPOOLES --output NEW_NATIVE_CHECK --seed NEW_SEED \
  --input HELD_JOB.inp --snapshot INITIAL_SNAPSHOT
```

This copies the private archive and substitutes only the first Newton correction
in a separate executable. The original material, input and convergence checks
remain in force. Each native run has a 60-second default wall bound. On the
recorded 2.21 case, seed generation takes 2.1 seconds and the seeded native solve
completes in two iterations, about .82 seconds. All 29,160 stress, 4,860 PEEQ and
1,869 displacement components match the offline root within printed precision
and stated numerical floors. Disabled and original controls both fail, with
byte-identical STA/CVG histories. Native PEEQ is the first state entry; the
remaining six are plastic-strain tensor components.

This establishes an equilibrium for the held-load crop and a useful initial
guess, not a qualified production algorithm, an original-model release path, master
qualification, stable equilibrium or original-cavity capacity. The input's
artificial cut supports and captured initial-state limitations still apply.
Receipt: flow seed evidence (`issues/evidence/020-small-flow-seed.json`).

Add `--include-ramp` to the native validator to test the same initial guess on
the generated continuing-release profile as well. The recorded seeded 2.21 run
completes the crop's release step in 13 increments, with no accepted correction
above 1%, complete finite S/PEEQ/U frames and nondecreasing PEEQ. The unmodified
binary still fails that ramp without an accepted increment. This qualifies a
small diagnostic path under native convergence criteria; force-scale adequacy,
original geometry/capacity, master and production integration remain open.

## Captured-state seed binding

The private `bound_seed.h` helpers support follow-up native seed diagnostics.
They compare captured files byte for byte and load a correction only after
checking its exact size and every value for finiteness. A failed read leaves
the live correction untouched. Compiled negative controls cover missing,
truncated, extended and changed captures and malformed seeds. These helpers
alone establish neither native continuation nor original-model acceptance.

The subsequent original-size private experiment pauses the native process at a
fresh capture while bounded continuation finds a seed. It resumes only after
all 24 capture files match, then stops after accepting step 2 increment 13 at
release .565 with the actual-correction safeguard enabled. Complete raw fields
match the original-law root; earlier history stays byte-identical. This is one
increment under a 900-second bound, not a full run or an installed feature.
The receipt (`issues/evidence/020-fresh-native-flow-seed.json`) includes
the exact experiment source and the rejected different-history replay.
