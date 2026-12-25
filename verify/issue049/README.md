# Reduced models for case A's Newton failure (#49, for #20)

With patch 0031 (late divergence check, local force check), full case A stalls at release .529. The existing
crop below reproduces exact Newton cycling, but **does not reproduce the dominant non-periodic wandering**
in full case A. Issue #49 is open again; this crop is a partial reproducer, not the completed deliverable.

**Model:** `tests/data/issue049-w600-d150.inp.gz`, cropped from the case A deck (SHA256 `2be4bf3c…`) by
`verify/issue020/crop_deck.py SOURCE OUT -600 600 -150 1`. It keeps the whole roof, x ±600 m and depth 150 m.
It has 1,260 CPE8 elements and 7,770 equations, with the 162 cut-edge nodes clamped. Material, initial stress,
loads and load path are unchanged.

| | full case A | crop |
|---|---|---|
| failed attempts in step 2 | 7 | 8 |
| iterations in failed attempts | 503 of 602 | 558 of 675 |
| exact residual cycles | period 4 in 1 of 7 failed attempts; the other 6 do not repeat | periods 3–5, in all 8 failed attempts |
| outcome | stuck at .529 at 30 min | recovers after a 64-fold cutback near .758, release 1 in 263 s |

The missing reproducer must retain the same material, initial stress, loads and load path, show the
non-periodic failure with the 0031 solver, and establish that a balanced, nonsingular state still exists.
The current crop recovers and its native run exceeds the two-minute target. Its ten-second frozen replay
is useful for cycling diagnostics but does not establish those missing acceptance criteria.

At the crop's first cycling increment (release .7564 → .7670):
- The Python frozen-state model replays the native residual to 3e-12 and the matrix to 4e-14. Plain Newton cycles
  with period 5, the same as native.
- From the accepted displacement instead of CalculiX's extrapolated first iterate, plain Newton converges in 9
  iterations. The cycle depends on where Newton starts.
- Following the incremental path (each converged substep accepted), a balanced state exists at the target. Its
  smallest singular value is 99.9% of the elastic one, so this is not a collapse. This corrects the earlier
  84% comparison, which used twice the correct elastic shear stiffness. The corrected plain-Newton
  continuation reaches the target in nine substeps.

## Use

```sh
gunzip -c tests/data/issue049-w600-d150.inp.gz > RUN/job.inp
# native (8 threads, ~4.5 min); then summarise failed attempts and cycles
env -i PATH=$PATH OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=1 \
    CCX_MC_TCUT_RATIO=0.2840254 ccx-2.21-patched -i job
python3 verify/issue049/cvg_summary.py RUN
```

The fast loop is the captured increment in the Python model. Capture it once, in about 4 minutes:

```sh
python3 verify/newton_snapshot.py PATCHED_2.21/src CAPBIN --spooles SPOOLES \
    --step 2 --increment 22 --attempt 1 --first 1 --last 1
CCX_DIAG_DIR=RUN/snapshots CCX_MC_TCUT_RATIO=0.2840254 CAPBIN/ccx-snapshot -i job   # exit 86
python3 verify/issue049/check_root.py RUN/snapshots/s2-i22-a1-n1 RUN/job.inp OUT.json --only-full  # 10 s: cycle
python3 verify/issue049/check_root.py SNAP RUN/job.inp OUT.json --only-full --from-accepted        # converges
python3 verify/issue049/check_root.py SNAP RUN/job.inp OUT.json --skip-full --accept               # balanced state + stiffness
```

The capture must come from the same solver as the run, and its `.sta` must match the plain run through
increment 21. The capture binary saves `vini.bin`, the accepted displacement; `vold` at iteration 1 is CalculiX's
extrapolated first iterate.

A restart deck from the captured state (`accepted_stress.py`, then `verify/issue020/capture_deck.py`) does **not**
reproduce the failure. It completes the release in 17 s, because it starts Newton from the accepted displacement.
CalculiX ignores an initial velocity in a static step, so the extrapolated start can't be restored that way.

Receipt: `issues/evidence/049-reduced-model.json`.
The corrected stiffness comparison and pointwise tangent audit are recorded in
`issues/evidence/049-shear-convention-correction.json`. Material inputs use tensor shear strain; returned
tangents and stiffness assembly use engineering shear strain. The pointwise audit now converts between
these conventions. It identifies three mismatching integration points, rather than the 33,621 reported
by the old script; the global directional test and its unloading-kink conclusion are unchanged.

## Fast non-periodic partial reproducer

`tests/data/issue049-w500-d100.inp.gz` keeps x ±500 m and depth 100 m: 853 CPE8 elements,
2,794 nodes, 166 clamped cut nodes, and 5,256 equations. It is byte-for-byte reproducible from the
original case-A input using `crop_deck.py SOURCE OUT -500 500 -100 1`; only the region changes.

The normal 0031 build completes its native run in 49 s (8 assembly threads, one equation-solver thread).
Increment 21, attempt 1 fails after 61 iterations at release .915 → .965, without an exact repeat in
the printed residual/correction pairs. The run then recovers and reaches release 1. **This still misses
the terminal cutback-failure requirement of #49.**

Capturing that attempt's first iterate takes 16 s. The frozen replay matches native residual and tangent
to 5.3e-13 and 1.94e-14 relative error. Plain Newton wanders for 80 iterations in 6 s without an exact
scalar residual period; after large overshoots it approaches a drifting two-cycle. Starting instead from
the accepted displacement converges in 9 iterations at the same load with the same frozen history.
This is a control, not a global solver fix: disabling prediction previously made the larger crop worse.

An independent incremental path reaches the target in four accepted substeps, with residual 3.87e-6 N
and smallest tangent singular value 99.95% of elastic. Its plastic history is not asserted identical to
the single-increment root. Fixed-history continuation from both starting points hit its stated limits;
neither timed-out diagnostic supplies a root or stiffness result.

```sh
gunzip -c tests/data/issue049-w500-d100.inp.gz > RUN/job.inp
python3 verify/issue020/crop_deck.py CASE_A.inp REBUILT.inp -500 500 -100 1
cmp RUN/job.inp REBUILT.inp
# Run from RUN, with the normal patched binary; apply a 120 s hard limit.
env -i PATH="$PATH" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=1 \
    CCX_MC_TCUT_RATIO=.2840254 timeout -k 5 120 ccx-2.21-patched-mt -i job
```

Build the capture binary as above, selecting `--increment 21` instead of 22, then run it in a separate
directory containing the same `job.inp`. For a source archive built with `--mt`, the snapshot link also
needs `--libraries 'ABS_SPOOLES/MT/src/spoolesMT.a ABS_SPOOLES/spooles.a -larpack -llapack -lblas'`.
Set `OMP_NUM_THREADS=8`, `OPENBLAS_NUM_THREADS=1`, `CCX_NPROC_EQUATION_SOLVER=1`,
`CCX_MC_TCUT_RATIO=.2840254`, and `CCX_DIAG_DIR` to the absolute capture directory. Its exit 86 is
intentional. The `.sta` must match the native run through increment 20.

```sh
python3 verify/issue049/check_root.py SNAP RUN/job.inp wander.json --only-full --maxit 80
python3 verify/issue049/check_root.py SNAP RUN/job.inp accepted.json --only-full --from-accepted
python3 verify/issue049/check_root.py SNAP RUN/job.inp substeps.json --skip-full --accept
```

Receipt, input/binary hashes, traces, and limits: `issues/evidence/049-w500-nonperiodic-partial.json`.
Two nearby region controls also recover: x ±500/depth 125 has no failed attempts (32 s), and
x ±550/depth 100 has one failed attempt (50 s). Both used four assembly threads and a 120 s hard limit.
Neither qualifies as the terminal-failure reproducer.

## Moderate crops for development

A moderately reduced model was also built: a 15-minute turnaround would be useful even if it
misses #49's two-minute target. `crop_sensitivity.py` screens candidate boundaries using the saved full
case-A tangent and Newton correction at release .530625, without running the original simulation.
It clamps removed and cut-node **corrections** to zero and measures the resulting correction change
in a cavity core (x ±450 m, depth 400 m, 1,769 elements).

| retained half-width / depth, m | elements | fraction of full mesh | core displacement correction change | core strain correction change |
|---|---:|---:|---:|---:|
| 1,200 / 600 | 3,327 | 47.8% | 3.80% | 3.33% |
| 2,000 / 1,000 | 3,624 | 52.1% | 2.08% | 1.72% |
| 3,000 / 2,000 | 3,901 | 56.1% | 1.00% | 0.72% |
| 4,000 / 3,000 | 4,201 | 60.4% | 0.58% | 0.36% |
| 6,000 / 4,000 | 4,800 | 69.0% | 0.37% | 0.16% |

Errors are maximum differences divided by the full correction's core maximum, separately for
displacement and engineering strain. All removed elements have accepted PEEQ ≤1e-12 at this snapshot.
Retaining the full domain is a positive control: the independently solved correction matches native
to 3.74e-13 in core displacement and 7.20e-14 in core strain. Three analytic controls cover the method.

```sh
OPENBLAS_NUM_THREADS=1 python3 verify/issue049/crop_sensitivity.py SNAP CASE_A.inp sensitivity.json \
    --crop -8000 8000 -8500 1 --crop -2000 2000 -1000 1 --crop -4000 4000 -3000 1
```

This screen measures **one linear correction**, not the nonlinear load path or native runtime.
The full accepted displacement on the proposed ±4,000/depth3,000 cut boundary reaches 5.53 mm;
a fresh cropped deck instead fixes it to zero. Elastic far-field material can still affect cavity
response through its stiffness. Native comparisons at matching load increments are therefore needed.
Receipt: `issues/evidence/049-moderate-crop-sensitivity.json`.

The ±4,000/depth3,000 native crop is committed as `tests/data/issue049-w4000-d3000.inp.gz`.
A normal 0031 MT screen (eight assembly and solver threads) took 271 s for 200 release iterations,
including its unfinished attempt. It reproduced a 65-iteration failed attempt at .565 → .615 with
no exact printed residual/correction period, then recovered by cutback and reached .6275. The
declared 200-iteration work limit stopped it; it neither completed nor exhausted native cutbacks.
The other hard limits were 900 s or two failed attempts, whichever came first.

At matching release .415, the core stress difference from the ended full-model baseline is 448 kPa:
1.89% of its maximum stress, but **24.46% of cohesion**. Maximum PEEQ difference is 3.80e-5, or
5.25% of the baseline maximum. Thus this is an approximate development control, not an equivalent
full-case replacement. That work-limited screen left complete-run runtime unmeasured.
An improved boundary treatment or a frozen-state crop can preserve more of the far-field response.
Native limits, traces and matched-load field measurements are in
`issues/evidence/049-moderate-crop-native-screen.json`.

`check_moderate_equilibrium.py` independently integrates this crop's printed stresses and input
loads. It reuses the saved full-mesh geometry, with zero stress contribution from removed elements,
and checks retained free equations excluding the clamped cut nodes. Original full-model loads on
these interior equations are unchanged by cropping. The input must match the committed moderate
crop exactly. This checks force imbalance, not equivalence to full case A.

```sh
OPENBLAS_NUM_THREADS=1 python3 verify/issue049/check_moderate_equilibrium.py RUN crop-balance.json
```

For the ended 200-iteration screen, the three printed states have maximum residuals 1.07 kN,
1.03 kN and 11.55 kN. The last is 0.116% of cohesion using the smallest corner-edge length as a
force-to-traction scale. This diagnostic scale does not replace the solver's acceptance criteria.
The independent original-load positive control matches its native capture within 0.000199 N.
Receipt: `issues/evidence/049-moderate-crop-equilibrium-control.json`.

The subsequent user-requested run used **only a 900 s wall limit**, without iteration-count or
failed-attempt stops. It completed full release normally in **560.74 s (9 min 21 s)**, with 425
release Newton iterations, 44 accepted increments and two failed attempts (65 and 70 iterations).
Neither failed attempt has an exact printed residual/correction period. The previous screen's
completed `.sta` prefix is reproduced exactly.

**This crop does not reproduce the original full-model persistent stall.** It recovers from its
wandering, whereas original full A with default 0031 timed out at release .529062 after 30 minutes.
Its completion therefore does not establish test equivalence for that stall. A larger region,
a boundary retaining the exterior's elastic response, or a frozen-state crop may preserve more
of the failure. No solver fix or release qualification follows from the crop completing.

Independent force reconstruction covers nine complete printed stress states (113,427 points each),
with largest force imbalance 11.55 kN at release .59 and 0.983 kN at full release. These measurements
retain the original acceptance criteria and do not assert equality of the full and cropped paths.
The full run, status, work trace and force audit are recorded in
`issues/evidence/049-moderate-crop-15min.json`. Earlier screening receipts remain unchanged.

## Recorded full-A versus cropped-A plots

`plot_full_vs_crop.py` reads the ended runs without launching a solver. Outputs are under
`issues/evidence/049-full-vs-crop/`, as PNG and PDF:

- Mesh, release progress and raw residual force (`issues/evidence/049-full-vs-crop/overview.png`)
- Displacement, stress and plastic strain at the same release .415 (`issues/evidence/049-full-vs-crop/matched-fields.png`)
- Locations of the largest residual forces (`issues/evidence/049-full-vs-crop/residual-locations.png`)

```sh
MPLCONFIGDIR=/tmp/ccx-caseA-matplotlib OPENBLAS_NUM_THREADS=1 \
    python3 verify/issue049/plot_full_vs_crop.py
```

Plotting requires Matplotlib. Field panels use the same 5,739 original core nodes and 47,763 Gauss
points, with no interpolation in load. Maximum nodal component displacement difference is 5.63 mm;
stress and PEEQ pointwise differences match the earlier receipt. Three parser controls reject
incomplete fields, missing load frames, and inconsistent native-log/CVG iteration keys.

All 621 full-A and 414 cropped-A logged global residual maxima above 1 N lie in the cavity core.
The largest logged maximum located outside that core is 0.000299 N (full) or 0.000135 N (crop).
These logs contain only the global maximum for each iteration; they do not map every far-field
residual while a larger cavity residual exists. There are 630 full-A log records: 602 iterations
in completed attempts plus 28 in the unfinished attempt. The crop has 425 complete records.

The runs differ in thread counts as well as boundaries: full assembly/solver 4/1, crop 8/8.
The separate full-MT cycle-cutback candidate also stalled, but it changed the algorithm and is
not a default-MT control. These comparisons do not isolate far-field mechanics, conditioning
or floating-point error as the cause. Source hashes and numerical measurements are in
`issues/evidence/049-full-vs-crop/measurements.json`.

## Fix tests on the 1,260-element cycling model (#20)

Results are in `issues/evidence/020-reduced-model-fix-tests.json`; the scripts are `step_controls.py` and
`direction_check.py`.
- Starting Newton from the accepted displacement (experiment switch `CCX_MC_NO_PREDICTION=1`) is worse: the crop
  fails at release .9675.
- No step-length control converges the captured increment: fixed relaxation, damping on a residual rise, step
  caps, cycle-triggered damping, or Armijo with or without the elastic tangent at barely-yielding points.
- Armijo stalls at a kink. All of the tangent/residual mismatch comes from 3 points of one element that sit on
  the yield boundary (plastic increment 7e-15) and unload elastically along the Newton direction.
- Cutting back as soon as the residual repeats exactly (`issues/evidence/020-cycle-cutback-candidate.diff`,
  `checkconvergence.c`) makes the crop finish in 97 s instead of 263 s. It uses 282 iterations instead of 675,
  and failed attempts use 133 instead of 558.
- On full case A the same candidate still stalls at release .529258 at its 30-minute limit. It fires once,
  while later attempts wander without exact repeats. This candidate is not a fix for the dominant failure
  and was not integrated into 0031. See `issues/evidence/020-caseA-cycle-cutback-mt.json` and #20 comment 306.

## Cause of the full case A stall, and patch 0033 (2026-12-23)

- `stall_cause.py` replays the captured full-model increment 15 with only psi or a viscous weight changed.
  Psi 15 degrees fails; 30, 45 and 68.7 converge in 7-9 iterations; psi 15 with 1% viscous weight converges in 9.
  Yielding points have lost ellipticity at psi 15, 30 and 45, most severely at 15, so that alone does not predict failure.
  Receipt: `issues/evidence/049-stall-cause.json`.
- Held at constant load, the viscous overstress decays, and plain Newton without viscosity then converges at every
  release tried from .5306 to .6291. At .5306 the roof first slips 7.6 mm (`issues/evidence/049-hold-then-inviscid.txt`).
- Native full case A with `CCX_MC_VISCOSITY` and a hold step (`add_hold_step.py`) completes full release for relaxation
  times 1e-3, 1e-4 and 1e-5. `check_hold_state.py` audits the final states against the original material.
  Receipt: `issues/evidence/049-caseA-viscous-full-release.json`.
- **The final states agree in amount of movement, not in direction in the central roof.** Peak displacements are
  206-222 mm. Over the 6,921 nodes moving more than 50 mm, the median difference is 1-3 %. The largest vector
  differences (57-84 mm) are at a few nodes in the roof over the middle of the opening (|x| < 170 m, top 50 m). There
  the movement is about the same size but splits differently between vertical and sideways, and this split does not
  converge as the viscosity falls (`issues/evidence/049-caseA-displacement-differences.txt`). On w500_d100, which has no persistent
  stall, they do converge to the result without viscosity: 1.5, .93, .86, .11 mm of 20 mm for relaxation times
  1e-3 to 1e-6 (`issues/evidence/049-w500-viscosity-sensitivity.json`).
