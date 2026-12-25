# Original-law residual continuation

**Retired 2026-12-23.** Patches 0028–0029 moved to `patches/<target>/retired/`; the `--residual-arc` build option is removed. Patch 0033 crosses the full case A stall. The text below is the historical record.

The native candidate is available through the ordinary repository build:

```sh
sh scripts/build.sh 2.21 --residual-arc
# Or: sh scripts/build.sh master --residual-arc
CCX_MC_RESIDUAL_ARC=1 CCX_REQUIRE_ACTUAL_CORRECTION=1 \
  _install/bin/ccx-2.21-patched-residual-arc -i job
```

This selects candidate patches 0028 (the scoped actual-correction safeguard)
and 0029 (native continuation), in a separate `patched-residual-arc` tree.
The option cannot be combined with `--mt` or `--forecast`. Default binaries
retain their existing behavior. Runtime activation requires both variables;
unsupported model/procedure combinations fail explicitly. Full experimental
release qualification remains required.

The associated bounded offline diagnostic uses the pinned 180-element held-load
crop. It keeps the original sharp yield surface, 15-degree dilation, tension
cutoff and accepted material history throughout. Neither the offline root nor the compact native checks qualify the original
large models.

The input nodal forces and gravity are assembled independently using Q8 shape
functions, density and constant input amplitudes. They must agree with the
captured force reconstruction at 1e-10 relative before solving. The subsequent
residual uses those independently assembled loads.

Let `r(u)` be that residual and `r0 = r(0)`. Temporary problems solve
`r(u) - (1-lambda)*r0 = 0`. At lambda zero the initial state is balanced by
construction; at lambda one the artificial force is exactly absent. An initial
small force fraction supplies a smooth starting tangent. Pseudo-arclength
then follows the solution curve through turning points in lambda. Each Newton
corrector solves a bordered system with an elastic-energy arc metric.

The frozen crop has turns in this artificial-force path: increasing lambda
alone stalls, while the arc path can first reverse lambda and then reach one.
These are virtual iteration states. They never commit plastic history or
represent accepted excavation increments. Only an original-force root with
peak residual below .01 N can emit a correction. This fixed SI bound belongs
only to the pinned diagnostic, not a proposed general force-normalization rule.

Generate a root in a fresh process and new directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 5 90 \
  python3 verify/issue020/residual_arc.py INITIAL_SNAPSHOT \
  --input COMPACT_HELD.inp --library NATIVE_POINT.so \
  --cutoff-ratio .2840254 --output NEW_ROOT --timeout 60
```

The outer timeout is the hard process bound; the internal time/evaluation
checks run between material calls. The default evaluation budget is 4,000.
Exhausted time/work, partial virtual paths, invalid material responses or a
changed accepted history cannot produce a root. The exact input and initial
snapshot fingerprints are pinned. Raw inputs, captures and libraries remain
untouched. Results retain all attempted virtual stages and source hashes.

`root.npz`/`seed.bin` use the existing diagnostic seed format, so
`validate_seed.py` can independently check a private 2.21 native solve using
the original input and actual-correction safeguard. That injection establishes
only native acceptance of this diagnostic root. This checks a precomputed correction, separately from the native controller
below. Further compact paths and original-model qualification remain open.


The native candidate adds `mc_native_arc.h` and driver hooks through the
explicit build option above. `native_arc.py` can also generate an isolated
overlay from a source tree containing the actual-correction safeguard. Enable it with `CCX_MC_RESIDUAL_ARC=1` and
`CCX_REQUIRE_ACTUAL_CORRECTION=1`. It evaluates native forces/materials, solves
with native SPOOLES, and requires no seed or Python callback.

Its scope is at most 2,000 free equations, serial SPOOLES, static small-strain
sharp perfectly plastic MC, one material, supported solid/plane-expanded
elements, and nodal/dead-gravity loads. Unsupported combinations fail explicitly.
The continuation uses a positive initial-stiffness diagonal metric, balanced by
native Newton compliance. A Schur solve reuses one factorization for two right
hand sides; the full bordered solve remains available at singular tangents.
During arc continuation, eight unsuccessful line-search trials reduce the arc
length. Warm-up and final correction retain 24 trials. Accepted material
history and constants are checked throughout. Virtual states
bypass increment acceptance; only a fraction-one true-force root proceeds to
the native actual-correction check. The 4,000-evaluation default and
180-second increment limit persist across cutbacks. The external process
bound should allow cleanup after that limit.

Native qualification on the held crop: 426 Python tests pass (two skips),
including compiled folded-path, singular-matrix fallback, sparse-storage,
unit-scaling, mutation, elapsed/work bounds and acceptance-guard controls.
Both 2.21 and master pass the native elastic closed-form control and accept
one held-load excavation state in 159/120 seconds. Their artificial forces
are removed before acceptance, and every printed U/S/PEEQ value matches the
independent offline root at the existing native printed-field tolerances.
The disabled 2.21 candidate retains byte-identical STA/CVG histories versus
the unmodified hardened solver. Initial 120-second attempts timed out without
acceptance; the current bounded native checks use 180 seconds per increment.

The bounded ramp checks retain 20/29 verified accepted states; all 60 U/S/PEEQ
comparisons at the first 20 matched increments pass the existing field bound.
Neither 185-second ramp attempt completes the full step.

This remains an experimental candidate for further qualification. It does not
resolve the full excavation continuation issue or establish release readiness.
See `issues/evidence/020-native-residual-arc.json` for build hashes and results.

For independent overlay reproduction, build and run from a complete isolated
actual-correction source directory
(containing its matching executable, archive, main object and headers):

```sh
python3 verify/issue020/native_arc.py HARDENED_SOURCE NEW_OVERLAY \
  --build 2.21 --spooles SERIAL_SPOOLES_DIRECTORY
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 verify/issue020/run_small.py NEW_OVERLAY/build/ccx_2.21 NEW_RESULTS \
  --native-arc --case elastic-native-arc-control --case newton-hold --timeout 185
```

For master, use `--build master` and `NEW_OVERLAY/build/CalculiX`.
`build.json` records input, overlay, controller and executable hashes and the
exact compile/link commands. The source directory and its archives are retained.


Compare the native ramp runs on the same accepted load grid:

```sh
python3 verify/issue020/compare_native_arc.py FIRST_RUN/newton-ramp \
  SECOND_RUN/newton-ramp NEW_COMPARISON.json
```

This requires both native steps to finish successfully, verifies the exact
pinned input and saved field hashes, audits every accepted state, and compares
U/S/PEEQ at identical increment times. The tolerance remains
1e-12 + 1e-6 of each reference field maximum. An explicit `--allow-prefix`
permits a recorded wall-time stop, but reports `both_complete: false` and
cannot qualify the full ramp. Its default rejects the incomplete 2.21 run.

Both native targets complete all 68 compact ramp increments: 2.21 in
365.54 s (390-second case bound), master in 330.23 s (360-second bound).
All 204 U/S/PEEQ comparisons on the identical increment grid pass, with complete
finite output and no above-limit corrections. The earlier six-minute 2.21
attempt reached 67 increments; that timer stop is retained in the receipt.
Both disabled candidates retain byte-identical STA/CVG histories versus their
unmodified hardened binaries. These timings do not change the native
180-second per-increment limit or qualify the original large models.


The normal build option has fresh native elastic/held controls on both targets;
the held runs complete in 149/111 seconds with the same printed U/S/PEEQ roots.
Disabled convergence histories match the earlier hardened baselines exactly.
Build source identity and installed-binary hashes are recorded in
`issues/evidence/020-native-residual-arc-build-integration.json`. All 429 Python
tests run without failures, two skipped. Original-model/full release gates
remain open.
