# Static actual-correction candidate

`actual_correction.py` generates a private convergence-policy experiment. It
adds a gate to the existing native static acceptance decision: the actual
mechanical correction must satisfy `cam[0] <= c2[0]*uam[0]`, using the existing
native tolerance and increment scale. Nonfinite or negative inputs fail closed.
The gate can reject acceptance and cannot grant it. Force normalization and
residual checks retain the native policy. Thermal-only and dynamic analyses
retain their original acceptance decisions.

```sh
python3 verify/issue021/actual_correction.py replay PATCHED_SRC NEW_REPORT.json --sanitize
python3 verify/issue021/actual_correction.py generate \
  PATCHED_SRC/checkconvergence.c NEW_CANDIDATE.c
```

Generation requires a new output file. Compile the generated file only in an
isolated private source copy, using the original build flags and libraries.
Activate the candidate there with `CCX_REQUIRE_ACTUAL_CORRECTION=1`. With the
variable absent, the added gate is disabled. Running the generator does not change an installed solver. The scoped variant
became candidate patch 0028, retired on 2026-12-23 with the residual-arc build
(0031 accepts well-balanced states without it); the general unscoped policy was
never promoted. The default build remains unchanged. See the
[native continuation build](../issue020/RESIDUAL_ARC.md).

The replay compiles the actual native convergence function with the target's
own header/control defaults. It compares the original function, disabled
candidate and enabled candidate in 11 scenarios, including the recorded case-A
5.91% correction, residual/absolute-correction shortcuts, positive controls and
thermal/dynamic scope. Sanitizers check the compiled replays. These are decision
controls; they do not establish whole-model equilibrium or convergence.

`accepted_history.audit(CVG_TEXT, STA_TEXT)` joins each accepted STA state to
its exact final CVG iteration. It rejects missing/repeated/nonfinal matches and
nonfinite or malformed numeric rows, excludes failed attempts, and reports
corrections exceeding a requested percentage at native printed precision.
Empty histories require explicit diagnostic `allow_empty=True`; they do not
become successful solves. The report always leaves full-release acceptance
false, because native status and physical field assessment are separate.

The private safeguard remains experimental. A defensible force scale, broader
procedure/regression qualification and original-model acceptance are still
required. See issue 021.

The broad static candidate has now been tested on the full native suites. It
adds five unexpected convergence stops on 2.21 and six on master, in unrelated
acoustic, contact and plasticity examples. It is not qualified as a general
static acceptance policy. A private overlay limits the same strict correction
bound to models with an active native Mohr–Coulomb material assignment:

```sh
python3 verify/issue021/actual_correction.py generate-scoped PATCHED_SRC NEW_OVERLAY
```

This examines active continuum elements and every material layer using native
code `nelcon == -53`. Material names and state counts are not substitutes for
that code. Unused MC cards, inactive elements and unrelated materials retain
their native acceptance policy. Invalid active material metadata fails closed.
Thermal-only and dynamic decisions remain unchanged.

Master already supplies `nelcon` to its convergence function. The 2.21 overlay
also changes the prototype and both native callers, including electromagnetics.
Compile all generated C files against the generated header in a separate
archive copy; replacing only checkconvergence.o on 2.21 is invalid. This remains
an opt-in private build using `CCX_REQUIRE_ACTUAL_CORRECTION=1`.

All eleven exposed compatibility failures now complete in fresh bounded native
runs. The master crop still rejects oversized accepted corrections, so material
scoping does not silently disable the MC safeguard. Full scoped native suites
completed with no comparison failures on both targets (593 patched plus 593
stock invocations on 2.21; 642 plus 642 on master). That first scoped candidate
nevertheless fails a newly added MC held-load control, so these suite passes
alone do not qualify the policy.
Receipt: active-material scope (`issues/evidence/021-active-material-scope.json`).

## Near-zero held increments

The scoped generator now permits a numerical floor only when **both** actual
correction and instantaneous force residual are at machine-roundoff scale:

```
cam <= 64 * DBL_EPSILON * max(active MC corner extent, current displacement)
ram <= 64 * DBL_EPSILON * qa
```

This is an alternative to the relative correction bound, after native acceptance
and alongside all original force checks. `qa` is the instantaneous native force
scale; the history-dependent `qam` cannot enlarge this exception. Connected
corner spans exclude unused node slots and are invariant under a translation
of the coordinates. Unknown MC element layouts disable the numerical exception
for the model. Invalid active material layers, node IDs and nonfinite geometry
fail closed. Each use logs the accepted-state key and both unrounded bounds.
This remains an opt-in private experiment, with no distributed patch change.

The counterexample is a unit elastic MC cube, initially at shear stress 1.2,
unloaded to .5, then held for a second step. Its exact displacement is -.00175
and all plastic states vanish. A relative-only check rejects a correction of
1.39e-19 against a 2.78e-21 bound. The new candidate completes the hold with
complete checkpoint stress/state/displacement matching the exact solution and
independent force balance at roundoff. Native controls cover cube lengths
.001, 1 and 1000, with unloading and already-balanced states; compiled criterion
controls additionally cover 1e-9 and 1e9. Smaller native cubes hit the upstream
fixed Jacobian threshold and are not counted as passing tests.

```sh
python3 verify/issue021/check_elastic_hold.py OLD_STRICT_BINARY NEW_BINARY NEW_OUTPUT
```

The checker binds any above-relative-bound accepted row to its exact numerical
certificate; it does not waive the ordinary accepted-history flags. All 36
old/new/disabled native controls pass their expected outcomes across both
targets. The hardened candidate also passes both full upstream suites and stock
comparisons with expected native exits: 593 patched plus 593 stock invocations
on 2.21, and 642 plus 642 on master. The separate strict component comparison
of ordinary `mohr2` still flags SZZ on both targets (.001 difference on scale
539.05). Its DAT is empty; this flag comes from ten assessed FRD components.
Printed precision and physical acceptance remain separate questions; no bound
is relaxed and the private policy is not promoted to a distributed default.
Receipt: roundoff controls (`issues/evidence/021-correction-roundoff.json`).
