# Preparing a release

Current release: **0.1.1** (2026-12-25). The default series is 0001–0021, 0023–0026
and 0031–0034 (master omits the 2.21-only 0011). `--forecast` adds 0022.
`--mt` adds candidates 0027 and 0030. Candidates 0028–0029 (residual arc) are
retired and are not part of any release build.
Do not substitute an experimental binary for the ordinary release build
without recording and qualifying that configuration.

**A release requires full qualification of the default and experimental
builds.** Every step below must pass on the commit to be tagged, in each build
configuration and on both targets. Do not tag a development preview to bypass
this.

**Multithreaded differences.** The strict tolerance is 1e-12 + 1e-6 of the
reference maximum; the components of one vector or tensor share the largest of
them, so a structurally zero component is not judged against its own roundoff.
A difference from the serial solver beyond the strict tolerance is acceptable
only if
- serial solvers that differ only in elimination order show at least a third of it on the same component, or
- no value differs by more than one unit in its last printed digit.

Anything larger blocks release. List the accepted differences in the release
notes. Apply the rule with `verify/issue029/assess_differences.py`, on complete
suites of the binary to be released. Supplement its ordinary field assessment
with `compare_modal.py`, `assess_cyclic.py`, `assess_remaining.py`,
`assess_refinement.py` and `audit_generated.py`; no unresolved report may
disappear from the combined inventory. These tools cover different output
subsets. `check_factorizations.py` must pass as well, because a rare wrong solve
may not occur in one suite run.

1. `VERSION`, [RELEASE_NOTES.md](RELEASE_NOTES.md), [TESTING.md](TESTING.md)
   and the patches describe the same candidate. Keep the patch author and
   commit message identical between `patches/master` and `patches/2.21`.
2. Commit, then copy the committed tree to a clean directory
   (`git archive HEAD | tar x -C <dir>`) and run there, for each target:

   ```sh
   scripts/build.sh <target> --stock
   scripts/test.sh <target>
   scripts/verify.sh <target>
   scripts/test.sh <target> --full
   scripts/benchmarks.sh <target>
   scripts/benchmarks.sh <target> only=aster,aster_tunnel,mfront   # docker + TFEL_DIR
   python3 -m unittest discover -s tests
   ```

   Every step must pass. Record the date, machine, compilers and results in
   `TESTING.md`.
   The default series excludes candidate 0022. To qualify its explicit build,
   run separately:

   ```sh
   scripts/build.sh <target> --forecast
   python3 verify/convergence_forecast.py _work/<target>/patched-forecast/src --reference-source _work/<target>/patched/src --sanitize
   ```

   These seven decision replays qualify the forecast change only; they do not
   replace finite-element regressions or original-deck acceptance. Do not run
   the candidate verifier on the default source and label its stock decisions
   as candidate failures.
   For MT builds, verify the actual production solve and factorization thread
   counts before assessing complete fields/histories:

   ```sh
   python3 verify/issue029/check_repeated_rhs.py _work/<target>/patched-mt/src _work/SPOOLES.2.2-mt <new-symmetric-output>
   python3 verify/issue029/check_repeated_rhs.py _work/<target>/patched-mt/src _work/SPOOLES.2.2-mt <new-nonsymmetric-output> --nonsymmetric
   python3 verify/issue029/check_factorizations.py _work/<target>/patched-mt/src _work/SPOOLES.2.2-mt <new-factorization-output>
   sh verify/issue029/build_reordered.sh <target> _work <reordered>
   python3 verify/issue029/assess_differences.py <completed-mt-suite> <qualified-serial-suite> <new-assessment> --base <reordered>/ccx-<target>-base --reordered <reordered>/ccx-<target>-seed <reordered>/ccx-<target>-dom200 <reordered>/ccx-<target>-dom50 <reordered>/ccx-<target>-front16
   ```

   Also run the temperature-change relaxation control on both native targets:

   ```sh
   python3 verify/issue027/check_mass_bound.py OLD_BINARY NEW_BINARY NEW_OUTPUT --temperature
   ```

   Candidates 0027 and 0030 must be present in every MT/combined build. Candidate 0030 fixes the Coriolis
   correction eigensolver and checks the original quadratic eigenpair residual. Its small captured-problem
   replay is `python3 verify/issue029/check_coriolis.py <new-output>`. The replay does not replace native suites.
   `scripts/test.sh <target> --full-patched` runs the full patched native suite without repeating an unchanged
   stock reference; it checks exits and required outputs, and explicitly requires a subsequent numerical comparison.

3. If upstream `master` moved, re-pin it in `UPSTREAM` only after the patch
   applies and all of the above passes on the new commit.
4. Tag `v<VERSION>` and attach the source archive and its SHA-256 sum:

   ```sh
   git archive --prefix=calculix-mohr-coulomb-fix-$(cat VERSION)/ -o calculix-mohr-coulomb-fix-$(cat VERSION).tar.gz HEAD
   sha256sum calculix-mohr-coulomb-fix-$(cat VERSION).tar.gz > SHA256SUMS
   ```


For the revised 0025 return algorithm, build each native material library with
`verify/abaqus_mc_point.py build TARGET PATCHED_SRC LIB.so`, run its complete
independent `check` suite, and run
`verify/issue024/constructed_returns.py LIB.so NEW.json --rotations --tangents`.
The default material `check` must report all 47 paths, comprising 28 cap-enabled
and 19 no-cap paths in separate native processes; a cap-only pass is partial.
Also run the constructed-return check with
`--fixture tests/data/issue024-constructed-cap-returns.json`. Together the two
fixtures cover 255 rotated MC-only, cap-only and combined returns per target,
including nine tangent controls. Preserve real child exits and timeouts.
Old-code negative controls must reproduce admissible-return cutbacks; they do
not qualify the corrected binary.
