# Candidate patches

Files in `candidate/` are excluded from `scripts/build.sh` unless requested.
Patch 0022 changes forecasting for every nonlinear analysis in its binary.
Build it deliberately with `sh scripts/build.sh <target> --forecast`.

The result is `ccx-<target>-patched-forecast`, built in
`_work/<target>/patched-forecast`. The ordinary binary and tree are preserved.
The candidate is inserted between 0021 and 0023. Combining `--forecast --mt`
creates a separate `-forecast-mt` binary; that combination is qualified with
the others (see [TESTING.md](../TESTING.md)).

This is a build-time opt-in, not a per-deck keyword. Default binaries retain
the pinned upstream forecasting policy. The seven native decision replays in
`verify/convergence_forecast.py` test the candidate separately; they do not
establish that it resolves excavation stalls. See
issue 018.


Patch 0027 is required automatically by `--mt`. It keeps parallel SPOOLES
factorization and uses the serial triangular solve for structural and radiation
systems. Repeated production solves exposed intermittent inaccurate results in
the parallel triangular solve. Both `--mt` and `--forecast --mt` include this
safety correction; a missing 0027 stops the build. The ordinary and forecast-only
series do not include it. `--stock` always builds the ordinary serial upstream
reference, including when other build flags are present.

`patches/spooles/0001-lock-shared-list-handoffs.patch` is also required by `--mt`.
It fixes the cause of the wrong solutions, updates lost between threads, in a
private SPOOLES copy (`_work/SPOOLES.2.2-mt`). Other builds keep the pinned library.

`verify/issue029/check_repeated_rhs.py` verifies actual parallel factorization
thread counts and every repeated solution against the original matrix/RHS.
Full-suite qualification of the MT builds uses the multithreaded rule in
[RELEASING.md](../RELEASING.md). See issue 029.


Candidates 0028 and 0029 (native residual continuation, `--residual-arc`) are
retired, in `retired/`, as of 2026-12-23. They were built to cross the full
case A stall. Optional viscosity 0033 now crosses it, and 0031 already accepts
well-balanced states (#21), so their actual-correction safeguard is not needed.
They were never fully qualified and are not part of any build. To revive them,
move them back to `candidate/` and restore the build option that development
commit `77b09e1` removed. Scope and earlier evidence:
[RESIDUAL_ARC.md](../verify/issue020/RESIDUAL_ARC.md).
