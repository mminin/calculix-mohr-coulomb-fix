# Mohr–Coulomb fixes for CalculiX

Incremental plasticity and tangent fixes for CalculiX 2.21 and the pinned
upstream master in [UPSTREAM](UPSTREAM). This is **0.1.1** (2026-12-25), the first public release.
The original three errors are:

1. **Plastic strain was never stored.** Unloading, rotating stress axes and
   hardening used the total strain instead of the accumulated plastic history.
2. **Material cards attached to the wrong material.** With a later material
   or surface interaction, the intended Mohr–Coulomb material could stay elastic.
3. **Repeated principal stresses produced a 0/0 tangent.** Uniaxial tension
   could terminate at first yield, particularly on CalculiX 2.21.

Patches 0001–0003 fix these errors. Later patches correct apex returns,
non-associated tangents, initial-state continuation and temperature projection,
and add optional experimental procedures. Material-point references, analytical
solutions, stock-solver negative controls and full upstream regression checks
are described in [TESTING.md](TESTING.md).

**Status:** 0.1.1 is qualified on both targets (2.21 and the pinned master;
[not yet 2.24](#calculix-224-and-current-upstream)) in all four build
configurations: default, `--forecast`, `--mt` and `--forecast --mt`
([results](TESTING.md)). A successful solver exit does not establish
equilibrium or a physical collapse load; see
[current limitations](KNOWN_ISSUES.md).

## CalculiX 2.24 and current upstream

CalculiX 2.24 (2026-11-14) is not yet a supported target; a port to 2.24 and to
current upstream master is planned. Checked on 2026-12-25 against upstream
master `ca981bc` (2026-12-18):

- **Still present in 2.24 and current master:** the plastic strain is never
  stored (0001), and repeated principal stresses give a 0/0 tangent (0003).
  Both patches apply to 2.24 and current master unchanged, because the lines
  they correct are identical.
- **Material cards (0002):** fixed in upstream master on 2026-12-08, after 2.24
  ([upstream issue #346](https://github.com/Dhondtguido/CalculiX/issues/346)).
  2.24 still attaches the Mohr–Coulomb cards to the wrong material.
- **Apex return:** 2.24 adds a cutback when the apex-return determinant is
  nearly zero. That changes the code around 0004, so 0004 and the patches built
  on it need porting before they apply to 2.24. The zero-dilation apex return
  is not fixed upstream; upstream's `mohr1` test now uses ψ = 0.0001 instead
  of 0 ([upstream pull request #184](https://github.com/Dhondtguido/CalculiX/pull/184)
  remains open).

## Build and check

On Ubuntu 24.04, install the build and Python dependencies:

```sh
sudo apt install build-essential gfortran libarpack2-dev liblapack-dev libblas-dev \
    perl curl git python3-numpy python3-scipy python3-pytest
sh scripts/build.sh 2.21 --stock       # substitute master for the other target
sh scripts/test.sh 2.21
sh scripts/verify.sh 2.21
sh scripts/test.sh 2.21 --full
sh scripts/benchmarks.sh 2.21
python3 -m pytest tests
```

Sources are pinned and checked before building. `_work/` holds sources and
results; `_install/bin/ccx-2.21-patched` is the new executable. Nothing is
installed system-wide. Run it as `_install/bin/ccx-2.21-patched jobname`, or
select that binary in your finite-element front end. Building does not update
other copies or remote executables.

The default series is 0001–0021, 0023–0026 and 0031–0034. Patch 0011 is
2.21-only; candidate 0022 and the multithreading patches 0027 and 0030 are
selected only by their build options, and 0028–0029 are retired. To apply the defaults manually, use the numbered patches directly
inside `patches/<target>/`; candidate subdirectories are excluded. For 2.21,
extract both the source and test archives, since patches also update test data.
Patch authors and contributors are retained in the mail headers.

## Optional features and their limits

**Riks continuation (0008–0010, 0013–0015, 0019, 0021).** `*STATIC, RIKS`
follows proportional loads through limit points with optional displacement
stopping. Supported loads include nodal forces, small-strain face pressure and
fixed-direction gravity. A positive scalar stiffness does not prove stability.
For restart, pair the native checkpoint with `CCX_RIKS_DIRECTION_OUT` and
`CCX_RIKS_DIRECTION_IN` files from the same accepted state; use one resumed
Riks step per process. Details and syntax (issue 6).

**Element erosion and contact (0012, 0016).** `*ELEMENT DELETION` and
`*ERODING CONTACT` support the documented explicit full-C3D8 cases, including
activity output and irreversible restart state. General contact, other element
types and implicit erosion are outside this scope.
Deletion (issue 8), contact (issue 9).

**Rankine tension cutoff (0017).** Set `CCX_MC_TCUT_RATIO` for tensile strength
as a fraction of cohesion, or `CCX_MC_TCUT` for an absolute strength. Without a
cutoff setting the original uncapped model is used. Preserve the same settings
when restarting; they are not stored in the native checkpoint.
Law and verification (issue 14).

**Newton backtracking (0020).** `CCX_MC_LINE_SEARCH=1` enables residual-norm
backtracking for supported small-strain static Mohr–Coulomb analyses. It is off
by default and excludes Riks. It has not resolved all excavation failures.
Scope (issue 20).

**Viscous regularization (0033).** With a dilation angle far below the friction
angle, the static path can end where the rock shears: the next balanced state is
a finite slip away and Newton fails at every increment size.
`CCX_MC_VISCOSITY=<time>` sets a relaxation time, in the time unit of the step,
that carries the analysis across. While the rock flows, stress exceeds the yield
surface; the largest excess, as a fraction of cohesion, is printed for every
converged increment. End with a step of constant load, long against the
relaxation time, and use the result as a static equilibrium only if that number
is negligible. Near a limit state the structure relaxes much more slowly than one
material point: on the case-A crop, 100 relaxation times removed less than half
of the excess, 10^6 removed all of it (1e-12 of cohesion). Increments grow
during the hold, so a long hold costs few increments, but cap the hold increment
near the relaxation time: at 10–400 relaxation times Newton can cycle. Repeat
with another relaxation time to see how far the slip path affects the answer.
Off by default.
Cause and checks (issue 49).

**Forecast candidate (0022).** `sh scripts/build.sh <target> --forecast`
creates a separate `ccx-<target>-patched-forecast`. This build-time opt-in
changes convergence forecasting for every analysis run by that binary; it
is not a per-deck keyword. The ordinary binary retains upstream forecasting.
[Candidate instructions](patches/README-candidates.md).

**Retired: native residual continuation (0028–0029).** The former
`--residual-arc` build is no longer offered; 0033 crosses the stall it targeted.
The patches are kept in `patches/<target>/retired/`
([why](patches/README-candidates.md)).

**Hyperbolic envelope (0023).** `*MOHR COULOMB, HYPERBOLIC` replaces the
corner where the Mohr–Coulomb planes meet the tension cutoff with a hyperbola
that keeps the cutoff strength. A tensile-strength setting is required. Design
choices:

- The flow potential uses the yield surface's own hyperbola parameter b. The
  dilation angle therefore stays close to ψ (16.1° at the junction for
  φ = 68.7°, ψ = 15°). For ψ ≠ φ the flow direction jumps where the
  hyperbola meets the tension cap: by 29.5° in that example.
- The deviatoric section keeps the sharp Mohr–Coulomb corners. Only the
  meridional tension end is smoothed.

With these choices the option does not cure the excavation stall. On cases
A–C it stops earlier than the sharp surface. A smoothed potential that removes
the jump was tested but not adopted: it converges, but it is far more dilatant
at moderate stress (90° at the junction).
Issue 022.

**Dynamic relaxation (0024, 0034).** `*STATIC, RELAXATION` solves supported
small-strain mechanical increments with fictitious masses bounded by both the
current tangent and Mohr–Coulomb elastic unloading stiffness. The damping is
adaptive viscous by default (0034): it follows the dominant pseudo-frequency,
which also damps the flutter modes that a non-associated (nonsymmetric) tangent
produces. `DAMPING=LOCAL`, or `ALPHA`, selects the original local damping, which
does not settle the ψ = 0 opening. `RATIO` and `STEPS` set the equilibrium
criterion and the pseudo-step budget. The revised patch preserves a failed attempt's cutback
request across the ordinary result calculation (issue 027). Large-case
acceptance is incomplete; material cutbacks can still stop a run before a
known settled load. Procedure (issue 23),
acceptance (issue 27).

**Abaqus-style flow potential (0025).** `ECCENTRICITY` and/or
`DEVIATORIC ECCENTRICITY` on `*MOHR COULOMB` enable the smooth potential while
keeping the sharp yield surface. Without them, the original flow rule remains.
It cannot be combined with HYPERBOLIC and does not cure the non-associated
excavation stall. Model and verification (issue 24).

**Automatic stabilization (0026).** `*STATIC, STABILIZE` adds viscous forces
using a consistent unit-density mass matrix. `FACTOR`, `ALLSDTOL` and
`CONTINUE` configure it; `jobname.stab` records damping and energies. It must be
requested in each step and cannot share a step with RELAXATION. Damping
changes the plastic path, so the run ends at a different equilibrium. On r160,
against the plain static solution, the largest displacement error is 9.2 % at
the default fraction 2e-4, 6.0 % at 2e-5 and 0.8 % at 2e-6. Increment size
alone accounts for 1.5 %. The energy ratio stays within its tolerance, and an
unstabilized hold step converges without moving the state back (0.09 mm), so
neither detects the error. **Check a stabilized result by repeating it with
`STABILIZE=` ten times smaller; if the answer moves, damping dominates it.**
A successful exit does not establish static capacity.
Evidence and limits (issue 25).

**Multithreaded solver build.** `--mt` builds a separate
`ccx-<target>-patched-mt` with parallel SPOOLES factorization and serial
triangular solves (candidate 0027). It links a private SPOOLES copy with the lost-update
fix in `patches/spooles/`; MT binaries built before 2026-12-20 must be rebuilt.
Set `CCX_NPROC_EQUATION_SOLVER` (or `OMP_NUM_THREADS`) for the factorization
thread count. Results differ from the serial solver only by roundoff: every
difference beyond the strict tolerance is explained by serial reordering of the
same equations ([rule](RELEASING.md)). PaStiX/GPU support is a proposal, not a
build feature. Issue 029.

## Restarting long relaxation runs

`verify/issue028/split_release.py` and `resume.sh` split a static release into
restartable steps and resume completed checkpoints. The r160 resumed result
matches an uninterrupted split run. Check increment-size sensitivity separately;
splitting stabilized steps also recalibrates damping. Native restart output
appends each written step and can grow substantially.
Tool scope and validation (issue 28).

## Evidence, authorship and license

[TESTING.md](TESTING.md) lists current checks and how to repeat them.
[RELEASE_NOTES.md](RELEASE_NOTES.md) maps the patches to user-visible changes.
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) states what is not solved. Issue numbers
(for example "issue 029") refer to the project's development tracker, which is
not public; the documents here summarize each issue's outcome. Files named
under `issues/evidence/` in the `verify/` notes are run records kept in the
development repository, as is the development history: commit identifiers
quoted in `verify/` refer to it. The scripts under `verify/` are the development
reproductions behind those records: in them, `buildhost` is the 36-core Linux
machine and `workstation` the 8-core one used for the runs, and `~/work/` is the
developer's working directory. Adjust these to your own machine.

Mikhail Minin directs the work and is its author. AI models contributed:

- **Claude Opus 5.5** (Anthropic, in Claude Code): patches 0001–0003, 0023–0025,
  0031, 0032, 0034 and the SPOOLES thread fix, with GPT-6.1 on 0017 and 0026;
  the diagnosis behind 0031 (a premature divergence check stopped Newton) and
  the release qualification.
- **Claude Opus 5.6** (Anthropic): found why the full excavation model stalled
  at every increment size. The next balanced state is a finite slip away (7.6 mm
  against about 0.3 mm per increment), so cutting the increment back can never
  reach it; the step has to be allowed to travel the whole slip. Opus 5.6 wrote
  the viscoplastic regularization of patch 0033, with the constant-load hold,
  which carries the analysis across.
- **GPT-6.1** (OpenAI, in Codex): patches 0004–0021 (apex returns, non-associated
  and dynamic tangents, Riks continuation, erosion and contact, the Rankine
  cutoff, temperature) and candidate 0022, and much of the verification tooling,
  including the multithreaded release-rule assessor.
- **Qwen-4-35B-A3B** (OpenHands - self-hosted): the modal-stress candidate guide and its
  native controls (`verify/issue029/modalstress/`), with tests that reject
  incomplete modal reports; updates to the limitations and qualification
  status; and a review of the public release.

Each patch header records that patch's author and AI assistance. CalculiX and
these changes are licensed under GPL-2.0; see [COPYING](COPYING).
