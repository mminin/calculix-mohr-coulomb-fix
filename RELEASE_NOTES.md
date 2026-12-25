# Release notes

## 0.1.1 (2026-12-25)

First public release. The README and [KNOWN_ISSUES.md](KNOWN_ISSUES.md) state
which of the fixed faults remain in CalculiX 2.24 and current upstream master;
a port to 2.24 is planned.

Targets: CalculiX 2.21 and the master revision pinned in [UPSTREAM](UPSTREAM).
The ordinary build excludes candidate 0022 (`--forecast`) and the MT-only 0027,
0030 and spooles/0001 (`--mt`). Patch 0011 is 2.21-only. The previous 0.1.0
package contained only 0001–0003.

| Patch | User-visible change |
|---|---|
| 0001 | Store incremental plastic strain, correcting unloading, rotation and hardening. |
| 0002 | Read Mohr–Coulomb cards with their intended material. |
| 0003 | Use a finite shear-tangent limit for repeated principal stresses. |
| 0004 | Correct two apex-tangent cofactor signs. |
| 0005 | Accept valid apex returns across the complete six-plane flow cone. |
| 0006 | Preserve and assemble the non-associated tangent in small-strain static analyses. |
| 0007 | Use the full non-associated tangent in implicit dynamics. |
| 0008 | Add experimental proportional nodal-load Riks continuation. |
| 0009 | Extend Riks to supported dead pressures and fixed-direction gravity. |
| 0010 | Select arc roots using the previous accepted displacement direction. |
| 0011 | Read all initial solution values in CalculiX 2.21; master needs no patch. |
| 0012 | Add optional explicit full-C3D8 element deletion and activity output. |
| 0013 | Add accepted-displacement stopping controls to Riks. |
| 0014 | Preserve full tangents when cohesion varies. |
| 0015 | Stabilize Riks arc intersections near neutral tangents. |
| 0016 | Add optional frictionless explicit eroding C3D8 contact. |
| 0017 | Add opt-in Rankine cutoff and consistent cap/corner tangents. |
| 0018 | Preserve constant C3D20/CPE8 temperatures at material-table endpoints. |
| 0019 | Use a bordered Riks solve at zero mechanical tangents. |
| 0020 | Add optional static Mohr–Coulomb Newton backtracking (`CCX_MC_LINE_SEARCH=1`). |
| 0021 | Optionally carry accepted Riks direction across compatible native restarts. |
| 0022 | Candidate only: skip forecasts of already-satisfied residuals; excluded by default, selected with `--forecast`. |
| 0023 | Add experimental `*MOHR COULOMB, HYPERBOLIC`: smooth tension end and sharp deviatoric corners; the flow direction jumps at the junction for ψ ≠ φ. |
| 0024 | Add experimental `*STATIC, RELAXATION`; preserve failed-attempt cutbacks and bound masses by elastic unloading stiffness (issue 027). |
| 0025 | Add opt-in Abaqus-style smooth flow potential using material eccentricities. |
| 0026 | Add experimental `*STATIC, STABILIZE`; reject simultaneous RELAXATION and retain per-step mode reset. |
| 0027 | Required by `--mt`: keep parallel factorization and use serial triangular solves to avoid intermittent inaccurate solutions. |
| 0028–0029 | Retired 2026-12-23 (former `--residual-arc` build); kept in `patches/<target>/retired/`, not built. |
| 0030 | Required by `--mt`: use LAPACK QZ for Coriolis complex-frequency corrections, verify the original quadratic eigenpair residual, and reject failed or unconverged solves. |
| 0031 | Check Mohr–Coulomb static convergence locally, and start divergence checks after the yielding set settles (issues 020/021). |
| 0032 | Stop restarts from files with too few Mohr–Coulomb constants (older builds), which used to crash (issue 022). |
| 0033 | Optional viscous regularization, `CCX_MC_VISCOSITY`, for steps where Newton fails because the dilation angle is far below the friction angle (issue 049). Off by default. |
| 0034 | `*STATIC, RELAXATION` damps adaptively by default, so increments with a non-associated tangent settle (ψ = 0 opening, issue 023); `DAMPING=LOCAL` or `ALPHA` keeps local damping. |
| spooles/0001 | Required by `--mt`, MT builds only: lock the lists shared between threads, so that no update is lost in the factorization or solve. |

The build now selects candidates explicitly and preserves source caches reached
through directory symlinks. `--forecast` and `--mt` produce separate binary/tree
names. Candidates 0027 and 0030 are selected automatically for MT builds; stock controls
remain serial. Plain `--mt` and `--forecast --mt` pass the multithreaded release
rule ([RELEASING.md](RELEASING.md)) on both targets. The differences from the
serial solver that the rule accepts are all explained by serial reordering:
plain `--mt` 50 output components on 2.21 and 138 plus two refined meshes on
master, `--forecast --mt` 42 and 125 plus two meshes. Modal, cyclic, refinement
and generated output are assessed under the same rule. The strict tolerance
scales the components of one vector or tensor together, so a structurally zero
component is not judged against its own roundoff. The corrected Coriolis solver
retains the legacy reported coefficient normalization while improving eigenpair
accuracy. PaStiX/GPU support is not implemented.

Restart splitting/resume tools are available for long static relaxation runs.
Restart equality and load-increment sensitivity are separate checks: splitting
can change the plastic loading path and recalibrates stabilization per step.

**Qualification:** the default, `--forecast`, `--mt` and `--forecast --mt` builds
pass on both targets: CalculiX's full example suite against stock, benchmarks,
code_aster/MFront comparisons, Riks, relaxation and material checks, and the
multithreaded rule ([TESTING.md](TESTING.md)). With 0033 viscosity and a
constant-load hold, none of the 48 previously failing excavation decks shows a
solver failure: 15 reach a balanced state and 33 collapse. Full release with
viscous damping is not a capacity certificate; small damping-energy or force
ratios can miss a local collapse. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

## 0.1.0 (experimental)

First release.

- `mohrcoulomb.f` now stores the plastic strain, so `*MOHR COULOMB` is the
  incremental model the CalculiX manual describes. Before, the plastic strain
  was never updated and the material behaved as deformation theory.
- `*MOHR COULOMB` and `*MOHR COULOMB HARDENING` are now read with the other
  material cards. Before, they were read last and attached to the last material
  or surface interaction in the deck: with a second material defined after the
  Mohr-Coulomb one, or any `*SURFACE INTERACTION`, the Mohr-Coulomb material
  ran elastic, silently.
- The shear terms of the Mohr-Coulomb tangent no longer divide 0 by 0 when two
  principal stresses are equal. Before, CalculiX 2.21 (stock, Ubuntu's package,
  and with the first two patches alone) stopped with exit code 255 and no
  message at the first yield in uniaxial tension; master survived by round-off,
  with arbitrary tangent values.
- Patches for CalculiX `master` (commit `9ba5d76`) and CalculiX 2.21: 0001
  (plastic strain, 21 lines of `mohrcoulomb.f`), 0002 (keywords, 4 lines of
  `readinput.c`) and 0003 (shear tangent, 23 lines of `mohrcoulomb.f` replacing
  12). The source changes are identical for both versions, except that
  master's tangent array is named `dsde` where 2.21's is `stiff`.
- New regression tests `mohr3` (unloading), `mohr4` (rotating principal axes),
  `mohr5` (a second material after the Mohr-Coulomb one) and `mohr6` (an unused
  surface interaction), and a regenerated `mohr2.frd.ref`, whose old reference
  encoded the bug.
- `scripts/` fetches the pinned sources, builds patched and optionally stock
  `ccx`, runs CalculiX's regression suite (with the prerequisites some
  examples need, and every solver exit checked), checks single elements against
  the reference integrator in `verify/`, and runs the benchmarks in
  `benchmarks/`: restart, initial conditions, temperature, explicit dynamics,
  NLGEOM, material assignment, uniaxial tension (patch 0003, against the
  closed form), the circular opening, and, optionally,
  code_aster and MFront.
- Verified against code_aster's and MFront's Mohr-Coulomb implementations, and
  against code_aster on an excavate-and-reload boundary-value problem.

**Compatibility.** Results change for every model that unloads, rotates its
principal axes or uses `*MOHR COULOMB HARDENING`, and for every model in which
the Mohr-Coulomb material is not the last material or has contact. That is the
fix. Models with a single material and no contact, loaded monotonically with
fixed axes and no hardening, are unchanged, and so is every other example in
CalculiX's suite. Patch 0003 changes only the tangent, so it changes how a run
converges, not the solution it converges to (up to the convergence tolerance);
the outputs of `mohr1` to `mohr6` are identical with and without it.

**Not included.** Apex return failures, ψ = 0 apex singularity, non-associated
convergence, and the zero-stiffness mode of a single element in uniaxial
tension: see [KNOWN_ISSUES.md](KNOWN_ISSUES.md). A tension cut-off, cohesion
softening and a Hoek-Brown criterion are being worked on for a later release.

Built and tested on Ubuntu 24.04 x86-64 with gcc/gfortran 13.3, ARPACK 3.9.1
and SPOOLES 2.2. Results are in [TESTING.md](TESTING.md).
