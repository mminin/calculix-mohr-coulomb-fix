# Current limitations

This document describes the 0.1.1 series, not the 0.1.0 three-patch package.
Issue numbers refer to the project's development tracker.

## Supported CalculiX versions

The patches target CalculiX 2.21 and upstream master as of 2026-10-16 (pinned
in [UPSTREAM](UPSTREAM)). They are not yet ported to CalculiX 2.24 or later
master. From 0004 on they do not apply there, because 2.24 changed the
surrounding apex-return code. The faults fixed by 0001 and 0003, and by 0002 in
2.24, are still present upstream; see the
[README](README.md#calculix-224-and-current-upstream).

## Excavation convergence and acceptance

With 0033 viscosity and a constant-load hold, the 48 excavation decks on which
the static solver had stopped (issues 015 and 016, including cases B–E of issue
020) classify as 15 solved and 33 collapse. In the 15, the static stop was a
solver failure; they include cases B–E, four of the five largest meshes and the
two W2000_D100_blair decks, which settled in a 1.6e4 τ hold to a yield excess
below 1e-5 of cohesion. The 33 keep flowing at full release, steadily or faster,
over the last decade of a hold of up to 1e6 τ. No deck shows a solver failure
with 0033.
A viscous hold needs its increment capped near the relaxation time: at 10–400 τ
Newton can fall into exact period-3 cycles (the W2000_D100_blair stall at release
.9825), while below that every increment converged in 2–4 iterations.
Some specific meshes have independently verified fragment bounds below full
release; that is a discrete-model result, not a capacity claim for an unmeshed
physical cavity.

CalculiX's stock force test compares residuals with a history-averaged force
scale; on full case A it accepted a state off by 92 % of cohesion. For static
Mohr–Coulomb steps, 0031 checks force balance node by node: all 167 accepted
states of three full case A runs balance to at most 0.195 % of cohesion. Its
0.5 % tolerance could in principle allow about 7 % of cohesion at a few highly
stressed roof nodes; tighten it with `*CONTROLS` if that matters. Other materials
keep the stock test. Issue 021.

At a dilation angle far below the friction angle, the next balanced state can be
a finite slip away, and static Newton fails at every increment size (full case A,
ψ 15°, release .53: a 7.6 mm slip against about 0.3 mm per increment). Optional
viscosity 0033 (`CCX_MC_VISCOSITY`) crosses it, but only with a constant-load
hold of about 10^6 relaxation times afterwards; 100 was not enough on the case-A
crop. The end state depends a little on the slip path. On full case A three
relaxation times agree on peak displacement within 206–222 mm, and to 1–3 % at
the median moving node. In the central roof, the split between vertical and
sideways movement varies by up to 84 mm and does not converge as the relaxation
time falls. Don't quote point values there from one run.
Issue 049.

## Experimental relaxation and stabilization

The revised 0024 fixes overwritten cutbacks and bounds masses by the elastic
unloading stiffness. Native analytic unloading and temperature controls pass
in all eight target/configuration combinations; the revised default full
upstream suites pass 593/642 cases on 2.21/master. Where relaxation settles it
agrees with Newton (case-A crop, ψ = 30° and ψ = 0 openings to 0.02 % or better).
The original local damping never settled the ψ = 0 opening: the nonsymmetric
tangent gives flutter modes that it cannot damp. The adaptive damping of 0034
settles them. By its linear estimate it does so for eigenvalue arguments below
about 63° (57° there; not tested beyond). An increment that does not settle
stops cleanly with exit 201; use Newton there
(issue 023).
On the largest original excavation models, relaxation runs did not reach full
release within 72 hours; such runs are not used as acceptance tests (issue 027).
A numerical stop is not automatically a physical collapse.

Stabilization supplies viscous forces. The answer depends on damping and load
increments; small total energy or force ratios do not bound local errors. On
r160 the default damping (2e-4) moves the full-release displacements by 9.2 %
of the largest displacement from the static solution; 2e-6 gives 0.8 %. An
unstabilized hold step does not remove the error, because the damped run ends
at a different equilibrium. Repeat with ten times less damping to check. In
one known collapsing model, stabilization reaches full release while the
failing connector accumulates the largest plastic strain. Inspect deformation
and equilibrium rather than treating exit zero as proof that the roof stands.
Issue 025.

Interrupted r160 restarts preserve complete plastic state, stresses and nodal
U bitwise on both targets. Splitting adaptive steps changes the plastic load
grid; the fixed-grid split/single comparison passes within 2.89e-6 on both
targets. The managed case runner now resumes verified checkpoints and retains
earlier attempts; its interruption controls pass both targets. Stabilization
recomputes damping per step and is excluded from automatic conversion. Scope and disk-growth limits are in
issue 028.

## Experimental material and solver options

The hyperbolic envelope keeps the yield surface's parameter in its flow
potential. For ψ ≠ φ the flow direction jumps at the junction with the tension
cap. On the high-friction, low-dilation excavation decks, Newton then switches
about 1,000 points per iteration and fails to converge. Its deviatoric corners
stay sharp (022). Abaqus-style flow potentials
have a corrected local return that passes all 47 reference paths and 255
constructed controls per target. Original failed-trial correlation remains
open, and the option does not cure the high-friction, low-dilation excavation
stall (024).

Forecast candidate 0022 is excluded by default. Its separate `--forecast`
binary changes every analysis it runs and is not a general convergence cure
(018).

SPOOLES-MT builds made before 2026-12-20 can silently return wrong linear
solutions, including those with candidate 0027: the library loses updates passed
between threads. `--mt` now links a patched private library
(`patches/spooles/`); rebuild any older MT binary. Candidate 0027 still applies:
factorization is parallel and triangular solves run serially. Plain `--mt` and
`--forecast --mt` of the 0.1.1 series pass the multithreaded release rule
([RELEASING.md](RELEASING.md)) on both targets: every difference from the serial
solver beyond the strict tolerance is explained by serial reordering, and 0 of
16,000 repeated solves and 32,000 factorizations per target were wrong. Bitwise
repeatability of MT runs is not claimed: roundoff varies between runs.
PaStiX/GPU support is only proposed.
Issue 029.

## Inherited singular cases and supported scope

With zero dilation, some tensile apex trials have no admissible return and
must request a cutback. A free-lateral perfectly plastic uniaxial element can
also have a zero-stiffness mode. The tests distinguish these mechanisms from
wrong stresses, arbitrary crashes and timeouts; tied-lateral controls must
complete.

Riks, erosion and eroding contact support only their documented procedures,
loads and element types. In particular, erosion/contact covers explicit
full-C3D8 examples, not general implicit contact. Preserve cutoff environment
settings and compatible material/native state when restarting.

Unpatched CalculiX deviates from some of its own numerical references. The
full-suite runner checks process exits and outputs against stock, while
explicitly qualifying temperature corrections against numerical references.
The recorded native validation is for x86-64 Linux; reported principal-sector sensitivity
on other architectures has not been reproduced by this project.
