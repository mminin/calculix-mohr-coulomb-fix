# Explicit dynamic relaxation prototype (issue 023, stage 1)

A FLAC-style (Cundall) solver for 2D plane-strain CalculiX decks. It reads the same input, evaluates the
same patched Mohr-Coulomb routine (`mohrcoulomb.f`, including the tension cutoff and `HYPERBOLIC`) and
looks for static equilibrium without a stiffness matrix or Newton iterations:

- every pseudo-step: strains from the nodal displacements, stresses from the material, internal forces;
  unbalanced force F = f_ext - f_int on free degrees of freedom;
- local non-viscous damping F_d = -alpha |F| sign(v), alpha = 0.8;
- fictitious masses from Gershgorin row sums of the elastic element stiffness, scaled by (1+alpha)/4
  with a 10 % margin, so a unit pseudo time step is stable (the damping term can raise the effective
  stiffness to (1+alpha) K);
- equilibrium when the largest nodal unbalanced force over the mean nodal internal force is below
  `--tol` (default 1e-5); loads are ramped in increments and relaxed to equilibrium at each;
- no equilibrium within `--maxsteps`: the run stops at that increment (or continues with
  `--continue-unbalanced`) and writes the state, the velocity field and a plot (`--out`).

By default the material state is committed every pseudo-step (FLAC). `--per-increment` returns every
point from the increment-start state instead (backward Euler), which solves the same discrete equations
as CalculiX's Newton iterations and as the stage-2 `*STATIC,RELAXATION` procedure.

Elements: CPE8 and CPE4, using CalculiX's integration-point order (the in-plane rule reproduces the
expanded C3D20/C3D8 in plane strain). Loads: `*CLOAD`, `*DLOAD` GRAV and P1-P4, `*AMPLITUDE`; constant
`*BOUNDARY`; uniform step temperature; `*INITIAL CONDITIONS` STRESS and TEMPERATURE. Unsupported
keywords are rejected.

```sh
python3 relax/relax.py build PATCHED_SRC lib/relax.so            # needs gfortran, LAPACK/BLAS
CCX_MC_TCUT_RATIO=0.2840254 python3 relax/relax.py tests/data/issue020-r160.inp lib/relax.so --out runs/r160
python3 relax/validate.py elastic lib/relax.so CCX work          # plates vs implicit CalculiX
python3 relax/validate.py tunnel lib/relax.so none work --nr 60  # circular opening vs Salencon
python3 relax/validate.py cycle lib/relax.so CCX work --nr 60    # excavate and reload vs implicit
```

`tests/test_relax.py` checks the reader, the element geometry and an elastic relaxation against a direct
solve, compiling the core against a stub material (gcc only).
