# Managed relaxation cases

Supply a verified executable and a directory containing `CASE/lc.inp` for each
selected case. The runner converts the final static step to relaxation, splits
it into 20 checkpointed steps, and runs selected cases sequentially.

```sh
sh verify/issue023/run_cases.sh \
  --binary /absolute/path/to/ccx-2.21-patched \
  --input-root /absolute/path/to/original-inputs \
  --output /absolute/path/to/new-managed-runs \
  --case A_W800_D50_k01_staged --threads 4 --solver-threads 1
```

Use `--prepare-only` to inspect prepared decks without launching a solver.
Repeat `--case` to select more cases; omitting it selects all five historical
cases, including issue 015. All selected inputs are checked before any launch.
`--parts` defaults to 20 and `--timeout` to 259200 seconds per native attempt.
Repeated constant loads are supported; changing release loads require explicit
amplitudes. Inputs must be self-contained static decks. Conversion of Riks or
stabilization release steps is rejected.

Run the same command again to resume an interrupted or failed managed case
from its newest usable completed checkpoint. Each invocation makes at most one
native attempt per case. A timeout or native failure stays a failure; there is
no automatic retry loop. If no checkpoint was written, a subsequent invocation
can start a fresh attempt. If checkpoints exist but none is usable, the runner
stops for inspection. It never overwrites earlier attempts (`lc`, `lc_a2`, …).
An earlier intact checkpoint can be used when a later write is truncated.

`case.json` records input/binary/environment identities, attempts and exits.
A manager killed before collecting its child has an unknown native exit. The
native child inherits an exclusive output-directory lease, preventing a second
runner from starting there until that child exits. Different output roots have
independent leases: respect the overall machine solve budget separately.
Completed cases are skipped only after their accepted final step, checkpoint
framing and artifact hashes are rechecked. Changing the executable, source,
prepared deck or recorded environment requires a new output root. Existing
unmanaged directories are retained and rejected; inspect them with the
[standalone resume helper](../issue028/resume.py).

The runner clears inherited `CCX_*` switches, reapplies each case's tension
cutoff, and records its thread settings.
The system CPU cap accommodates the larger of assembly and solver requests;
their thread settings remain independently selected. A changed recorded
environment requires a new output root, including cases prepared by an older
runner with a smaller system CPU cap.
Native completion is separate from physical acceptance. Inspect equilibrium,
deformation and material histories.
Splitting adaptive plastic increments can change the answer; the restart
qualification in issue 028
isolates step boundaries on a matched load grid. Checkpoints append every
written step and are retained without pruning. Plan disk space accordingly.

Repeat the orchestration control on both native targets with:

```sh
python3 verify/issue028/check_case_runner.py BINARY_DIRECTORY NEW_OUTPUT
```

This Linux control uses pidfds to interrupt the actual manager and native
process, verifies lease retention, resumes automatically, and compares complete
native state, stress and displacement against an uninterrupted closed-form
elastic unloading control. The separate r160 qualification covers plastic
state preservation.

# Small acceptance checks

Each takes minutes on one core and writes `OUTDIR/result.json`:

- `check_tunnel.py BINARY OUTDIR [PSI ...]`: circular opening (480 CPE8, ψ = 30° and 0),
  relaxation against Newton on the same 20 increments;
- `check_r160_relax.py BINARY OUTDIR`: r160 case-A crop, relaxation against Newton on 20
  matched increments (about 10 minutes);
- `check_limit.py BINARY OUTDIR`: one element past its exact shear strength must stop cleanly.

`relax_flutter.py SNAPSHOT POINT_SO OUT.json` explains why the original local damping never
settled the ψ = 0 opening: on a frozen native-point replay of increment 19 it computes the
spectrum of M⁻¹K at the Newton root (complex flutter pairs) and compares damping rules on the
linearized and the nonlinear problem. Patch 0034's adaptive damping is the default since
2026-12-23; `DAMPING=LOCAL` selects the old rule.
