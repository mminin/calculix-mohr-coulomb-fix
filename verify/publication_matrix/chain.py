#!/usr/bin/env python3
"""Publication-matrix step runner (RELEASING.md step 2), one chain per call.

usage: chain.py BD CHAIN
BD holds the exports default/ forecast/ mt/ fmt/ (git archive of one commit),
baseline/ (f13395f binaries for the mass-bound negative control) and
tfel-install/. Each step runs with a hard timeout (1.5 x its 8616cd1 time,
floor 60 s), in its own process group; the record goes to BD/state/CHAIN.json.
A failed build or setup stops the chain; other failures are recorded and the
chain continues. Launch under systemd-run --user, never nohup.
"""
from pathlib import Path
import hashlib, json, os, signal, subprocess, sys, time
from datetime import datetime, timezone

BD = Path(sys.argv[1]).resolve(); CHAIN = sys.argv[2]
STATE = BD/'state'/f'{CHAIN}.json'; LOGS = BD/'logs'
PY = sys.executable
IMAGE = 'simvia/code_aster@sha256:d8d19ea91989eac0d38195bc5795c54c69f530f7196f53d67697ffa57c9106d5'
TFEL = BD/'tfel-install'
base = {k: v for k, v in os.environ.items()
        if not k.startswith('CCX_') and k not in ('NUMBER_OF_CPUS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'JOBS')}
base.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', ASTER_IMAGE=IMAGE, TFEL_DIR=str(TFEL), TFELHOME=str(TFEL))
base['TFELHOME-5.1.0'] = str(TFEL)
MT = dict(CCX_NPROC_EQUATION_SOLVER='4', NUMBER_OF_CPUS='4')
# 1.5 x the longest 8616cd1 phase of that kind (qualification-8616cd1.json); floor 60 s
LIMIT = dict(build=567, quick=60, verify=90, mass_bound=60, temperature_mass=60, material_library=60,
             constructed_returns=60, constructed_cap_returns=60, forecast_controls=60, full=1130,
             riks=767, benchmarks=3183, external=1971, attempts=515,
             material_point_check=960,  # 640 s in the 0025 expanded qualification (no 8616cd1 phase)
             unittest=1800)
# PUBCHECK_LIMIT_SCALE multiplies every non-build bound (headroom on a contended host); recorded per step
SCALE = float(os.environ.get('PUBCHECK_LIMIT_SCALE', '1'))
LIMIT = {k: (v if k == 'build' else round(v*SCALE)) for k, v in LIMIT.items()}

record = dict(chain=CHAIN, bd=str(BD), host=os.uname().nodename, pid=os.getpid(), limit_scale=SCALE,
              started=datetime.now(timezone.utc).isoformat(), state='running', steps=[])


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save():
    STATE.parent.mkdir(exist_ok=True)
    t = STATE.with_suffix('.tmp'); t.write_text(json.dumps(record, indent=1) + '\n'); t.replace(STATE)


def summary(log):
    lines = [l for l in log.read_text(errors='replace').splitlines() if l.strip()]
    keys = ('summary:', 'OK', 'PASS', 'FAIL', 'passed', 'Error', 'error')
    hit = [l for l in lines if any(k in l for k in keys)]
    return dict(key_lines=hit[-6:], tail=lines[-3:])


def step(name, repo, cmd, kind=None, extra=None, fatal=False):
    kind = kind or name
    limit = LIMIT[kind]
    env = dict(base, **(extra or {}))
    log = LOGS/f'{CHAIN}-{name}.log'
    r = dict(name=name, kind=kind, cwd=str(repo), command=[str(c) for c in cmd], env_extra=extra or {},
             timeout_seconds=limit, log=str(log), state='running')
    record['steps'].append(r); save()
    start = time.monotonic()
    with log.open('w') as out:
        p = subprocess.Popen([str(c) for c in cmd], cwd=repo, env=env, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            code = p.wait(timeout=limit); to = False
        except subprocess.TimeoutExpired:
            to = True; os.killpg(p.pid, signal.SIGTERM)
            try:
                code = p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL); code = p.wait()
    r.update(exit=code, timed_out=to, elapsed_seconds=round(time.monotonic() - start, 1), log_sha256=sha(log),
             state='passed' if code == 0 and not to else 'failed', **summary(log))
    save()
    if fatal and r['state'] != 'passed':
        raise RuntimeError(f'{name}: exit {code}, timeout {to}')
    return r


def link(repo, t, suffix, stock_from):
    """Make the variant answer to the default names, as the 8616cd1 and 89dcbee controllers did."""
    b = repo/'_install/bin'
    for name, dest in ((f'ccx-{t}-patched', f'ccx-{t}-patched{suffix}'),):
        p = b/name
        if p.is_symlink(): p.unlink()
        assert not p.exists(); p.symlink_to(dest)
    s = b/f'ccx-{t}-stock'
    if s.is_symlink(): s.unlink()
    assert not s.exists(); s.symlink_to(stock_from/f'_install/bin/ccx-{t}-stock')
    a = repo/f'_work/{t}/patched'
    if a.is_symlink(): a.unlink()
    assert not a.exists(); a.symlink_to(f'patched{suffix}', target_is_directory=True)
    record.setdefault('links', []).append(dict(target=t, patched=f'ccx-{t}-patched{suffix}', work_patched=f'patched{suffix}',
                                               stock=str(s.resolve()), binary_sha256=sha(b/f'ccx-{t}-patched{suffix}')))
    save()


def misc(repo, t, src, binary, tag):
    """mass bound, temperature control, 0025 material library, its 47-path check and both return fixtures."""
    old = BD/f'baseline/ccx-{t}-patched-f13395f'
    out = BD/'out'; out.mkdir(exist_ok=True)
    step('mass_bound', repo, [PY, 'verify/issue027/check_mass_bound.py', old, binary, out/f'{tag}-mass-{t}'])
    step('temperature_mass', repo, [PY, 'verify/issue027/check_mass_bound.py', old, binary, out/f'{tag}-temperature-{t}', '--temperature'])
    lib = out/f'{tag}-{t}-point.so'
    if step('material_library', repo, [PY, 'verify/abaqus_mc_point.py', 'build', t, src, lib])['state'] == 'passed':
        step('constructed_returns', repo, [PY, 'verify/issue024/constructed_returns.py', lib, out/f'{tag}-{t}-constructed.json', '--rotations', '--tangents'])
        step('constructed_cap_returns', repo, [PY, 'verify/issue024/constructed_returns.py', lib, out/f'{tag}-{t}-constructed-cap.json',
                                               '--rotations', '--tangents', '--fixture', 'tests/data/issue024-constructed-cap-returns.json'])
        step('material_point_check', repo, [PY, 'verify/abaqus_mc_point.py', 'check', lib, '--json', out/f'{tag}-{t}-point-check.json'])


def bench(repo, t, tag, extra=None):
    step('riks', repo, ['sh', 'scripts/benchmarks.sh', t, 'only=riks,riks_restart,riks_plateau,riks_arch,riks_footing'], extra=extra)
    step('benchmarks', repo, ['sh', 'scripts/benchmarks.sh', t], extra=extra)
    step('external', repo, ['sh', 'scripts/benchmarks.sh', t, 'only=aster,aster_tunnel,mfront'], extra=extra)
    step('attempts', repo, [PY, 'verify/issue027/check_attempts.py', repo/f'_install/bin/ccx-{t}-patched',
                            BD/'out'/f'{tag}-attempts-{t}', '200', '2000'], extra=extra)


D, F, M = BD/'default', BD/'forecast', BD/'mt'
try:
    save()
    kind, t = CHAIN.rsplit('-', 1)
    assert t in ('2.21', 'master', 'both')
    if kind == 'build-default':
        step('build', D, ['sh', 'scripts/build.sh', t, '--stock'], extra=dict(JOBS='2'), fatal=True)
    elif kind == 'build-forecast':
        step('build', F, ['sh', 'scripts/build.sh', t, '--forecast'], extra=dict(JOBS='2'), fatal=True)
    elif kind == 'build-mt':
        step('build', M, ['sh', 'scripts/build.sh', t, '--mt'], extra=dict(JOBS='2'), fatal=True)
        link(M, t, '-mt', D)
    elif kind == 'default-misc':
        step('quick', D, ['sh', 'scripts/test.sh', t]); step('verify', D, ['sh', 'scripts/verify.sh', t])
        misc(D, t, D/f'_work/{t}/patched/src', D/f'_install/bin/ccx-{t}-patched', 'default')
    elif kind == 'default-full':
        step('full', D, ['sh', 'scripts/test.sh', t, '--full'])
    elif kind == 'default-bench':
        bench(D, t, 'default')
    elif kind == 'forecast-full':
        link(F, t, '-forecast', D)
        step('quick', F, ['sh', 'scripts/test.sh', t]); step('verify', F, ['sh', 'scripts/verify.sh', t])
        step('forecast_controls', F, [PY, 'verify/convergence_forecast.py', F/f'_work/{t}/patched-forecast/src',
                                      '--reference-source', D/f'_work/{t}/patched/src', '--sanitize'])
        step('full', F, ['sh', 'scripts/test.sh', t, '--full'])
        misc(F, t, F/f'_work/{t}/patched-forecast/src', F/f'_install/bin/ccx-{t}-patched-forecast', 'forecast')
    elif kind == 'forecast-bench':
        bench(F, t, 'forecast')
    elif kind == 'mt-bench':
        bench(M, t, 'mt', extra=MT)
    elif kind == 'mt-misc':
        # relaxation controls (0034 changes *STATIC,RELAXATION) through the MT binary, 4 solver threads
        old = BD/f'baseline/ccx-{t}-patched-f13395f'; out = BD/'out'; out.mkdir(exist_ok=True)
        binary = M/f'_install/bin/ccx-{t}-patched-mt'
        step('mass_bound', M, [PY, 'verify/issue027/check_mass_bound.py', old, binary, out/f'mt-mass-{t}'], extra=MT)
        step('temperature_mass', M, [PY, 'verify/issue027/check_mass_bound.py', old, binary, out/f'mt-temperature-{t}', '--temperature'], extra=MT)
    elif kind == 'unittest':
        step('unittest', D, [PY, '-m', 'unittest', 'discover', '-s', 'tests'])
    else:
        raise SystemExit(f'unknown chain {CHAIN}')
    record['state'] = 'completed' if all(s['state'] == 'passed' for s in record['steps']) else 'completed_with_failures'
except BaseException as e:
    record.update(state='aborted', error=f'{type(e).__name__}: {e}')
    raise
finally:
    record['finished'] = datetime.now(timezone.utc).isoformat(); save()
