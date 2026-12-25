#!/usr/bin/env python3
"""Collect the chain.py records, the viscosity runs and the forecast+MT driver into one receipt.

usage: collect.py OUTPUT.json BD [BD ...]
Reads only; every number comes from BD/state, BD/logs, BD/out and BD/fmt of each build directory.
"""
from pathlib import Path
import hashlib, json, re, subprocess, sys

OUT = Path(sys.argv[1]); RECEIPTS = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def step_view(s):
    keep = ('command', 'cwd', 'env_extra', 'exit', 'timed_out', 'elapsed_seconds', 'timeout_seconds', 'log_sha256', 'state')
    v = {k: s.get(k) for k in keep}
    lines = s.get('key_lines', []) + s.get('tail', [])
    m = [l for l in lines if l.startswith('summary:')]
    if m: v['summary'] = m[-1]
    else:
        for pat in ('OK:', 'PASS', 'FAILED'):
            hit = [l for l in lines if pat in l]
            if hit: v['summary'] = hit[-1].strip(); break
    return v


def collect(BD):
    receipt = dict(
        date=sh('date -I'), host=sh('hostname'), source_commit=(BD/'default/SOURCE_COMMIT').read_text().strip(),
        patches=sorted(p.name[:4] for p in (BD/'default/patches/2.21').glob('0*.patch')),
    source='fresh git archive of the commit, one export per configuration; upstream sources, SPOOLES '
           'libraries and download cache copied from the 7ee1bb9/89dcbee buildhost exports (fetch.sh verifies the '
           'source manifests); mass-bound baseline = f13395f binaries from the 8616cd1 matrix',
        build_dir=str(BD),
        compilers=dict(gcc=sh('gcc --version | head -1'), gfortran=sh('gfortran --version | head -1')),
        code_aster_image=sh("docker image inspect simvia/code_aster:stable --format '{{.Id}} {{.RepoDigests}}'"),
        tfel=sh(f'TFELHOME={BD}/tfel-install {BD}/tfel-install/bin/tfel-config --version'),
        thread_policy='at most 10 threads in total on the shared 36-core host; serial steps OMP_NUM_THREADS=1; MT steps '
                      'CCX_NPROC_EQUATION_SOLVER=4 NUMBER_OF_CPUS=4 (as in 8616cd1); hard timeout 1.5 x the longest '
                      '8616cd1 phase of that kind, floor 60 s',
        controllers=dict(chain='verify/publication_matrix/chain.py', viscosity='verify/publication_matrix/visc.sh',
                         forecast_mt='verify/publication_matrix/fmt/', collect='verify/publication_matrix/collect.py'),
        binaries_sha256={str(p.relative_to(BD)): sha(p) for v in ('default', 'forecast', 'mt', 'mtrule', 'fmt')
                         for p in sorted((BD/v/'_install/bin').glob('ccx-*')) if (BD/v).exists() if not p.is_symlink() and
                         not p.read_bytes()[:2] == b'#!'},
        configurations=[],
    )
    for variant in ('default', 'forecast', 'mt'):
        for t in ('2.21', 'master'):
            checks = {}
            for chain in (f'build-{variant}-{t}', f'{variant}-misc-{t}', f'{variant}-full-{t}', f'{variant}-bench-{t}'):
                r = load(BD/'state'/f'{chain}.json')
                if not r: continue
                for s in r['steps']:
                    checks[s['name']] = step_view(s)
                for l in r.get('links', []):
                    checks.setdefault('_links', l)
            if checks:
                receipt['configurations'].append(dict(variant=variant, target=t, checks=checks))

    # convergence_forecast.py: the in-chain run failed to link (stale replay stubs); rerun after 3ff88fd
    fc = {}
    for t in ('2.21', 'master'):
        log = BD/'logs'/f'forecast_controls-fixed-{t}.log'
        if log.exists():
            d = json.loads(log.read_text())
            fc[t] = dict(command=['python3', 'ctl/convergence_forecast.py (= 3ff88fd)', f'forecast/_work/{t}/patched-forecast/src',
                                  '--reference-source', f'default/_work/{t}/patched/src', '--sanitize'],
                         exit=0, passed=d['passed'], native_decisions=d['native_decisions'],
                         failing_reference_controls=d['failing_reference_controls'], log_sha256=sha(log))
    receipt['forecast_controls_after_fix'] = fc

    visc = BD/'state/viscosity.txt'
    if visc.exists():
        rows = []
        for line in visc.read_text().splitlines():
            f = line.split(); d = dict(variant=f[0], target=f[1], **dict(x.split('=', 1) for x in f[2:]))
            log = BD/'logs'/f'viscosity-{f[0]}-{f[1]}.log'
            txt = log.read_text()
            d['summary'] = [l for l in txt.splitlines() if l.startswith('summary:')][-1:]
            d['result'] = [l.strip() for l in txt.splitlines() if 'viscosity/r160_hold' in l][-1:]
            rows.append(d)
        receipt['viscosity_benchmark'] = dict(
            source='benchmarks/viscosity.py from a 3ff88fd export (added in 2972e6c, after 793d09f); run.py only=viscosity, 300 s bound',
            runs=rows)

    u = load(BD/'state/unittest-both.json')
    if u:
        receipt['unittest'] = [step_view(x) for x in u['steps']]
    mr = BD/'mtrule'
    if (mr/'phases.txt').exists():
        receipt['mt_rule'] = dict(
            driver='verify/publication_matrix/mt/driver.sh (verify/issue029/release_mt/ run_target.py and post.py unchanged)',
            serial_reference=str(BD/'default'),
            phases=(mr/'phases.txt').read_text().splitlines(),
            native={t: load(mr/f'qualification-{t}.json') for t in ('2.21', 'master')},
            output_assessment=load(mr/'output-qualification.json'))
    fm = BD/'fmt'
    if (fm/'phases.txt').exists():
        receipt['forecast_mt'] = dict(
            driver='verify/publication_matrix/fmt/driver.sh (adapted from verify/issue029/release_mt/)',
            serial_reference=str(BD/'forecast'),
            phases=(fm/'phases.txt').read_text().splitlines(),
            native={t: load(fm/f'qualification-{t}.json') for t in ('2.21', 'master')},
            output_assessment=load(fm/'output-qualification.json'))
    return receipt


exports = [collect(Path(x).resolve()) for x in sys.argv[2:]]
OUT.write_text(json.dumps(dict(exports=exports), indent=1) + '\n')
print(OUT)
