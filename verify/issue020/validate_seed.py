"""Validate the pinned crop's seed as a private native initial correction.

Requires the separate issue-021 actual-correction build (32-bit 2.21). Copies
its archive, replaces only nonlingeo.o and retains the installed solver. The
enabled hook substitutes the first correction of attempt ONE (native icutb=0).
The original input, material and all acceptance checks stay in force. Disabled
and unmodified-binary controls must have identical STA/CVG histories.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_plane_replay import digest
from newton_stall import Snapshot
from run_small import assess, atomic
from small_reproducer import FIXTURE, FIXTURE_SHA256, compact, profile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'issue029'))
from compare_fields import read_fields


SPOOL = """            }else{
\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);
            }"""
HOOK = """              {
                const char *enabled=getenv("CCX_DIAG_SEED_ENABLE");
                if(enabled&&strcmp(enabled,"1")==0&&*istep==1&&iinc==1&&icutb==0&&iit==1){
                  if(neq[0]!=1154){fprintf(stderr,"diagnostic seed layout mismatch\\n");exit(87);}
                  for(ITG k=0;k<1154;k++)b[k]=diagnostic_seed[k];
                  printf(" DIAGNOSTIC: substituted original-physics initial correction only\\n");fflush(stdout);
                }
              }
"""


def instrument(text):
    include = '#include "CalculiX.h"'
    if text.count(SPOOL) != 1 or text.count(include) != 1:
        raise ValueError('expected exactly one supported private 2.21 driver hook')
    return text.replace(include, include+'\n#include <string.h>\n#include "seed.h"').replace(
        SPOOL, SPOOL[:-len('            }')]+HOOK+'            }')


def check_seed(directory, input_path):
    receipt = json.loads((directory/'results.json').read_text()); report = receipt['continuation']
    if (receipt['input_sha256'] != digest(input_path) or receipt['seed_sha256'] != digest(directory/'seed.bin')
            or not all(report.get(k) is True for k in ('original_physics_root_found',
                       'accepted_history_unchanged', 'original_constants_restored'))
            or not 0 <= report['final_residual_inf'] < .01
            or not all(np.isfinite(v) and v <= 1e-6 for v in report['yield_check'].values())):
        raise ValueError('seed does not certify the original-physics diagnostic root')
    correction = np.fromfile(directory/'seed.bin', dtype='<f8')
    if correction.shape != (1154,) or not np.isfinite(correction).all():
        raise ValueError('expected 1154 finite seed corrections')
    root = np.load(directory/'root.npz')
    if not np.array_equal(root['correction'], correction):
        raise ValueError('root archive does not match seed corrections')
    return receipt, correction


def compare_root(directory, seed, snapshot):
    root = np.load(seed/'root.npz'); s = Snapshot(snapshot); m = s.meta
    # The pinned compact input's original nodes retain native labels 1..623.
    co = s.read('co', (m['nk'], 3)); dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
    roots = {(*co[node, :2], dof): int(dofs[node, dof+1]-1)
             for node, dof in zip(*np.where(dofs[:, 1:3] > 0))}
    initial = s.read('vold', (m['nk'], m['mt']))[:623, 1:4].copy()
    for node in range(623):
        for dof in range(2):
            index = roots.get((*co[node, :2], dof))
            if index is not None:
                initial[node, dof] += root['correction'][index]
    fields, unsupported = read_fields(directory/'job.dat')
    if unsupported or len(fields) != 3:
        raise ValueError('expected one complete native field frame')
    result = {}
    for title, ids, values in fields:
        if title.startswith('displacements '):
            expected = initial[[key[0]-1 for key in ids]]; floor = 1e-12; name = 'displacement'
        elif title.startswith('stresses '):
            expected = np.array([root['stress'][e-1, p-1] for e, p in ids]); floor = 1e-4; name = 'stress'
        elif title.startswith('equivalent plastic strain '):
            expected = np.array([[root['state'][e-1, p-1, 0]] for e, p in ids]); floor = 1e-12; name = 'peeq'
        else:
            raise ValueError('unexpected native field')
        # Native DAT writes six digits after the decimal in scientific form.
        exponent = np.floor(np.log10(np.maximum(abs(values), np.finfo(float).tiny)))
        allowance = .50001*10.**(exponent-6)+floor
        error = abs(values-expected)
        if values.shape != expected.shape or not np.isfinite(error).all() or np.any(error > allowance):
            raise ValueError(f'native {name} does not match the original-physics seed root')
        result[name] = dict(values=int(values.size), maximum_absolute_error=float(np.max(error)),
                            numerical_floor=floor, matches_printed_precision=True)
    return result


def run(args):
    source, output, spooles = (p.resolve() for p in (args.source, args.output, args.spooles))
    seed_receipt, correction = check_seed(args.seed, args.input)
    if any(digest(args.snapshot/name) != expected for name, expected in
           seed_receipt['base_audit']['captured_files_sha256'].items()):
        raise ValueError('snapshot does not match the seed generation capture')
    if (not np.isfinite(args.timeout) or args.timeout <= 0
            or b'CCX_REQUIRE_ACTUAL_CORRECTION' not in (source/'ccx_2.21').read_bytes()):
        raise ValueError('private actual-correction binary and positive timeout required')
    output.mkdir(parents=True, exist_ok=False); build = output/'build'; build.mkdir()
    (build/'seed.h').write_text('static const double diagnostic_seed[1154]={\n'+
                               ',\n'.join(float(x).hex() for x in correction)+'\n};\n')
    (build/'nonlingeo.c').write_text(instrument((source/'nonlingeo.c').read_text()))
    archive = build/'ccx_2.21.a'; shutil.copyfile(source/'ccx_2.21.a', archive)
    compile_command = shlex.split(os.environ.get('CC', 'cc'))+[
        '-O2', '-DARCH=Linux', '-DSPOOLES', '-DARPACK', '-DMATRIXSTORAGE', '-DNETWORKOUT',
        '-I', str(source), '-I', str(spooles), '-c', str(build/'nonlingeo.c'), '-o', str(build/'nonlingeo.o')]
    subprocess.run(compile_command, check=True, capture_output=True)
    subprocess.run(['ar', 'r', str(archive), str(build/'nonlingeo.o')], check=True, capture_output=True)
    binary = build/'ccx-seeded'
    link_command = ['gfortran', '-O2', '-o', str(binary), str(source/'ccx_2.21.o'), str(archive),
                    str(spooles/'spooles.a'), '-larpack', '-llapack', '-lblas', '-lpthread', '-lm', '-lc', '-fopenmp']
    subprocess.run(link_command, check=True, capture_output=True)
    receipt = output/'results.json'
    report = dict(scope=__doc__, state='running', seed_receipt_sha256=digest(args.seed/'results.json'),
        input_sha256=digest(args.input), tool_sha256=digest(__file__), binary_sha256=digest(binary),
        original_binary_sha256=digest(source/'ccx_2.21'), original_archive_sha256=digest(source/'ccx_2.21.a'),
        generated_driver_sha256=digest(build/'nonlingeo.c'), seed_header_sha256=digest(build/'seed.h'),
        compile_command=compile_command, link_command=link_command, wall_bound_per_case_seconds=args.timeout,
        runs=[], full_original_model_accepted=False)
    atomic(receipt, report)
    held = args.input.read_text()
    cases = [('enabled', binary, held), ('disabled', binary, held), ('original', source/'ccx_2.21', held)]
    if args.include_ramp:
        if digest(FIXTURE) != FIXTURE_SHA256:
            raise ValueError('pinned ramp fixture changed')
        ramp = profile(compact(FIXTURE.read_text())[0])
        cases += [('ramp-enabled', binary, ramp), ('ramp-original', source/'ccx_2.21', ramp)]
    for name, solver, text in cases:
        directory = output/name; directory.mkdir(); (directory/'job.inp').write_text(text)
        env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
        env.update(CCX_MC_TCUT_RATIO='.2840254', CCX_REQUIRE_ACTUAL_CORRECTION='1', OMP_NUM_THREADS='1',
                   NUMBER_OF_CPUS='1', OPENBLAS_NUM_THREADS='1', CCX_NPROC_EQUATION_SOLVER='1',
                   GFORTRAN_UNBUFFERED_ALL='1')
        if name in ('enabled', 'ramp-enabled'):
            env['CCX_DIAG_SEED_ENABLE'] = '1'
        started = time.monotonic()
        with (directory/'job.log').open('w') as log:
            child = subprocess.Popen([str(solver), '-i', 'job'], cwd=directory, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                code = child.wait(timeout=args.timeout); timed_out = False
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(child.pid, signal.SIGKILL); code = child.wait(); timed_out = True
            except BaseException:
                import signal
                os.killpg(child.pid, signal.SIGKILL); child.wait()
                raise
        entry = dict(case=name, native_exit=code, timeout=timed_out, elapsed_seconds=time.monotonic()-started)
        report['runs'].append(entry)
        entry['assessment'] = assess(directory, code, timed_out,
                                     'newton-ramp' if name.startswith('ramp-') else 'newton-hold', text)
        if entry['assessment']['accepted_history']['loose_count']:
            raise ValueError('native solve accepted oversized corrections')
        entry['artifacts_sha256'] = {p.name: digest(p) for p in directory.iterdir() if p.is_file()}
        atomic(receipt, report)
    report['disabled_history_identical'] = all((output/'disabled'/name).read_bytes() ==
        (output/'original'/name).read_bytes() for name in ('job.sta', 'job.cvg'))
    if report['runs'][0]['native_exit'] != 0 or not report['disabled_history_identical']:
        raise ValueError('seeded native solve or disabled-history control failed')
    report['root_field_comparison'] = compare_root(output/'enabled', args.seed, args.snapshot)
    if args.include_ramp:
        ramp_run = next(r for r in report['runs'] if r['case'] == 'ramp-enabled')
        if ramp_run['native_exit'] != 0:
            raise ValueError('seeded ramped crop did not complete')
        report['ramped_crop_completed'] = True
    report['state'] = 'completed'; atomic(receipt, report)
    print('Original-physics seeded native crop completed; disabled history control and complete root fields match.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'output', 'seed', 'input', 'snapshot', 'spooles'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--include-ramp', action='store_true',
                        help='also compare seeded and original ramped crop outcomes')
    args = parser.parse_args(); existed = args.output.exists()
    try:
        run(args)
    except BaseException as error:
        receipt = args.output/'results.json'
        if not existed and receipt.is_file():
            report = json.loads(receipt.read_text())
            report.update(state='failed', error=type(error).__name__+': '+str(error))
            atomic(receipt, report)
        raise
