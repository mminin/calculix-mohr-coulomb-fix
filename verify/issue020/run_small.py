#!/usr/bin/env python3
"""Run the compact excavation reproducer sequentially with hard per-case bounds.

Native convergence, recognized convergence stops and invalid experiments are
reported separately. A valid reproducer run is not a passing excavation solve.
No installed solver, existing run directory or original large job is modified.
"""
import argparse
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np

from small_reproducer import build, blocks, data, keyword
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'verify/issue021'))
from accepted_history import audit
sys.path.insert(0, str(ROOT/'verify/issue029'))
from compare_fields import read_fields
sys.path.insert(0, str(ROOT/'verify/issue028'))
from check_r160_restart import fields, displacements

DEFAULT_CASES = ('newton-ramp','newton-hold','relaxation-ramp-20','relaxation-ramp-200',
                 'relaxation-hold-20','relaxation-hold-200','elastic-control')
CASES = DEFAULT_CASES+('relaxation-ramp-2000','relaxation-hold-2000','elastic-newton-control',
                       'elastic-native-arc-control')
RELAX = re.compile(r'relaxation: step (\d+) increment (\d+) (\d+) pseudo-steps, unbalanced ratio (\S+) \((.*?)[;)]')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, report):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def accepted_rows(text):
    rows = []
    for line in text.splitlines():
        f = line.split()
        if not f or not f[0].isdigit(): continue
        if len(f) != 7: raise ValueError('malformed STA row')
        if f[2].endswith('U') and f[2][:-1].isdigit(): continue
        if not all(s.isdigit() for s in f[:4]): raise ValueError('malformed accepted STA row')
        if any(not Decimal(s.replace('D','E')).is_finite() for s in f[4:]):
            raise ValueError('nonfinite STA time')
        rows.append(f)
    return rows


def printed_fields(path, accepted, nodes, elements, nip):
    output, unsupported = read_fields(path)
    if unsupported: raise ValueError('unassessed or empty printed field')
    wanted = {'displacements': {(n,) for n in nodes},
              'stresses': {(e,p) for e in elements for p in range(1,nip+1)},
              'equivalent plastic strain': {(e,p) for e in elements for p in range(1,nip+1)}}
    widths = {'displacements':3,'stresses':6,'equivalent plastic strain':1}
    counts = {k:0 for k in wanted}; previous_pe = None
    for title, ids, values in output:
        kind = next((k for k in wanted if title.startswith(k+' (')), None)
        if kind is None: raise ValueError('unexpected printed quantity')
        index = counts[kind]
        if index >= len(accepted): raise ValueError('field has no accepted STA state')
        if (len(ids) != len(wanted[kind]) or set(ids) != wanted[kind]
                or values.shape != (len(ids), widths[kind]) or not np.isfinite(values).all()):
            raise ValueError('incomplete, repeated or nonfinite printed field')
        actual = Decimal(title.split()[-1]); expected = Decimal(accepted[index][4])
        rounding = (Decimal(1).scaleb(actual.as_tuple().exponent)+
                    Decimal(1).scaleb(expected.as_tuple().exponent))/2
        if abs(actual-expected) > rounding: raise ValueError('field time differs from accepted STA time')
        if kind == 'equivalent plastic strain':
            ordered = values[np.argsort([e*nip+p for e,p in ids]),0]
            if np.min(ordered)<0 or (previous_pe is not None and np.min(ordered-previous_pe)<-1e-10):
                raise ValueError('negative or decreasing accepted PEEQ')
            previous_pe = ordered
        counts[kind] += 1
    if any(count != len(accepted) for count in counts.values()):
        raise ValueError('missing complete fields for an accepted state')
    return dict(frames=counts, all_printed_accepted_fields_complete_and_finite=True)


def relaxation_history(log, accepted, ratio, budget):
    last, records, current = {}, [], None
    for line in log.splitlines():
        inc = re.match(r'\s*increment (\d+) attempt (\d+)', line)
        if inc: current = tuple(map(int, inc.groups()))
        match = RELAX.search(line)
        if not match: continue
        step, increment, steps = map(int, match.group(1,2,3))
        value = float(match[4]); label = match[5]
        if current is None or increment != current[0] or not math.isfinite(value) or value < 0 or not 0<steps<=budget:
            raise ValueError('invalid native relaxation history')
        key = (step,increment,current[1])
        if key in last: raise ValueError('relaxation repeated within an attempt')
        record = dict(step=step, increment=increment, attempt=current[1], pseudo_steps=steps,
                      unbalanced_ratio=value, outcome=label)
        last[key] = record; records.append(record)
    if not records: raise ValueError('no native relaxation evidence')
    for row in accepted:
        key = tuple(map(int,row[:3])); record = last.get(key)
        if record is None or record['outcome']!='equilibrium' or record['unbalanced_ratio']>ratio*1.000001:
            raise ValueError('accepted relaxation state lacks equilibrium evidence')
    return records


def assess(directory, native_exit, timed_out, case, input_text):
    if timed_out or native_exit not in (0,201): raise ValueError('native timeout or unexpected exit')
    log = (directory/'job.log').read_text(); sta = (directory/'job.sta').read_text()
    accepted = accepted_rows(sta)
    result = dict(native_outcome='converged' if native_exit==0 else 'convergence_stop',
                  accepted_history=audit((directory/'job.cvg').read_text(),sta,allow_empty=True),
                  full_original_model_accepted=False)
    if native_exit == 201:
        errors = [line.strip() for line in log.splitlines() if line.strip().startswith('*ERROR')]
        if not errors or not errors[-1].startswith(('*ERROR: too many cutbacks',
                '*ERROR: increment size smaller than minimum','*ERROR: too many iterations needed',
                '*ERROR: solution seems to diverge;')):
            raise ValueError('unrecognized native failure; not a convergence stop')
        result['fatal_diagnostic'] = errors[-1]
    static = next((c,r) for c,r in blocks(input_text) if keyword(c)=='*STATIC')
    period = Decimal(data(static[1])[0].split(',')[1].strip())
    if native_exit == 0:
        if not accepted: raise ValueError('exit zero without accepted states')
        end = Decimal(accepted[-1][5]); half = Decimal(1).scaleb(end.as_tuple().exponent)/2
        if abs(end-period)>half: raise ValueError('exit zero before complete small step')
    elastic = case.startswith('elastic-')
    result['fields'] = printed_fields(directory/'job.dat',accepted,
        range(5,9) if elastic else range(1,624), range(1,2) if elastic else range(1,181), 8 if elastic else 27)
    if 'RELAXATION' in static[0].upper():
        ratio = 1e-8 if elastic else 1e-5
        budget = 2000 if elastic else int(case.rsplit('-',1)[1])
        result['relaxation_attempts'] = relaxation_history(log,accepted,ratio,budget)
    if elastic:
        if native_exit: raise ValueError('positive elastic control failed')
        state, stress = fields(directory/'job.rout'); u = displacements(directory/'job.rout')
        if not all(np.isfinite(a).all() for a in (state,stress,u)):
            raise ValueError('nonfinite elastic checkpoint fields')
        reference = np.zeros_like(stress.reshape(-1,6)); reference[:,4] = .5
        result['closed_form'] = dict(stress_max_error=float(abs(stress.reshape(-1,6)-reference).max()),
                top_u_max_error=float(abs(u[4:8,0]+.00175).max()), plastic_state_max=float(abs(state).max()))
        if (result['closed_form']['stress_max_error']>1e-7 or result['closed_form']['top_u_max_error']>1e-8
                or result['closed_form']['plastic_state_max']>1e-12):
            raise ValueError('elastic closed-form fields changed')
    return result


def run(binary, output, cases=DEFAULT_CASES, timeout=60., actual_correction=False, line_search=False,
        native_arc=False):
    binary = binary.resolve(); output = output.resolve()
    if not binary.is_file() or not os.access(binary,os.X_OK): raise ValueError('executable binary required')
    if not math.isfinite(timeout) or timeout<=0: raise ValueError('positive finite wall bound required')
    if not cases or any(c not in CASES for c in cases): raise ValueError('unknown or empty case selection')
    if actual_correction and b'CCX_REQUIRE_ACTUAL_CORRECTION' not in binary.read_bytes():
        raise ValueError('binary lacks the private actual-correction candidate')
    if native_arc:
        if line_search or any(not c.startswith('newton-') and c!='elastic-native-arc-control' for c in cases):
            raise ValueError('native-arc probe requires supported Newton cases without separate line search')
        if any(flag not in binary.read_bytes() for flag in
               (b'CCX_MC_RESIDUAL_ARC',b'CCX_REQUIRE_ACTUAL_CORRECTION')):
            raise ValueError('binary lacks the private native-arc/correction candidate')
    if 'elastic-native-arc-control' in cases and not native_arc:
        raise ValueError('native-arc control requires explicit native_arc=True')
    if line_search:
        if any(not c.startswith('newton-') and c!='elastic-newton-control' for c in cases):
            raise ValueError('line-search probe requires Newton cases only')
        if b'CCX_MC_LINE_SEARCH' not in binary.read_bytes():
            raise ValueError('binary lacks the optional MC line search')
    output.mkdir(parents=True,exist_ok=False)
    model = build(output/'inputs')
    report = dict(scope=__doc__,state='running',controller_pid=os.getpid(),binary=str(binary),binary_sha256=sha(binary),
        wall_bound_per_case_seconds=timeout,model=model,runs=[],full_original_model_accepted=False)
    receipt = output/'results.json'; process = None
    try:
        atomic(receipt,report)
        for case in dict.fromkeys(cases):
            text = ((ROOT/'tests/data/issue027-elastic-unloading.inp').read_text() if case.startswith('elastic-')
                    else (output/'inputs'/f'{case}.inp').read_text())
            if case in ('elastic-newton-control','elastic-native-arc-control'):
                if text.count('1.,0.\n1.1,1.')!=1: raise ValueError('elastic control material fixture changed')
                material='100.,0.\n100.,1.' if native_arc else '100.,0.\n110.,1.'
                text=text.replace('1.,0.\n1.1,1.',material)
                text=re.sub(r'^\*STATIC,RELAXATION[^\n]*','*STATIC',text,flags=re.M)
            directory = output/case; directory.mkdir(); (directory/'job.inp').write_text(text)
            env = {k:v for k,v in os.environ.items() if not k.startswith('CCX_')}
            env.update(OMP_NUM_THREADS='1',NUMBER_OF_CPUS='1',OPENBLAS_NUM_THREADS='1',
                       CCX_NPROC_EQUATION_SOLVER='1',OMP_WAIT_POLICY='PASSIVE',GFORTRAN_UNBUFFERED_ALL='1')
            if not case.startswith('elastic-'): env['CCX_MC_TCUT_RATIO']='0.2840254'
            if actual_correction: env['CCX_REQUIRE_ACTUAL_CORRECTION']='1'
            if native_arc: env.update(CCX_MC_RESIDUAL_ARC='1',CCX_REQUIRE_ACTUAL_CORRECTION='1')
            if line_search: env['CCX_MC_LINE_SEARCH']='1'
            entry = dict(case=case,state='running',input_sha256=sha(directory/'job.inp'),
                         environment={k:v for k,v in env.items() if k.startswith(('CCX_','OMP_'))
                                      or k in ('NUMBER_OF_CPUS','OPENBLAS_NUM_THREADS','GFORTRAN_UNBUFFERED_ALL')})
            report['runs'].append(entry); atomic(receipt,report); start = time.monotonic()
            with (directory/'job.log').open('x') as log:
                process = subprocess.Popen([str(binary),'-i','job'],cwd=directory,env=env,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                entry['native_pid'] = process.pid; atomic(receipt,report)
                try: code = process.wait(timeout=timeout); timed_out = False
                except subprocess.TimeoutExpired:
                    timed_out = True; os.killpg(process.pid,signal.SIGTERM)
                    try: code = process.wait(timeout=5)
                    except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); code=process.wait()
            entry.update(native_exit=code,timeout=timed_out,elapsed_seconds=time.monotonic()-start)
            try:
                entry['assessment'] = assess(directory,code,timed_out,case,text)
                if line_search:
                    events=re.findall(r'MC residual line search: step (\d+) inc (\d+) it (\d+) alpha (\S+) merit (\S+) -> (\S+) (accepted|cutback)',
                                      (directory/'job.log').read_text())
                    entry['assessment']['line_search'] = dict(backtracked_iterations=len(events),
                        smallest_logged_alpha=min((float(e[3]) for e in events),default=None),
                        failed_searches=sum(e[6]=='cutback' for e in events))
                if (actual_correction or native_arc) and entry['assessment']['accepted_history']['loose_count']:
                    raise ValueError('actual-correction candidate accepted an above-limit correction')
                entry.update(state='assessed',experiment_valid=True)
            except (ValueError,OSError) as error:
                entry.update(state='invalid_experiment',experiment_valid=False,error=str(error))
            entry['artifacts_sha256'] = {p.name:sha(p) for p in directory.iterdir() if p.is_file()}
            atomic(receipt,report)
            print(f"{case}: native exit {code}, {entry['elapsed_seconds']:.2f}s, {entry['state']}",flush=True)
        report['experiment_valid'] = all(e['experiment_valid'] for e in report['runs'])
        report['all_small_cases_converged'] = all(e['native_exit']==0 and not e['timeout'] for e in report['runs'])
        report['state'] = 'completed'; atomic(receipt,report)
        return 0 if report['experiment_valid'] else 1
    except BaseException as error:
        if process and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
        report.update(state='failed_or_interrupted',error=str(error) or type(error).__name__)
        atomic(receipt,report); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path); parser.add_argument('output',type=Path)
    parser.add_argument('--case',action='append',choices=CASES)
    parser.add_argument('--timeout',type=float,default=60.)
    parser.add_argument('--actual-correction',action='store_true')
    parser.add_argument('--line-search',action='store_true',help='explicit MC backtracking probe; Newton profiles only')
    parser.add_argument('--native-arc',action='store_true',help='private native residual-arc probe; Newton profiles only')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    sys.exit(run(args.binary,args.output,args.case or DEFAULT_CASES,args.timeout,args.actual_correction,args.line_search,args.native_arc))
