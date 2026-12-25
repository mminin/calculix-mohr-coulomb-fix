#!/usr/bin/env python3
"""Run checkpointed excavation cases sequentially, or resume managed attempts.

Inputs are INPUT_ROOT/CASE/lc.inp. Supply a verified binary explicitly. The last
static step becomes RELAXATION and is split into checkpointed steps. Existing
managed cases require identical source, prepared input, binary and environment.
Unmanaged directories are retained and rejected. Each invocation makes at most
one native attempt per case; failed or timed-out attempts need a new invocation.
Native completion still requires separate physical field/history acceptance.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'verify/issue028'))
import resume

CASES={'A_W800_D50_k01_staged':'.2840254','B_W800_D100_k01_staged':'.2833651',
       'C_W800_D200_k01_staged':'.2807956','D_W1000_D100_k01_eps-3e-4':'.2833651',
       'issue015_assoc':'.2807956'}


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prepare(text,parts):
    if parts<1:raise ValueError('parts must be positive')
    lines=text.splitlines();cards=[re.sub(r'\s+','',s).upper() for s in lines]
    if any(c.startswith('*INCLUDE') or (c.startswith('*RESTART,') and 'READ' in c.split(',')) for c in cards):
        raise ValueError('runner requires fresh self-contained static source decks')
    starts=[i for i,c in enumerate(cards) if c.split(',')[0]=='*STEP']
    ends=[i for i,c in enumerate(cards) if c=='*ENDSTEP']
    if not starts or len(starts)!=len(ends):raise ValueError('unbalanced static steps')
    for a,b in zip(starts,ends):
        static=[i for i in range(a,b) if cards[i].split(',')[0]=='*STATIC']
        if len(static)!=1:raise ValueError('runner supports static steps only')
        if a==starts[-1]:
            i=static[0]
            if any(x in cards[i].split(',') for x in ('STABILIZE','RIKS')):
                raise ValueError('cannot convert stabilization or Riks to relaxation')
            if 'RELAXATION' not in cards[i].split(','):lines[i]=lines[i].rstrip().rstrip(',')+', RELAXATION'
    # Constant loads may carry between steps, but an implicitly ramped change
    # cannot be split without changing its timing. Compare unamplified rows
    # with the preceding explicitly defined constants.
    constants={};kind=None;amplified=False;in_release=False
    for i,line in enumerate(lines):
        c=cards[i]
        if i==starts[-1]:in_release=True
        if c.startswith('*'):
            if c.startswith('**'):continue
            tokens=c.split(',');kind=tokens[0];amplified=any(x.startswith('AMPLITUDE=') for x in tokens)
            if kind=='*INITIALCONDITIONS' and 'TYPE=TEMPERATURE' in tokens:kind='*TEMPERATURE'
            if kind in ('*CLOAD','*DLOAD','*TEMPERATURE') and in_release and 'OP=NEW' in tokens:
                raise ValueError('release OP=NEW requires a separately checked load path')
            if not in_release and 'OP=NEW' in tokens:
                constants={key:value for key,value in constants.items() if key[0]!=kind}
            continue
        if kind not in ('*CLOAD','*DLOAD','*TEMPERATURE') or not line.strip():continue
        row=tuple(x.strip().upper() for x in line.split(',') if x.strip())
        key=(kind,*row[:1 if kind=='*TEMPERATURE' else 2])
        values=tuple(str(resume.number(v).normalize()) for v in row[1 if kind=='*TEMPERATURE' else 2:])
        if in_release and not amplified and constants.get(key)!=values:
            raise ValueError('changing release loads require explicit amplitudes')
        if not in_release:
            if amplified:constants.pop(key,None)
            else:constants[key]=values
    # The splitter must own the write frequency; an older WRITE card must not
    # override it later in the same step.
    lines=[line for i,line in enumerate(lines) if not (starts[-1]<i<ends[-1]
           and cards[i].startswith('*RESTART,') and 'WRITE' in cards[i].split(','))]
    with tempfile.TemporaryDirectory(prefix='ccx-cases-') as temporary:
        src=Path(temporary)/'source.inp';out=Path(temporary)/'split.inp'
        src.write_text('\n'.join(lines)+'\n')
        subprocess.run([sys.executable,str(ROOT/'verify/issue028/split_release.py'),str(src),str(out),str(parts)],
                       check=True,capture_output=True,text=True)
        prepared=out.read_text()
    try:resume.plan(prepared,'')
    except resume.NoCompletedStep:pass
    return prepared


@contextmanager
def lease(output):
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.case-runner.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('another runner or native child still holds this output directory')
        yield lock.fileno()


def environment(ratio,threads,solver_threads):
    env={k:v for k,v in os.environ.items() if not k.startswith('CCX_')}
    env.update(CCX_MC_TCUT_RATIO=ratio,CCX_NPROC_EQUATION_SOLVER=str(solver_threads),
               NUMBER_OF_CPUS=str(max(threads,solver_threads)),OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS='1',
               OMP_WAIT_POLICY='PASSIVE',GFORTRAN_UNBUFFERED_ALL='1')
    return env


def signature(env):
    return {k:v for k,v in env.items() if k.startswith(('CCX_','OMP_')) or k in
            ('NUMBER_OF_CPUS','OPENBLAS_NUM_THREADS','GFORTRAN_UNBUFFERED_ALL')}


def stop(process):
    if process.poll() is not None:return
    os.killpg(process.pid,signal.SIGTERM)
    try:process.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()


def completed(directory,attempt):
    job=attempt['job']
    try:resume.plan((directory/f'{job}.inp').read_text(),(directory/f'{job}.sta').read_text())
    except resume.AllStepsComplete as result:step=result.step
    else:raise ValueError('native exit 0 without complete accepted steps')
    steps=resume.checkpoint_steps(directory/f'{job}.rout')
    if step not in steps:raise ValueError('final accepted step is missing from native checkpoint')
    required=('inp','sta','rout','log')
    optional=tuple(s for s in ('dat','frd','cvg') if (directory/f'{job}.{s}').exists())
    return {suffix:resume.sha256(directory/f'{job}.{suffix}') for suffix in required+optional}


def run_case(name,source_text,prepared,binary,output,env,parts,timeout,lock_fd,prepare_only=False):
    directory=output/name;path=directory/'case.json'
    identity=dict(schema=1,case=name,source_sha256=digest(source_text),prepared_sha256=digest(prepared),
                  binary_sha256=resume.sha256(binary),environment=signature(env),parts=parts)
    if path.exists():
        record=json.loads(path.read_text())
        if any(record.get(k)!=v for k,v in identity.items()):raise ValueError(f'{name}: source, binary or environment differs from managed run')
        if resume.sha256(directory/'prepared.inp')!=identity['prepared_sha256']:raise ValueError('prepared input changed')
    else:
        if directory.exists() and any(directory.iterdir()):raise ValueError(f'{name}: unmanaged run directory retained; inspect it with the resume helper')
        directory.mkdir(exist_ok=True);(directory/'prepared.inp').write_text(prepared)
        record=dict(identity,state='prepared',attempts=[]);atomic_json(path,record)
    if prepare_only:return 0
    tracked={a['job'] for a in record['attempts']}
    if any(Path(job).name!=job or job in ('','.','..') for job in tracked):raise ValueError('invalid managed job identity')
    for artifact in directory.iterdir():
        if artifact.suffix in ('.sta','.rout','.rin','.frd','.dat','.cvg','.12d') and artifact.stem not in tracked:
            raise ValueError('untracked native outputs retained; do not start another solver here')
    if record['state']=='native_completed':
        last=record['attempts'][-1]
        if completed(directory,last)!=last['artifacts']:raise ValueError('completed run artifacts changed')
        return 0
    for old in record['attempts']:
        if old['state']=='running':old['state']='interrupted_exit_unknown'
    candidate=None;had_checkpoint=False
    for old in reversed(record['attempts']):
        job=old['job'];inp=directory/f'{job}.inp'
        if inp.exists() and resume.sha256(inp)!=old['input_sha256']:raise ValueError('previous attempt input changed')
        checkpoint=directory/f'{job}.rout';sta=directory/f'{job}.sta'
        if not checkpoint.exists():continue
        had_checkpoint=True
        if not sta.exists():continue
        try:steps=resume.checkpoint_steps(checkpoint)
        except ValueError:continue
        for step in sorted(set(steps),reverse=True):
            try:k,remaining=resume.plan(inp.read_text(),sta.read_text(),max_step=step)
            except (resume.NoCompletedStep,resume.AllStepsComplete):continue
            if k in steps:candidate=(job,k,remaining);break
        if candidate:break
    if had_checkpoint and candidate is None:
        raise ValueError('no usable incomplete restart found; checkpoints and attempts retained for review')
    index=len(record['attempts'])+1;job='lc' if index==1 else f'lc_a{index}'
    while any(directory.glob(job+'.*')):index+=1;job=f'lc_a{index}'
    body=candidate[2] if candidate else prepared
    attempt=dict(job=job,mode='resume' if candidate else 'fresh',state='running',input_sha256=digest(body),
                 timeout_seconds=timeout)
    if candidate:attempt.update(source_job=candidate[0],restart_step=candidate[1])
    record['attempts'].append(attempt);record['state']='running';atomic_json(path,record)
    process=None;started=time.monotonic()
    try:
        if candidate:
            # resume.run inherits the caller's environment. Keep this runner
            # sequential and restore the process environment after the call.
            previous=dict(os.environ)
            try:
                os.environ.clear();os.environ.update(env)
                code=resume.run(directory,candidate[0],binary,new_job=job,max_step=candidate[1],
                                timeout=timeout,pass_fds=(lock_fd,))
            finally:os.environ.clear();os.environ.update(previous)
            attempt['resume_receipt']=f'{job}.resume.json'
            receipt=json.loads((directory/f'{job}.resume.json').read_text())
            attempt['native_exit']=receipt['solver_exit'];attempt['timeout']=receipt['state']=='timed_out'
        else:
            (directory/f'{job}.inp').write_text(body)
            with (directory/f'{job}.log').open('x') as log:
                process=subprocess.Popen([str(binary),'-i',job],cwd=directory,env=env,stdout=log,
                                         stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock_fd,))
                attempt['native_pid']=process.pid;atomic_json(path,record)
                attempt['native_start_ticks']=resume.process_start_ticks(process.pid)
                atomic_json(path,record)
                try:native=process.wait(timeout=timeout);timed_out=False
                except subprocess.TimeoutExpired:timed_out=True;stop(process);native=process.returncode
            attempt.update(native_exit=native,timeout=timed_out)
            code=124 if timed_out else native if native>=0 else 128-native
        attempt['wrapper_exit']=code
        if code==0:
            attempt['artifacts']=completed(directory,attempt);attempt['state']='native_completed';record['state']='native_completed'
        else:attempt['state']='failed';record['state']='failed'
        return code
    except BaseException:
        if process:stop(process);attempt['native_exit']=process.returncode
        attempt['state']='interrupted_or_invalid';record['state']='interrupted_or_invalid';raise
    finally:
        attempt['elapsed_seconds']=time.monotonic()-started;atomic_json(path,record)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True);parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--case',action='append',choices=tuple(CASES))
    parser.add_argument('--parts',type=int,default=20);parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--solver-threads',type=int,default=1);parser.add_argument('--timeout',type=float,default=72*3600)
    parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if min(args.parts,args.threads,args.solver_threads)<=0 or not math.isfinite(args.timeout) or args.timeout<=0:parser.error('counts and timeout must be positive and finite')
    binary=args.binary.resolve()
    if not binary.is_file() or not os.access(binary,os.X_OK):parser.error('binary must be executable')
    selected=list(dict.fromkeys(args.case or CASES));sources={}
    for name in selected:
        text=(args.input_root/name/'lc.inp').read_text();sources[name]=(text,prepare(text,args.parts))
    output=args.output.resolve();codes=[]
    with lease(output) as fd:
        for name in selected:
            env=environment(CASES[name],args.threads,args.solver_threads)
            code=run_case(name,*sources[name],binary,output,env,args.parts,args.timeout,fd,args.prepare_only)
            codes.append(code);print(f'{name}: exit {code}',flush=True)
    return next((c for c in codes if c),0)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:sys.exit(main())
    except (ValueError,OSError,subprocess.CalledProcessError) as error:print(f'run_cases: {error}',file=sys.stderr);sys.exit(2)
    except KeyboardInterrupt:print('run_cases: interrupted; managed attempts retained',file=sys.stderr);sys.exit(130)
