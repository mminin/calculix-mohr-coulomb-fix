#!/usr/bin/env python3
"""Compare MT cyclic modes from an identical serial preload checkpoint.

Restricted to upstream segmenttemp: its almost singular static precursor can
change the matrix of the subsequent frequency step. This control isolates that
precursor by copying one checkpoint to both MT thread counts. It does not
qualify the original end-to-end preload, other modal bases, or the full MT suite.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from check_modal_maxstress import check


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualify(target,serial,mt,source,output,bound=300):
    text=(source/'segmenttemp.inp').read_text()
    steps=list(re.finditer(r'^\*STEP\b.*$',text,re.MULTILINE|re.IGNORECASE))
    if len(steps)!=2 or '*INCLUDE' in text.upper():
        raise ValueError('expected self-contained two-step segmenttemp input')
    prefix=text[:steps[1].start()]
    if not re.search(r'^\*STATIC\s*$',prefix,re.MULTILINE|re.IGNORECASE):
        raise ValueError('expected static preload')
    prefix,count=re.subn(r'^\*END STEP\s*$', '*RESTART,WRITE,FREQUENCY=1\n*END STEP',prefix,flags=re.MULTILINE|re.IGNORECASE)
    if count!=1:raise ValueError('expected one preload step')
    suffix='*RESTART,READ,STEP=1\n'+text[steps[1].start():]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(scope=__doc__,target=target,state='running',passed=False,runs=[],
                source_input_sha256=sha(source/'segmenttemp.inp'),
                controller_sha256=sha(Path(__file__)),modal_checker_sha256=sha(ROOT/'scripts/check_modal_maxstress.py'),
                controller_pid=os.getpid(),process_start_ticks=Path('/proc/self/stat').read_text().split()[21],
                qualification='OPEN: fixed-preload control only; original end-to-end and complete MT qualification remain required.')

    def save():
        path=output/'qualification.json';tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(path)

    def run(name,binary,inp,threads=None,checkpoint=None):
        directory=output/name;directory.mkdir();(directory/'job.inp').write_text(inp)
        if checkpoint:
            shutil.copyfile(checkpoint,directory/'job.rin')
            if sha(directory/'job.rin')!=report['preload_checkpoint_sha256']:
                raise ValueError('copied preload checkpoint differs')
        env={k:v for k,v in os.environ.items() if not k.startswith('CCX_')}
        env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if threads:env.update(CCX_NPROC_EQUATION_SOLVER=str(threads),NUMBER_OF_CPUS=str(threads))
        entry=dict(name=name,binary=str(binary),binary_sha256=sha(binary),input_sha256=sha(directory/'job.inp'),state='running',threads=threads)
        if checkpoint:entry['read_checkpoint_sha256']=sha(directory/'job.rin')
        report['runs'].append(entry);start=time.monotonic()
        with (directory/'job.log').open('w') as log:
            p=subprocess.Popen([str(binary),'-i','job'],cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            entry['pid']=p.pid;save()
            try:code=p.wait(timeout=bound);timed_out=False
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                try:code=p.wait(timeout=15)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
        entry.update(native_exit=code,timeout=timed_out,elapsed_seconds=time.monotonic()-start,log_sha256=sha(directory/'job.log'),state='completed' if code==0 and not timed_out else 'failed');save()
        if code or timed_out:raise ValueError('native fixed-preload control did not complete')
        if threads:
            counts=sorted(set(map(int,re.findall(r'Using up to (\d+) cpu\(s\) for spooles\.',(directory/'job.log').read_text()))))
            entry['native_factorization_threads']=counts;save()
            if counts!=[threads]:raise ValueError('native MT factorization count differs')
        return directory

    try:
        save();seed=run('seed',serial,prefix);checkpoint=seed/'job.rout'
        report['preload_checkpoint_sha256']=sha(checkpoint);save()
        one=run('mt1',mt,suffix,1,checkpoint);four=run('mt4',mt,suffix,4,checkpoint)
        report['comparison']=check(four/'job.frd',one/'job.frd')
        report.update(state='passed_fixed_preload_control',passed=True);save()
    except BaseException as error:
        report.update(state='failed_or_interrupted',error=str(error) or type(error).__name__);save();raise
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target',choices=('2.21','master'))
    parser.add_argument('serial_binary',type=Path);parser.add_argument('mt_binary',type=Path)
    parser.add_argument('test_directory',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=qualify(args.target,args.serial_binary.resolve(),args.mt_binary.resolve(),args.test_directory.resolve(),args.output.resolve())
    print(result['comparison'])
