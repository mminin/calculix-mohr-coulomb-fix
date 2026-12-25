#!/usr/bin/env python3
"""Exercise managed case-runner native interruption/resumption on one C3D8.

Uses the unloading fixture with cohesion raised to 100 so the prescribed shear
remains elastic even with the case's recorded cutoff. Two load steps finish at
sigma_xz=.3 and top ux=-.00225. This checks orchestration; the separate r160
controls qualify plastic-state preservation and original A/015 remain separate.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'verify/issue023'))
import run_cases as runner
from check_r160_restart import fields,displacements
from resume import checkpoint_steps,sha256,process_start_ticks


LIBC=ctypes.CDLL(None,use_errno=True)


def pidfd_open(pid):
    function=LIBC.pidfd_open;function.argtypes=[ctypes.c_int,ctypes.c_uint];function.restype=ctypes.c_int
    fd=function(pid,0)
    if fd<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
    return fd


def send(fd,sig):
    function=LIBC.pidfd_send_signal;function.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_uint];function.restype=ctypes.c_int
    if function(fd,sig,None,0)<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))


def fixture():
    text=(ROOT/'tests/data/issue027-elastic-unloading.inp').read_text()
    text='\n'.join(l for l in text.splitlines() if not l.startswith('**'))+'\n'
    text=text.replace('1.,0.\n1.1,1.','100.,0.\n110.,1.')
    first=text.index('*STEP');header=text[:first]+'*AMPLITUDE,NAME=RAMP\n0.,.5,1.,.3\n'
    step=text[first:];second=step.replace('*CLOAD\n5,1,0.5','*CLOAD,AMPLITUDE=RAMP\n5,1,1.')
    return header+step+second


def qualify(target,binary,output):
    output.mkdir(parents=True,exist_ok=False);inputs=output/'inputs';case=next(iter(runner.CASES));source=inputs/case/'lc.inp';source.parent.mkdir(parents=True);source.write_text(fixture())
    report=dict(target=target,scope=__doc__,binary_sha256=sha256(binary),state='running',invocations=[])
    receipt=output/'qualification.json'
    def save():runner.atomic_json(receipt,report)
    def command(name):
        return [sys.executable,str(ROOT/'verify/issue023/run_cases.py'),'--binary',str(binary),
                '--input-root',str(inputs),'--output',str(output/name),'--case',case,'--threads','1','--timeout','120']
    def invoke(name):
        with (output/f'{name}-driver.log').open('a') as log:p=subprocess.run(command(name),stdout=log,stderr=subprocess.STDOUT,timeout=150)
        report['invocations'].append(dict(output=name,command=command(name),wrapper_exit=p.returncode));save()
        if p.returncode:raise ValueError('native runner invocation failed')
    child_fd=None;process=None;child=None
    try:
        save();invoke('continuous')
        log=(output/'interrupted-driver.log').open('w')
        process=subprocess.Popen(command('interrupted'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True);log.close()
        directory=output/'interrupted'/case;deadline=time.monotonic()+60;stopped=False
        while time.monotonic()<deadline and process.poll() is None:
            path=directory/'case.json'
            if path.exists():
                data=json.loads(path.read_text());attempts=data.get('attempts',[])
                if attempts and attempts[-1].get('native_start_ticks'):
                    a=attempts[-1];proc=Path(f'/proc/{a["native_pid"]}/stat')
                    if process_start_ticks(a['native_pid'])==a['native_start_ticks'] and (directory/'lc.rout').exists():
                        try:steps=checkpoint_steps(directory/'lc.rout')
                        except ValueError:steps=[]
                        if steps and max(steps)>=2:
                            child=a['native_pid'];child_fd=pidfd_open(child)
                            if process_start_ticks(child)!=a['native_start_ticks']:
                                os.close(child_fd);child_fd=None;continue
                            send(child_fd,signal.SIGSTOP)
                            try:steps=checkpoint_steps(directory/'lc.rout')
                            except ValueError:
                                send(child_fd,signal.SIGCONT);os.close(child_fd);child_fd=None;continue
                            stopped=True;break
            time.sleep(.002)
        if not stopped:raise ValueError('native control completed before a verified interruption')
        report['stopped_checkpoint_steps']=steps;report['interrupted_input_sha256']=sha256(directory/'lc.inp')
        process.kill();code=process.wait(timeout=10);report['manager_signal_exit']=code
        if code!=-signal.SIGKILL:raise ValueError('manager was not interrupted as intended')
        try:
            with runner.lease(output/'interrupted'):pass
        except ValueError:report['native_child_retains_exclusive_lease']=True
        else:raise ValueError('native executable released the run lease after manager death')
        send(child_fd,signal.SIGKILL);os.close(child_fd);child_fd=None
        # Wait for the kernel to close the child's inherited lease descriptor.
        for _ in range(100):
            try:
                with runner.lease(output/'interrupted'):pass
                break
            except ValueError:time.sleep(.01)
        else:raise ValueError('native lease was not released after intentional stop')
        report['native_signal_sent']='SIGKILL after SIGSTOP and verified complete checkpoint';save()
        invoke('interrupted')
        managed=json.loads((directory/'case.json').read_text());last=managed['attempts'][-1]
        if last['mode']!='resume' or last['native_exit']!=0:raise ValueError('managed run did not resume successfully')
        continuous=output/'continuous'/case/'lc.rout';resumed=directory/f'{last["job"]}.rout'
        a=(*fields(continuous),displacements(continuous));b=(*fields(resumed),displacements(resumed))
        report['bitwise_equal']={key:bool(np.array_equal(x,y)) for key,x,y in zip(('plastic_state','stress','displacements'),a,b)}
        if not all(report['bitwise_equal'].values()):raise ValueError('runner changed native checkpoint fields')
        stress=b[1].reshape(-1,6);expected=np.zeros_like(stress);expected[:,4]=.3
        if np.max(abs(stress-expected))>1e-7 or np.max(abs(b[0]))>1e-12 or np.max(abs(b[2][4:8,0]+.00225))>1e-8:
            raise ValueError('native fields differ from elastic unloading closed form')
        before=len(managed['attempts']);invoke('interrupted');after=json.loads((directory/'case.json').read_text())
        if len(after['attempts'])!=before:raise ValueError('completed native case was rerun')
        report.update(state='passed',managed_receipt=after,continuous_checkpoint_sha256=sha256(continuous),resumed_checkpoint_sha256=sha256(resumed));save()
    except BaseException as error:report.update(state='failed_or_interrupted',error=str(error) or type(error).__name__);save();raise
    finally:
        if child_fd is not None:
            try:send(child_fd,signal.SIGKILL)
            except ProcessLookupError:pass
            os.close(child_fd)
        if process and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('binary_directory',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();fd=pidfd_open(os.getpid());send(fd,0);os.close(fd)
    args.output.mkdir(parents=True,exist_ok=False)
    for target in ('2.21','master'):qualify(target,(args.binary_directory/f'ccx-{target}-patched').resolve(),args.output.resolve()/target)
