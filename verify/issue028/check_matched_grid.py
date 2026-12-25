#!/usr/bin/env python3
"""Compare split and single relaxation runs on an identical fixed load-time grid.

Uses native STATIC,DIRECT and unchanged relaxation parameters. This isolates step
boundaries from adaptive increment selection. It does not assert that an adaptive
or coarser plastic load path has the same solution. Only fresh single-step static
inputs with explicitly timed changing loads are suitable.
"""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import time
import numpy as np
from check_r160_restart import displacements, fields, relative
from resume import sha256
ROOT=Path(__file__).resolve().parents[2]


def fixed_input(text, parts, substeps):
    if parts < 1 or substeps < 1:
        raise ValueError('positive part and substep counts required')
    lines=text.splitlines()
    cards=[re.sub(r'\s+','',x).upper() for x in lines]
    if sum(c.split(',')[0]=='*STEP' for c in cards)!=1:
        raise ValueError('matched-grid control requires one fresh step')
    if any(c.startswith('*RESTART,') and 'READ' in c.split(',') for c in cards):
        raise ValueError('matched-grid control requires a fresh input')
    static=[i for i,c in enumerate(cards) if c.split(',')[0]=='*STATIC']
    if len(static)!=1:
        raise ValueError('exactly one STATIC procedure required')
    i=static[0];j=i+1
    while j<len(lines) and (not lines[j].strip() or cards[j].startswith('**')):j+=1
    if j==len(lines) or lines[j].lstrip().startswith('*'):
        raise ValueError('explicit STATIC period required')
    data=lines[j].split(',')
    if len(data)<2 or not data[1].strip():
        raise ValueError('explicit STATIC period required')
    period=Decimal(data[1].strip().replace('D','E').replace('d','E'))
    if not period.is_finite() or period<=0:
        raise ValueError('positive finite period required')
    dt=period/(parts*substeps)
    if 'RIKS' in cards[i].split(',') or any(x.startswith('STABILIZE') for x in cards[i].split(',')):
        raise ValueError('matched-grid control supports relaxation only')
    start=next(k for k,c in enumerate(cards) if c.split(',')[0]=='*STEP')
    def temperature_rows(k):
        rows={}
        for line in lines[k+1:]:
            if line.lstrip().startswith('**') or not line.strip():continue
            if line.lstrip().startswith('*'):break
            row=[x.strip() for x in line.split(',')]
            if len(row)!=2:raise ValueError('unsupported temperature definition')
            value=Decimal(row[1].replace('D','E').replace('d','E'))
            if not value.is_finite():raise ValueError('nonfinite temperature')
            rows[row[0].upper()]=value
        return rows
    initial_temperature={}
    for k,card in enumerate(cards[:start]):
        if card.split(',')[0]=='*INITIALCONDITIONS' and 'TYPE=TEMPERATURE' in card.split(','):
            initial_temperature.update(temperature_rows(k))
    for k in range(start,len(cards)):
        card=cards[k]
        if card.split(',')[0] in ('*CLOAD','*DLOAD','*TEMPERATURE') and not any(p.startswith('AMPLITUDE=') for p in card.split(',')):
            if card.split(',')[0]=='*TEMPERATURE':
                values=temperature_rows(k)
                if values and all(initial_temperature.get(node)==value for node,value in values.items()):continue
            raise ValueError('explicit amplitudes required for changing step loads and temperature')
    parameters=lines[i].split(',')[1:]
    parameters=[p.strip() for p in parameters if p.strip().upper() not in ('DIRECT','DIRECT=NO')]
    if 'RELAXATION' not in [p.upper() for p in parameters]:parameters.append('RELAXATION')
    lines[i]='*STATIC,DIRECT,'+','.join(parameters)
    lines[j]=f'{dt}, {period}, {min(dt,Decimal("1e-6"))}, {dt}'
    lines=[x for x in lines if not (re.sub(r'\s+','',x).upper().startswith('*RESTART,') and 'WRITE' in re.sub(r'\s+','',x).upper().split(','))]
    return '\n'.join(lines)+'\n',float(period),float(dt)


def accepted_times(path):
    times=[]
    for line in path.read_text().splitlines():
        row=line.split()
        if len(row)==7 and all(x.isdigit() for x in row[:3]):times.append(float(row[4]))
    return np.asarray(times)


def validate_grid(path,expected):
    """Compare with half a last printed unit, from native writesta E13.6."""
    tokens=[line.split()[4] for line in path.read_text().splitlines()
            if len(line.split())==7 and all(x.isdigit() for x in line.split()[:3])]
    if len(tokens)!=len(expected):raise ValueError('native accepted increment count differs from the requested grid')
    for token,value in zip(tokens,expected):
        printed=Decimal(token.replace('D','E'))
        if not printed.is_finite() or not np.isfinite(value):raise ValueError('nonfinite native time')
        half_unit=Decimal(10)**printed.as_tuple().exponent/2
        arithmetic=Decimal.from_float(32*np.finfo(float).eps*max(abs(value),np.finfo(float).tiny))
        if abs(printed-Decimal.from_float(float(value)))>half_unit+arithmetic:
            raise ValueError('native accepted increments do not follow the requested grid')
    return np.asarray(list(map(float,tokens)))


def reuse_completed(previous,target,name,run,metadata,expected_input_sha):
    """Reuse a genuine completed native run after checking its pinned identity."""
    if previous is None or not (previous/target/'qualification.json').is_file():return None
    old=previous/target;receipt=old/'qualification.json';data=json.loads(receipt.read_text())
    for key in ('binary_sha256','fixture_sha256','parts','substeps','period','fixed_increment'):
        if data[key]!=metadata[key]:raise ValueError('reuse identity differs: '+key)
    entries=[x for x in data['runs'] if x['name']==name]
    if not entries:return None
    if len(entries)!=1:raise ValueError('duplicate native reuse receipt')
    entry=entries[0]
    if entry.get('state')!='completed' or entry.get('native_exit')!=0 or entry.get('timeout'):
        raise ValueError('only completed successful native runs can be reused')
    source=old/name
    if entry['input_sha256']!=expected_input_sha or sha256(source/'job.inp')!=expected_input_sha or sha256(source/'job.log')!=entry['log_sha256']:
        raise ValueError('reused native input or log identity differs')
    for filename in ('job.inp','job.log','job.sta','job.rout'):
        shutil.copyfile(source/filename,run/filename)
    return dict(entry,reused_from=str(source),previous_receipt_sha256=sha256(receipt),
                copied_artifact_sha256={f:sha256(run/f) for f in ('job.inp','job.log','job.sta','job.rout')})


def run_target(target,binary,out,fixture,parts,substeps,bound,previous=None):
    text,period,dt=fixed_input(fixture.read_text(),parts,substeps)
    directory=out/target;directory.mkdir()
    source=directory/'source.inp';source.write_text(text)
    split=directory/'split.inp'
    subprocess.run([sys.executable,str(ROOT/'verify/issue028/split_release.py'),str(source),str(split),str(parts)],check=True)
    single=directory/'single.inp';single.write_text(re.sub(r'^\*END\s*STEP\s*$', '*RESTART,WRITE,FREQUENCY=1\n*END STEP', text, flags=re.MULTILINE|re.IGNORECASE))
    report=dict(target=target,binary=str(binary),binary_sha256=sha256(binary),fixture_sha256=sha256(fixture),
                scope=__doc__,parts=parts,substeps=substeps,increments=parts*substeps,period=period,
                fixed_increment=dt,state='running',runs=[],controller_pid=os.getpid(),
                controller_sources={p.name:sha256(p) for p in (Path(__file__),Path(__file__).with_name('check_r160_restart.py'),Path(__file__).with_name('split_release.py'))})
    def save():
        p=directory/'qualification.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(p)
    env={k:v for k,v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GFORTRAN_UNBUFFERED_ALL='1',CCX_MC_TCUT_RATIO='0.2840254')
    try:
        save();results={};grids={}
        for name,inp in [('single',single),('split',split)]:
            run=directory/name;run.mkdir();entry=reuse_completed(previous,target,name,run,report,sha256(inp))
            if entry is not None:
                report['runs'].append(entry);save()
            else:
                (run/'job.inp').write_bytes(inp.read_bytes());entry=dict(name=name,input_sha256=sha256(inp),state='running');report['runs'].append(entry);save();start=time.monotonic()
                with (run/'job.log').open('w') as f:
                    p=subprocess.Popen([str(binary),'-i','job'],cwd=run,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);entry['pid']=p.pid;save()
                    try:code=p.wait(timeout=bound);timed_out=False
                    except subprocess.TimeoutExpired:
                        timed_out=True;os.killpg(p.pid,signal.SIGTERM)
                        try:code=p.wait(timeout=15)
                        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
                entry.update(native_exit=code,timeout=timed_out,elapsed_seconds=time.monotonic()-start,log_sha256=sha256(run/'job.log'),state='completed' if code==0 and not timed_out else 'failed');save()
                if code or timed_out:raise ValueError('native matched-grid run did not complete')
            expected=np.arange(1,parts*substeps+1)*dt;times=validate_grid(run/'job.sta',expected)
            log=(run/'job.log').read_text();decisions=re.findall(r'relaxation:.*?unbalanced ratio (\S+) \(equilibrium\)',log)
            if len(decisions)!=parts*substeps or any(not np.isfinite(float(v)) or float(v)>1e-5 for v in decisions):
                raise ValueError('missing or unsettled native increment')
            state,stress=fields(run/'job.rout');u=displacements(run/'job.rout')
            if not all(np.isfinite(a).all() for a in (state,stress,u)):raise ValueError('nonfinite native state')
            results[name]=(state,stress,u);grids[name]=times
            entry.update(accepted_increments=len(times),maximum_equilibrium_ratio=max(map(float,decisions)),checkpoint_sha256=sha256(run/'job.rout'),maximum_printed_time_error=float(max(abs(times-expected))),time_check='half of each native E13.6 last printed unit plus floating arithmetic roundoff');save()
        differences={label:relative(a,b) for label,a,b in zip(('plastic_state','stress','displacement'),results['single'],results['split'])}
        report.update(relative_differences=differences,accepted_times_equal=bool(np.array_equal(grids['single'],grids['split'])))
        if not all(v<=1e-5 for v in differences.values()):raise ValueError('matched-grid fields differ beyond 1e-5')
        report['state']='passed';save()
    except BaseException as error:report.update(state='failed_or_interrupted',error=str(error) or type(error).__name__);save();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary_directory',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--fixture',type=Path,default=ROOT/'tests/data/issue020-r160.inp')
    parser.add_argument('--parts',type=int,default=20);parser.add_argument('--substeps',type=int,default=3)
    parser.add_argument('--bound',type=float,default=14400)
    parser.add_argument('--reuse-completed',type=Path,help='previous output tree with successful native receipts; all identities and fields are rechecked')
    args=parser.parse_args();fixed_input(args.fixture.read_text(),args.parts,args.substeps)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    for target in ('2.21','master'):
        run_target(target,(args.binary_directory/f'ccx-{target}-patched').resolve(),out,args.fixture.resolve(),args.parts,args.substeps,args.bound,args.reuse_completed.resolve() if args.reuse_completed else None)
