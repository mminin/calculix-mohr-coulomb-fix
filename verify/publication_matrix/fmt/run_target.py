"""Forecast+MT native qualification of one target, adapted from verify/issue029/release_mt/run_target.py (plain --mt).
Only the configuration label, source tree and binary names change. usage: run_target.py 2.21|master"""
from pathlib import Path
import os,sys,subprocess,signal,json,hashlib,shlex,time
s=Path(__file__).resolve().parent;t=sys.argv[1];assert t in ('2.21','master')
receipt=s/f'qualification-{t}.json';assert not receipt.exists()
env={k:v for k,v in os.environ.items() if not k.startswith('CCX_') and k not in ('NUMBER_OF_CPUS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')};env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_WAIT_POLICY='PASSIVE')
mt=dict(env,NUMBER_OF_CPUS='4',CCX_NPROC_EQUATION_SOLVER='4',CCX_NPROC_STIFFNESS='1',CCX_NPROC_RESULTS='1')
report=dict(target=t,source_commit=(s/'SOURCE_COMMIT').read_text().strip(),state='running',configs={},threads=dict(CCX_NPROC_EQUATION_SOLVER=4,CCX_NPROC_STIFFNESS=1,CCX_NPROC_RESULTS=1,OMP_NUM_THREADS=1),phases=[])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def save():
 p=receipt.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2)+'\n');p.replace(receipt)
def run(name,cmd,limit,settings=env):
 log=s/f'{t}-{name}.log';save();start=time.monotonic()
 with log.open('x') as stream:
  p=subprocess.Popen(cmd,cwd=s,env=settings,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
  try:code=p.wait(timeout=limit);timeout=False
  except subprocess.TimeoutExpired:
   timeout=True;os.killpg(p.pid,signal.SIGTERM)
   try:code=p.wait(timeout=5)
   except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);code=p.wait()
 report['phases'].append(dict(name=name,command=[str(x) for x in cmd],exit=code,timed_out=timeout,elapsed_seconds=time.monotonic()-start,limit_seconds=limit,log=str(log),log_sha256=sha(log)));save()
 if code!=0 or timeout:raise ValueError(f'{name}: exit {code}, timed out {timeout}')
expected={}
for line in (s/'scripts/expected-exits.txt').read_text().splitlines():
 f=line.split()
 if f and f[0]==t:expected[f[1]]=int(f[2])
try:
 label='forecast-mt'
 c=report['configs'][label]=dict(state='qualifying',native_qualified=False,output_assessment_pending=True)
 src=s/f'_work/{t}/patched-forecast-mt/src';binary=s/f'_install/bin/ccx-{t}-patched-forecast-mt';alias=s/f'_work/{t}/patched'
 if alias.is_symlink():alias.unlink()
 assert not alias.exists();alias.symlink_to(src.parent,target_is_directory=True)
 wrapper=s/f'_install/bin/ccx-{t}-patched'
 assert not wrapper.exists() or wrapper.read_text().startswith('#!/bin/sh\nexec timeout')
 wrapper.write_text('#!/bin/sh\nexec timeout --foreground -s TERM -k 5 180 '+shlex.quote(str(binary))+' "$@"\n');wrapper.chmod(0o755)
 c.update(binary_sha256=sha(binary),coriolis_source_sha256=sha(src/'coriolissolve.f'),spooles_source_sha256=sha(src/'spooles.c'),fixed_library_sha256=sha(s/'_work/SPOOLES.2.2-mt/spooles.a'),mt_library_sha256=sha(s/'_work/SPOOLES.2.2-mt/MT/src/spoolesMT.a'));save()
 run('quick',['sh','scripts/test.sh',t],180,mt)
 run('verify',['sh','scripts/verify.sh',t],300,mt)
 for kind in ('symmetric','nonsymmetric'):
  cmd=[sys.executable,'verify/issue029/check_repeated_rhs.py',str(src),str(s/'_work/SPOOLES.2.2-mt'),str(s/f'repeated-{t}-{kind}')]
  if kind=='nonsymmetric':cmd.append('--nonsymmetric')
  run('repeated-'+kind,cmd,180)
 run('factorizations',[sys.executable,'verify/issue029/check_factorizations.py',str(src),str(s/'_work/SPOOLES.2.2-mt'),str(s/f'factorizations-{t}')],300)
 run('full-native',['sh','scripts/test.sh',t,'--full-patched'],2400,mt)
 folder=s/f'_work/{t}/test-full-patched';records=[]
 for line in (folder/'solver-status.txt').read_text().splitlines():
  f=line.split();assert len(f)==2;job,code=f[0],int(f[1]);records.append((job,code))
  if code!=expected.get(job,0):raise ValueError(f'{job}: exit {code} not expected')
 if len(records)!=({'2.21':593,'master':642}[t]):raise ValueError(f'Unexpected suite count {len(records)}')
 if len(set(x for x,_ in records))!=len(records):raise ValueError('Duplicate native invocation')
 logs=sorted(folder.glob('*.log'))
 c.update(state='native_suite_completed',native_qualified=True,native_invocations=len(records),native_exits_expected=True,output_directory=str(folder),solver_status_sha256=sha(folder/'solver-status.txt'),prerequisites_sha256=sha(folder/'prerequisites.txt'));save();print(t,label,c['state'],flush=True)
 report['state']='all_native_suites_completed'
except BaseException as e:
 report.update(state='failed',error=str(e));save();raise
save()
