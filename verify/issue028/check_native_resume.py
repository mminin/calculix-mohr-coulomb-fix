from pathlib import Path
import importlib.util,json,os,subprocess,sys
import numpy as np
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'benchmarks'))
import state
from common import read_dat
from check_r160_restart import fields
s=importlib.util.spec_from_file_location('resume',root/'verify/issue028/resume.py');resume=importlib.util.module_from_spec(s);s.loader.exec_module(resume)
import argparse
parser=argparse.ArgumentParser(description='Native hardening Mohr-Coulomb chained-restart control; not r160 relaxation qualification.')
parser.add_argument('binary_directory',type=Path)
parser.add_argument('output',type=Path)
args=parser.parse_args()
w=args.output.resolve();w.mkdir(parents=True,exist_ok=False)
results={}
# Controlled prefix runs test native chaining, not an actual hardware interruption.
for target in ('2.21','master'):
 b=args.binary_directory.resolve()/f'ccx-{target}-patched'
 d=w/target;d.mkdir()
 header=state.header(['1000., 0.25'])
 i=header.index('*MOHR COULOMB HARDENING');header[i+2]='2., 0.1'
 steps=[state.step(eps,extra=['*RESTART, WRITE, FREQUENCY=1']) for eps in state.STEPS]
 full='\n'.join(header+sum(steps,[]))+'\n'
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CCX_MC_TCUT_RATIO='0.5')
 def native(job,text):
  (d/f'{job}.inp').write_text(text)
  with (d/f'{job}.log').open('w') as out:r=subprocess.run([str(b),'-i',job],cwd=d,env=env,stdout=out,stderr=subprocess.STDOUT)
  assert r.returncode==0,(job,r.returncode)
 native('full',full)
 native('prefix','\n'.join(header+sum(steps[:2],[]))+'\n')
 # Extend only the input's future steps, retaining the exact executed prefix.
 (d/'prefix.inp').write_text('\n'.join(header+sum(steps[:3],[]))+'\n')
 command=['sh',str(root/'verify/issue028/resume.sh'),str(d),'prefix',str(b)]
 first=subprocess.run(command,env=env);assert first.returncode==0
 name='prefix_r2'
 (d/f'{name}.inp').write_text('*RESTART, READ, STEP=2\n'+'\n'.join(sum(steps[2:],[]))+'\n')
 second=subprocess.run(['sh',str(root/'verify/issue028/resume.sh'),str(d),name,str(b)],env=env);assert second.returncode==0
 fs,fp=read_dat(str(d/'full.dat'));s3,p3=read_dat(str(d/'prefix_r2.dat'));s4,p4=read_dat(str(d/'prefix_r2_r3.dat'))
 assert np.array_equal(fs[-40:],np.concatenate([s3,s4]))
 assert np.array_equal(fp[-40:],np.concatenate([p3,p4]))
 continuous_state=fields(d/'full.rout')
 resumed_state=fields(d/'prefix_r2_r3.rout')
 assert all(np.array_equal(a,b) for a,b in zip(continuous_state,resumed_state))
 results[target]=dict(native_exits=[0,0,first.returncode,second.returncode],stress_and_peeq_equal_to_print_precision=True,cutoff_ratio='0.5',hardening='cohesion 1 at PEEQ 0, 2 at PEEQ 0.1',scope='Four-step one-C3D8 displacement-driven native static control, with two controlled prefix extensions and chained restarts; not an interrupted relaxation/r160 qualification.',binary_sha256=resume.sha256(b),receipts=[json.loads((d/f'{n}.resume.json').read_text()) for n in ('prefix_r2','prefix_r2_r3')])
 results[target]['checkpoint_xstate_and_stress_bitwise_equal']=True
 (w/'results.json').write_text(json.dumps(results,indent=2)+'\n')
 print(target,'native chained restarts match continuous stress/PEEQ exactly',flush=True)
