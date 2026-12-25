"""Managed runs must preserve attempts, resume chains and the native-process lease."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('case_runner',ROOT/'verify/issue023/run_cases.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
CASE='A_W800_D50_k01_staged'
SOURCE='''*AMPLITUDE,NAME=LOAD
0.,0.,.15,1.
*STEP
*STATIC,RELAXATION,RATIO=1e-8,STEPS=2000
.01,.15,1e-6,.05
*CLOAD,AMPLITUDE=LOAD
5,1,1.
*END STEP
'''
FAKE=r'''#!/usr/bin/env python3
import os,re,struct,sys,time
from pathlib import Path
job=sys.argv[-1];root=Path('.');counter=root/'.calls';n=int(counter.read_text())+1 if counter.exists() else 1;counter.write_text(str(n))
print('solver',n,os.environ.get('CCX_MC_TCUT_RATIO'),flush=True)
(root/'active.pid').write_text(str(os.getpid()))
while os.environ.get('TEST_HOLD')=='1':time.sleep(.05)
time.sleep(float(os.environ.get('TEST_SLEEP','0')))
text=Path(job+'.inp').read_text();m=re.search(r'READ, STEP=(\d+)',text);base=int(m[1]) if m else 0
total=base+len(re.findall(r'^\*STEP\b',text,re.M));fail=n<=int(os.environ.get('TEST_FAILURES','2'));done=base+1 if fail else total
Path(job+'.sta').write_text(''.join(f'{s} 1 1 2 0.1E+01 .500000E-01 .500000E-01\n' for s in range(base+1,done+1)))
def record(data):
 marker=struct.pack('<i',len(data));return marker+data+marker
Path(job+'.rout').write_bytes(b''.join(record(b'Version 2.21'.ljust(80))+record(struct.pack('<i',s))+record(b'managed fixture') for s in range(base+1,done+1)))
sys.exit(201 if fail else 0)
'''


class CaseRunnerTests(unittest.TestCase):
    def test_system_cpu_cap_allows_both_requested_thread_counts(self):
        for assembly, solver in ((4, 1), (1, 4), (16, 4)):
            with self.subTest(assembly=assembly, solver=solver):
                env=runner.environment('.28',assembly,solver)
                self.assertEqual(env['NUMBER_OF_CPUS'],str(max(assembly,solver)))
                self.assertEqual(env['OMP_NUM_THREADS'],str(assembly))
                self.assertEqual(env['CCX_NPROC_EQUATION_SOLVER'],str(solver))

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.inputs=self.root/'sources with spaces';self.source=self.inputs/CASE/'lc.inp';self.source.parent.mkdir(parents=True);self.source.write_text(SOURCE)
        self.output=self.root/'output with spaces';self.binary=self.root/'fake solver';self.binary.write_text(FAKE);self.binary.chmod(0o755)
        self.command=['sh',str(ROOT/'verify/issue023/run_cases.sh'),'--binary',str(self.binary),'--input-root',str(self.inputs),'--output',str(self.output),'--case',CASE,'--parts','3','--threads','1']

    def run_cli(self,*extra,**variables):
        env={k:v for k,v in os.environ.items() if not k.startswith('TEST_')};env.update(variables)
        return subprocess.run(self.command+list(extra),capture_output=True,text=True,env=env,timeout=20)

    def test_chained_failures_resume_and_completion_does_not_rerun(self):
        for expected in (201,201,0):
            result=self.run_cli();self.assertEqual(result.returncode,expected,result.stderr)
        directory=self.output/CASE;record=json.loads((directory/'case.json').read_text())
        self.assertEqual(record['state'],'native_completed')
        self.assertEqual([a['mode'] for a in record['attempts']],['fresh','resume','resume'])
        self.assertEqual([a.get('restart_step') for a in record['attempts']],[None,1,2])
        self.assertIn(runner.CASES[CASE],(directory/'lc.log').read_text())
        self.assertEqual(self.run_cli().returncode,0)
        self.assertEqual((directory/'.calls').read_text(),'3')
        (directory/'lc_a3.rout').write_bytes(b'corrupt')
        self.assertEqual(self.run_cli().returncode,2)
        self.assertEqual((directory/'.calls').read_text(),'3')

    def test_identity_changes_and_unmanaged_outputs_are_preserved(self):
        self.assertEqual(self.run_cli('--prepare-only').returncode,0)
        directory=self.output/CASE;before={p.name:p.read_bytes() for p in directory.iterdir()}
        for extra in (['--threads','2'],['--solver-threads','4']):
            result=self.run_cli(*extra);self.assertEqual(result.returncode,2)
            self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir()})
        (directory/'prepared.sta').write_text('manual run')
        self.assertEqual(self.run_cli().returncode,2)
        self.assertEqual((directory/'prepared.sta').read_text(),'manual run')

    def test_resume_timeout_and_corrupt_latest_checkpoint_keep_prior_progress(self):
        self.assertEqual(self.run_cli().returncode,201)
        self.assertEqual(self.run_cli('--timeout','.2',TEST_SLEEP='2').returncode,124)
        directory=self.output/CASE;record=json.loads((directory/'case.json').read_text())
        receipt=json.loads((directory/record['attempts'][-1]['resume_receipt']).read_text())
        self.assertEqual(receipt['state'],'timed_out');self.assertNotEqual(receipt['solver_exit'],0)
        self.assertEqual(self.run_cli().returncode,0)
        record=json.loads((directory/'case.json').read_text())
        self.assertEqual(record['attempts'][-1]['source_job'],'lc')

    def test_missing_latest_checkpoint_step_uses_the_last_written_step(self):
        self.assertEqual(self.run_cli().returncode,201)
        directory=self.output/CASE
        with (directory/'lc.sta').open('a') as f:f.write('2 1 1 2 0.1E+01 .500000E-01 .500000E-01\n')
        self.assertEqual(self.run_cli().returncode,201)
        record=json.loads((directory/'case.json').read_text())
        self.assertEqual(record['attempts'][-1]['restart_step'],1)
        (directory/'lc_a2.rout').write_bytes(b'truncated checkpoint')
        self.assertEqual(self.run_cli().returncode,0)
        self.assertEqual((directory/'lc_a2.rout').read_bytes(),b'truncated checkpoint')
        record=json.loads((directory/'case.json').read_text());self.assertEqual(record['attempts'][-1]['source_job'],'lc')

    def test_source_and_binary_changes_are_rejected_before_launch(self):
        self.assertEqual(self.run_cli('--prepare-only').returncode,0)
        self.source.write_text(SOURCE+'** changed source\n')
        self.assertEqual(self.run_cli().returncode,2)
        self.source.write_text(SOURCE);self.binary.write_text(FAKE+'\n')
        self.assertEqual(self.run_cli().returncode,2)
        self.assertFalse((self.output/CASE/'.calls').exists())

    def test_initial_static_step_and_constant_loads_are_preserved(self):
        first='*STEP\n*STATIC\n.1,1.\n*DLOAD\nEall,GRAV,9.81,0.,-1.,0.\n*END STEP\n'
        source=first+SOURCE.replace('*CLOAD,','*DLOAD\nEall,GRAV,9.81,0.,-1.,0.\n*CLOAD,')
        prepared=runner.prepare(source,3)
        self.assertEqual(prepared.count('*STATIC\n'),1)
        self.assertEqual(prepared.count('*STATIC,RELAXATION'),3)
        with self.assertRaisesRegex(ValueError,'explicit amplitudes'):
            runner.prepare(source.replace('Eall,GRAV,9.81', 'Eall,GRAV,8.81',1),3)

    def test_missing_source_fails_before_any_case_launch(self):
        result=self.run_cli('--case','issue015_assoc')
        self.assertEqual(result.returncode,2)
        self.assertFalse(self.output.exists())

    def test_timeout_stays_failure_and_does_not_retry_automatically(self):
        result=self.run_cli('--timeout','.2',TEST_SLEEP='2')
        self.assertEqual(result.returncode,124,result.stderr)
        record=json.loads((self.output/CASE/'case.json').read_text());self.assertEqual(record['state'],'failed')
        self.assertEqual(len(record['attempts']),1)
        self.assertTrue(record['attempts'][0]['timeout'])
        self.assertNotEqual(record['attempts'][0]['native_exit'],0)

    def test_native_child_holds_lease_after_manager_is_killed(self):
        env=dict(os.environ,TEST_HOLD='1');parent=subprocess.Popen(self.command,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env)
        child=None
        try:
            marker=self.output/CASE/'active.pid';deadline=time.monotonic()+10
            while not marker.exists() and time.monotonic()<deadline:time.sleep(.02)
            self.assertTrue(marker.exists());child=int(marker.read_text());parent.kill();parent.wait(timeout=5)
            result=self.run_cli();self.assertEqual(result.returncode,2)
            self.assertIn('still holds',result.stderr)
            self.assertFalse((self.output/CASE/'lc_a2.inp').exists())
        finally:
            if parent.poll() is None:parent.kill();parent.wait()
            if child:
                try:os.killpg(child,signal.SIGKILL)
                except ProcessLookupError:pass

    def test_implicit_load_changes_and_other_procedures_are_rejected(self):
        for source in (SOURCE.replace(',AMPLITUDE=LOAD',''),SOURCE.replace('*STATIC,','*DYNAMIC,'),SOURCE.replace('RELAXATION','STABILIZE')):
            with self.subTest(source=source),self.assertRaises(ValueError):runner.prepare(source,3)


if __name__=='__main__':unittest.main()
