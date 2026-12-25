"""A full material check must include both cached native cap configurations."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verify'))
import abaqus_mc_point as point


class MaterialCoverageTests(unittest.TestCase):
    def run_control(self, failure=None):
        cases=[('cap',15.,True,.1,0.,None,[]),('no-cap',15.,False,.1,0.,None,[])]
        commands=[]
        def child(command, timeout):
            commands.append(command)
            cap=command[command.index('--cap')+1]=='yes'
            if failure=='exit' and not cap:
                return subprocess.CompletedProcess(command,201)
            if failure=='timeout' and not cap:
                raise subprocess.TimeoutExpired(command,timeout)
            data=dict(paths=[dict(path='cap' if cap else 'no-cap',cap=cap)],worst=dict.fromkeys(point.LIMITS,0.))
            if failure=='missing':data['paths']=[]
            if failure=='metrics':data['worst']['stress']=1.
            if failure=='nonfinite':data['worst']['stress']=float('nan')
            Path(command[command.index('--json')+1]).write_text(json.dumps(data))
            return subprocess.CompletedProcess(command,0)
        with tempfile.TemporaryDirectory() as directory:
            library=Path(directory)/'native.so';library.write_bytes(b'library identity')
            output=Path(directory)/'receipt.json'
            with patch.object(point,'paths',return_value=cases),patch.object(point.subprocess,'run',side_effect=child):
                if failure in ('missing','metrics','nonfinite'):
                    with self.assertRaises(ValueError):point.check_both(library,output)
                else:
                    result=point.check_both(library,output)
                    self.assertEqual(result,json.loads(output.read_text()))
            return json.loads(output.read_text()),commands

    def test_both_native_configurations_are_separate_and_recorded(self):
        result,commands=self.run_control()
        self.assertTrue(result['passed'])
        self.assertEqual([p['cap'] for p in result['paths']],[True,False])
        self.assertEqual([c[c.index('--cap')+1] for c in commands],['yes','no'])
        self.assertEqual(result['expected_paths'],2)

    def test_failed_timed_out_missing_or_bad_comparisons_never_pass(self):
        for failure in ('exit','timeout','missing','metrics','nonfinite'):
            with self.subTest(failure=failure):
                result,_=self.run_control(failure)
                self.assertFalse(result['passed'])

    def test_empty_selection_cannot_be_a_success(self):
        with patch.object(point,'paths',return_value=[]),self.assertRaises(ValueError):
            point.check_both('unused.so')

    def test_nonfinite_native_results_fail_before_reference_comparison(self):
        case=('cap',15.,True,.1,0.,None,[np.zeros(6)])
        for component in ('cut','stress','state','tangent'):
            stress,state,tangent,cut=np.zeros(6),np.zeros(7),np.zeros((6,6)),1.
            if component=='cut':cut=float('nan')
            elif component=='stress':stress[0]=float('nan')
            elif component=='state':state[0]=float('nan')
            else:tangent[0,0]=float('nan')
            class Native:
                def __init__(self,*args):pass
                def update(self,*args):return stress,state,tangent,cut
            with self.subTest(component=component),patch.dict(point.os.environ,{},clear=False),patch.object(point,'paths',return_value=[case]),patch.object(point,'NativeAbaqusMC',Native),self.assertRaisesRegex(SystemExit,'invalid native'):
                point.check('unused.so')


if __name__=='__main__':unittest.main()
