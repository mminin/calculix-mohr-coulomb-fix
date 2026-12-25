"""Known-return fixtures and negative controls must not hide invalid material results."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'verify'))
try:
    spec=importlib.util.spec_from_file_location('constructed_returns',ROOT/'verify/issue024/constructed_returns.py')
    control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
finally:
    sys.path.remove(str(ROOT/'verify'))
FIXTURE=ROOT/'tests/data/issue024-constructed-returns.json'


class ConstructedReturnTests(unittest.TestCase):
    def test_cap_and_combined_fixtures_enforce_stationarity_and_active_sets(self):
        path=ROOT/'tests/data/issue024-constructed-cap-returns.json'
        fixture,_=control.load_fixture(path)
        self.assertEqual(len(fixture['cases']),45)
        self.assertEqual(sum(c['multiplier']==0 for c in fixture['cases']),20)
        for field in ('empty','material'):
            altered=copy.deepcopy(fixture)
            if field=='empty':altered['cases']=[]
            else:altered['material']['E']=float('nan')
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temporary:
                modified=Path(temporary)/'fixture.json';modified.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):control.load_fixture(modified)
        for index,field in ((0,'cap_gradient'),(0,'cap_multiplier'),(20,'gradient'),(20,'stress')):
            altered=copy.deepcopy(fixture);case=altered['cases'][index]
            if field=='cap_multiplier':case[field]=-1.
            else:case[field][0]+=1.
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temporary:
                modified=Path(temporary)/'fixture.json';modified.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):control.load_fixture(modified)

    def test_inadmissible_or_nonstationary_fixture_is_rejected(self):
        fixture,D=control.load_fixture(FIXTURE)
        self.assertEqual(len(fixture['cases']),40)
        for field in ('trial','gradient','stress','multiplier'):
            altered=copy.deepcopy(fixture);case=altered['cases'][0]
            if field=='multiplier':case[field]=-1.
            else:case[field][0]+=1.
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temporary:
                path=Path(temporary)/'fixture.json';path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):control.load_fixture(path)

    def test_invalid_native_flags_are_not_negative_control_successes(self):
        for flag in (float('nan'),float('inf'),0.):
            class Fake:
                def __init__(self,*args):pass
                def update(self,*args):return np.zeros(6),np.zeros(7),np.zeros((6,6)),flag
            with self.subTest(flag=flag),tempfile.TemporaryDirectory() as temporary:
                library=Path(temporary)/'fixture.so';library.touch();out=Path(temporary)/'report.json'
                with patch.object(control,'NativeAbaqusMC',Fake),patch.dict(os.environ,{},clear=False),self.assertRaisesRegex(ValueError,'flag'):
                    control.check(library,out,negative=True)
                self.assertFalse(json.loads(out.read_text())['passed'])

    def test_wrong_accepted_state_cannot_be_hidden_by_negative_mode(self):
        class Fake:
            def __init__(self,*args):pass
            def update(self,*args):return np.zeros(6),np.zeros(7),np.zeros((6,6)),1.
        with tempfile.TemporaryDirectory() as temporary:
            library=Path(temporary)/'fixture.so';library.touch();out=Path(temporary)/'report.json'
            with patch.object(control,'NativeAbaqusMC',Fake),patch.dict(os.environ,{},clear=False),self.assertRaisesRegex(ValueError,'known stress'):
                control.check(library,out,negative=True)
            self.assertFalse(json.loads(out.read_text())['passed'])


if __name__=='__main__':unittest.main()
