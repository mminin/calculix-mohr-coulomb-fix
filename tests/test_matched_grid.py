"""Matched-grid controls must preserve the load-time path across step boundaries."""
from decimal import Decimal
import importlib.util
from pathlib import Path
import sys
import json
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'verify/issue028'))
try:
    spec=importlib.util.spec_from_file_location('matched_grid',ROOT/'verify/issue028/check_matched_grid.py')
    grid=importlib.util.module_from_spec(spec);spec.loader.exec_module(grid)
finally:
    sys.path.remove(str(ROOT/'verify/issue028'))

TEXT='''*AMPLITUDE,NAME=RAMP
0.,0.,1.,1.
*STEP
*STATIC,RELAXATION,RATIO=1e-8,STEPS=2000
.01,.42732231378555319,1e-6,.01
*CLOAD,AMPLITUDE=RAMP
5,1,.5
*END STEP
'''


class MatchedGridTests(unittest.TestCase):
    def test_sta_print_precision_accepts_rounding_but_rejects_a_changed_grid(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'job.sta'
            path.write_text(' 1 39 1 2 0.277760E+00 0.277760E+00 0.712204E-02\n')
            grid.validate_grid(path,[.27775950396060956])
            for expected in ([.2777594],[.27775950396060956,.3],[float('nan')]):
                with self.subTest(expected=expected),self.assertRaises(ValueError):grid.validate_grid(path,expected)

    def test_native_reuse_requires_success_and_matching_input_log_and_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'previous/2.21';old.mkdir(parents=True);run=old/'single';run.mkdir();new=root/'new';new.mkdir()
            for name in ('job.inp','job.log','job.sta','job.rout'):(run/name).write_text(name)
            meta=dict(binary_sha256='native',fixture_sha256='fixture',parts=20,substeps=3,period=.427,fixed_increment=.427/60)
            entry=dict(name='single',state='completed',native_exit=0,timeout=False,input_sha256=grid.sha256(run/'job.inp'),log_sha256=grid.sha256(run/'job.log'))
            receipt=old/'qualification.json';receipt.write_text(json.dumps(dict(meta,runs=[entry])))
            result=grid.reuse_completed(root/'previous','2.21','single',new,meta,entry['input_sha256'])
            self.assertEqual(result['native_exit'],0)
            self.assertEqual((new/'job.rout').read_text(),'job.rout')
            for change in ('exit','timeout','input','log','binary'):
                altered=dict(entry);metadata=dict(meta)
                if change=='exit':altered['native_exit']=201
                elif change=='timeout':altered['timeout']=True
                elif change=='input':altered['input_sha256']='bad'
                elif change=='log':altered['log_sha256']='bad'
                else:metadata['binary_sha256']='other'
                receipt.write_text(json.dumps(dict(meta,runs=[altered])))
                with self.subTest(change=change),self.assertRaises(ValueError):
                    grid.reuse_completed(root/'previous','2.21','single',new,metadata,entry['input_sha256'])

    def test_same_grid_spans_the_requested_period_and_keeps_solver_settings(self):
        text,period,dt=grid.fixed_input(TEXT,20,3)
        self.assertIn('*STATIC,DIRECT,RELAXATION,RATIO=1e-8,STEPS=2000',text)
        data=text.split('*STATIC,DIRECT,')[1].splitlines()[1].split(',')
        self.assertLess(abs(Decimal(data[0])*60-Decimal('.42732231378555319')),Decimal('1e-25'))
        self.assertEqual(Decimal(data[0]),Decimal(data[3]))
        self.assertEqual(period,.42732231378555319)
        self.assertAlmostEqual(dt*60,period)
        self.assertIn('*CLOAD,AMPLITUDE=RAMP',text)

    def test_implicit_load_amplitude_and_restarted_input_are_rejected(self):
        for text in (TEXT.replace('*CLOAD,AMPLITUDE=RAMP','*CLOAD'), '*RESTART,READ,STEP=1\n'+TEXT):
            with self.subTest(text=text),self.assertRaises(ValueError):
                grid.fixed_input(text,20,3)

    def test_unchanged_initial_temperature_is_allowed_but_a_ramp_is_not(self):
        initial='*INITIAL CONDITIONS,TYPE=TEMPERATURE\nNall,1.\n'
        source=initial+TEXT.replace('*CLOAD,','*TEMPERATURE\nNall,1.\n*CLOAD,')
        grid.fixed_input(source,20,3)
        with self.assertRaisesRegex(ValueError,'explicit amplitudes'):
            grid.fixed_input(source.replace('*TEMPERATURE\nNall,1.','*TEMPERATURE\nNall,.5'),20,3)
        # Preflight the actual fixture, including its large initial stress block.
        text,period,dt=grid.fixed_input((ROOT/'tests/data/issue020-r160.inp').read_text(),20,3)
        self.assertIn('*TEMPERATURE\nNall, 1.',text)
        self.assertAlmostEqual(dt*60,period)

    def test_wrong_procedures_and_invalid_periods_are_rejected(self):
        for text in (TEXT.replace('RELAXATION','RIKS'),TEXT.replace('RELAXATION','STABILIZE'),
                     TEXT.replace('.42732231378555319','NaN'),TEXT+TEXT):
            with self.subTest(text=text),self.assertRaises(ValueError):
                grid.fixed_input(text,20,3)
        with self.assertRaises(ValueError):grid.fixed_input(TEXT,0,3)


if __name__=='__main__':unittest.main()
