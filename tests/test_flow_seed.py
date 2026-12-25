"""Independent roots and native selector controls for diagnostic flow seeds."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue020'))
from flow_seed import coefficient, find_seed, yield_check
from validate_seed import compare_root, instrument, SPOOL


class AnalyticOperator:
    def __init__(self, singular=False, mutate=False):
        self.constants = np.array([1., .25, 3., 1.5, 0., 0., 0.])
        self.history = np.zeros((1, 7)); self.n = 1
        self.singular = singular; self.mutate = mutate; self.histories = []
    def evaluate(self, q):
        self.histories.append(self.history.copy())
        if self.mutate:
            self.history[0, 6] += 1.
        target = (self.constants[3]-1)**2
        return np.array([target-q[0]]), sparse.csr_matrix([[0. if self.singular else 1.]]), np.zeros((1, 6)), np.zeros((1, 7))


class FlowTests(unittest.TestCase):
    def test_final_root_uses_original_exact_constants_and_unchanged_history(self):
        op = AnalyticOperator(); original = op.constants.copy()
        report, seed = find_seed(op, start=20.)
        self.assertTrue(report['original_physics_root_found'])
        self.assertAlmostEqual(seed['correction'][0], .25)
        self.assertLess(abs(seed['residual'][0]), 1e-14)
        np.testing.assert_array_equal(op.constants, original)
        self.assertTrue(all(np.array_equal(h, np.zeros((1, 7))) for h in op.histories))
        self.assertGreater(len(report['stages']), 2)

    def test_budget_or_singular_start_never_emits_an_original_physics_seed(self):
        for singular, budget in ((False, 1), (True, 20)):
            op = AnalyticOperator(singular=singular); original = op.constants.copy()
            report, seed = find_seed(op, start=20., max_evaluations=budget)
            self.assertIsNone(seed); self.assertFalse(report['original_physics_root_found'])
            np.testing.assert_array_equal(op.constants, original)
            self.assertLessEqual(report['evaluations'], budget)

    def test_mutated_accepted_history_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'history changed'):
            find_seed(AnalyticOperator(mutate=True), start=20.)

    def test_invalid_start_and_budgets_are_rejected(self):
        for kwargs in ({'start': 0.}, {'start': 31.}, {'start': float('nan')},
                       {'timeout': -1.}, {'step': 0.}, {'max_evaluations': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                find_seed(AnalyticOperator(), **kwargs)
        for angle in (-1., 90., float('nan')):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                coefficient(angle)

    def test_yield_checks_use_principal_stresses_and_both_surfaces(self):
        constants = np.array([1., .25, 3., 1., 0., 0., 0.])
        # sigma1=.2, sigma3=.6-2sqrt(3) is exactly on MC and tension cap.
        stress = np.array([[.2, 0., .6-2*np.sqrt(3), 0., 0., 0.]])
        checks = yield_check(stress, constants, 1., .2)
        self.assertLess(max(abs(v) for v in checks.values()), 1e-14)
        bad = yield_check(stress+np.array([.1, 0., 0., 0., 0., 0.]), constants, 1., .2)
        self.assertAlmostEqual(bad['max_mc_yield_over_c'], .3)
        self.assertAlmostEqual(bad['max_cutoff_yield_over_c'], .1)

    def test_native_peeq_uses_first_state_not_a_plastic_shear_component(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp); state = np.zeros((1, 1, 7)); state[0, 0, 0] = .01234567; state[0, 0, 6] = -.4
            np.savez(path/'root.npz', correction=np.array([]), stress=np.zeros((1, 1, 6)), state=state)
            arrays = dict(co=np.zeros((623, 3)), nactdof=np.zeros((623, 4), dtype=int), vold=np.zeros((623, 4)))
            snapshot = SimpleNamespace(meta={'nk': 623, 'mt': 4}, integer=np.dtype('i4'),
                                       read=lambda name, *args: arrays[name])
            fields = [('displacements (', [(1,)], np.zeros((1, 3))),
                      ('stresses (', [(1, 1)], np.zeros((1, 6))),
                      ('equivalent plastic strain (', [(1, 1)], np.array([[.01234567]]))]
            with patch('validate_seed.Snapshot', return_value=snapshot), patch('validate_seed.read_fields', return_value=(fields, [])):
                self.assertTrue(compare_root(path, path, path)['peeq']['matches_printed_precision'])

    @unittest.skipUnless(shutil.which('cc'), 'C compiler required')
    def test_compiled_hook_seeds_only_first_native_attempt_and_explicit_enable(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d/'CalculiX.h').write_text('#include <stdio.h>\n#include <stdlib.h>\ntypedef int ITG;\n')
            (d/'seed.h').write_text('static const double diagnostic_seed[1154]={3.25};\n')
            source = '#include "CalculiX.h"\n#define spooles(...)\nvoid probe(int *istep,int iinc,int icutb,int iit,int *neq,double *b){if(0){\n'+SPOOL+'\n}\n'
            source = instrument(source)
            source += '''int main(void){
              int step=1,neq=1154; double b[1154];
              setenv("CCX_DIAG_SEED_ENABLE","1",1);
              b[0]=-1.;probe(&step,1,0,1,&neq,b);if(b[0]!=3.25)return 1;
              b[0]=-1.;probe(&step,1,1,1,&neq,b);if(b[0]!=-1.)return 2;
              b[0]=-1.;probe(&step,1,0,2,&neq,b);if(b[0]!=-1.)return 3;
              setenv("CCX_DIAG_SEED_ENABLE","0",1);
              b[0]=-1.;probe(&step,1,0,1,&neq,b);if(b[0]!=-1.)return 4;
              unsetenv("CCX_DIAG_SEED_ENABLE");
              b[0]=-1.;probe(&step,1,0,1,&neq,b);if(b[0]!=-1.)return 5;
              return 0;
            }'''
            (d/'probe.c').write_text(source)
            subprocess.run(['cc', '-std=c99', '-D_POSIX_C_SOURCE=200809L', str(d/'probe.c'), '-o', str(d/'probe')],
                           check=True, capture_output=True)
            subprocess.run([str(d/'probe')], check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
