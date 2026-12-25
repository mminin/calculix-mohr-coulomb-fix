"""The opt-in actual-correction gate can reject acceptance, never grant it."""
import ctypes
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('actual_correction', ROOT/'verify/issue021/actual_correction.py')
candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)

SOURCE = '''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef int ITG;
int gate(int accepted,int method,int thermal,double correction,double increment,double tolerance){
    ITG nmethod[1]={method},ithermal[1]={thermal};
    double cam[1]={correction},uam[1]={increment},c2[1]={tolerance};
    int iconvergence=accepted;
    /* reset kscale */
    return iconvergence;
}
'''


class ActualCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.root = Path(cls.temp.name)
        p = cls.root/'gate.c'; p.write_text(candidate.instrument(SOURCE))
        subprocess.run(['cc', '-std=c99', '-Wall', '-Werror', '-shared', '-fPIC', str(p),
                        '-o', str(cls.root/'gate.so')], check=True, capture_output=True)
        cls.library = ctypes.CDLL(str(cls.root/'gate.so'))
        cls.gate = cls.library.gate
        cls.gate.argtypes = [ctypes.c_int]*3+[ctypes.c_double]*3
        cls.gate.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check(self, accepted=1, method=1, thermal=1, correction=.0591, increment=1., tolerance=.01):
        return self.gate(accepted, method, thermal, correction, increment, tolerance)

    def test_only_explicit_one_enables_the_private_candidate(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CCX_REQUIRE_ACTUAL_CORRECTION', None)
            self.assertEqual(self.check(), 1)
            for value in ('', '0', '01', 'true', '1 '):
                os.environ['CCX_REQUIRE_ACTUAL_CORRECTION'] = value
                self.assertEqual(self.check(), 1)
            os.environ['CCX_REQUIRE_ACTUAL_CORRECTION'] = '1'
            self.assertEqual(self.check(), 0)

    def test_actual_relative_limit_and_zero_increment(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(correction=.01), 1)
            self.assertEqual(self.check(correction=np.nextafter(.01, np.inf)), 0)
            self.assertEqual(self.check(correction=1e-10, increment=1e-9), 0)
            self.assertEqual(self.check(correction=0., increment=0.), 1)
            self.assertEqual(self.check(correction=1e-20, increment=0.), 0)

    def test_rejected_native_state_cannot_be_promoted(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(accepted=0, correction=0.), 0)

    def test_thermal_and_dynamic_policies_unchanged(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(thermal=2), 1)
            self.assertEqual(self.check(method=4), 1)
            self.assertEqual(self.check(method=-1), 1)
            self.assertEqual(self.check(thermal=3), 0)

    def test_nonfinite_negative_or_overflowing_scales_fail_closed(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            for changes in (dict(correction=float('nan')), dict(correction=float('inf')),
                            dict(increment=float('nan')), dict(tolerance=float('inf')),
                            dict(correction=-1.), dict(increment=-1.), dict(tolerance=-1.),
                            dict(increment=1e308, tolerance=1e308)):
                with self.subTest(changes=changes):
                    self.assertEqual(self.check(**changes), 0)

    def test_unrecognized_or_repeated_instrumentation_is_rejected(self):
        with self.assertRaises(ValueError): candidate.instrument('unsupported source')
        with self.assertRaises(ValueError): candidate.instrument(candidate.instrument(SOURCE))
        with self.assertRaises(ValueError): candidate.instrument(SOURCE+candidate.ANCHOR)


if __name__ == '__main__': unittest.main()
