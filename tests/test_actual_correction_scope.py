"""Scope the strict candidate by active native MC assignments, not names."""
import ctypes
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('scoped_actual', ROOT/'verify/issue021/actual_correction.py')
candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)

SOURCE = r'''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef int ITG;
int gate(int model,int accepted,int method,int thermal,double correction,double increment){
    ITG nmethod[]={method},ithermal[]={thermal},ne[]={1},nmat[]={2};
    ITG mi[]={0,3,1},ipkon[]={0,0},ielmat[]={1,0,0,0},nelcon[]={-53,1,0,0};
    ITG nk[]={1},kon[]={1};
    ITG istep[]={1},iinc[]={1},icutb[]={0},iit[]={2};
    char lakon[16]={'C'};
    double cam[]={correction},uam[]={increment},c2[]={.01};
    double co[3]={0},vold[4]={0},qa[]={1.},ram[]={.001};
    int iconvergence=accepted;
    if(model==0)nelcon[0]=2;                 /* ordinary elastic material */
    if(model==2)ielmat[0]=2;                 /* unused MC material card */
    if(model==3)ipkon[0]=-1;                 /* inactive MC element */
    if(model==4)lakon[0]='E';                /* non-continuum element */
    if(model==5){mi[2]=2;ielmat[0]=2;ielmat[1]=1;} /* MC layer two */
    if(model==6)ielmat[0]=3;                 /* invalid active assignment */
    if(model==7)mi[2]=0;                    /* invalid native stride */
    if(model==8)ielmat[0]=0;                 /* unassigned material layer */
    /* reset kscale */
    return iconvergence;
}
'''


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.root = Path(cls.temp.name)
        p = cls.root/'scope.c'; p.write_text(candidate.instrument_scoped(SOURCE))
        subprocess.run(['cc', '-std=c99', '-Wall', '-Werror', '-shared', '-fPIC',
                        str(p), '-o', str(cls.root/'scope.so')], check=True, capture_output=True)
        cls.library = ctypes.CDLL(str(cls.root/'scope.so')); cls.gate = cls.library.gate
        cls.gate.argtypes = [ctypes.c_int]*4+[ctypes.c_double]*2; cls.gate.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check(self, model=1, accepted=1, method=1, thermal=1, correction=.0591, increment=1.):
        return self.gate(model, accepted, method, thermal, correction, increment)

    def test_active_mc_and_later_layer_reject_oversized_actual_correction(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(), 0); self.assertEqual(self.check(model=5), 0)
            self.assertEqual(self.check(correction=.005), 1)

    def test_unrelated_models_and_unused_mc_cards_retain_native_acceptance(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            for model in (0, 2, 3, 4, 8):
                with self.subTest(model=model): self.assertEqual(self.check(model=model), 1)

    def test_invalid_active_metadata_fails_closed(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            for model in (6, 7):
                with self.subTest(model=model): self.assertEqual(self.check(model=model, correction=0.), 0)

    def test_disabled_candidate_and_nonstatic_procedures_retain_policy(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='0'):
            self.assertEqual(self.check(), 1)
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(method=4), 1)
            self.assertEqual(self.check(thermal=2), 1)
            self.assertEqual(self.check(thermal=3), 0)
            self.assertEqual(self.check(accepted=0, correction=0.), 0)

    def test_native_declaration_and_call_extension_is_unambiguous(self):
        self.assertEqual(candidate.append_native_argument('void checkconvergence(ITG *a);', 'ITG *nelcon'),
                         'void checkconvergence(ITG *a,ITG *nelcon);')
        self.assertEqual(candidate.append_native_argument('checkconvergence(a);', 'nelcon'),
                         'checkconvergence(a,nelcon);')
        for bad in ('nothing', 'checkconvergence(a);checkconvergence(b);'):
            with self.subTest(text=bad), self.assertRaises(ValueError):
                candidate.append_native_argument(bad, 'nelcon')


if __name__ == '__main__': unittest.main()
