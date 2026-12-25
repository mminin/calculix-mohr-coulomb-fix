"""A correction floor needs both length and instantaneous-force round-off."""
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
spec = importlib.util.spec_from_file_location('roundoff_actual', ROOT/'verify/issue021/actual_correction.py')
candidate = importlib.util.module_from_spec(spec); spec.loader.exec_module(candidate)

SOURCE = r'''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
typedef int ITG;
int gate(double correction,double increment,double residual,double force,
         double length,double shift,int corrupt){
    ITG nmethod[]={1},ithermal[]={1},ne[]={1},nmat[]={1},mi[]={0,3,1};
    ITG ipkon[]={0,0},ielmat[]={1,1},nelcon[]={-53,1},nk[]={8},kon[8];
    ITG istep[]={1},iinc[]={1},icutb[]={0},iit[]={2};
    char lakon[16]={'C','3','D','8',' ',' ',' ',' ','C','?','?','?'};
    double cam[]={correction},uam[]={increment},c2[]={.01};
    double qa[]={force},ram[]={residual},co[24],vold[32]={0};
    int iconvergence=1;
    for(int n=0;n<8;n++){
        kon[n]=n+1;vold[4*n+1]=.001*length;
        for(int j=0;j<3;j++)co[3*n+j]=shift+length*((n>>j)&1);
    }
    if(corrupt==1)co[0]=NAN;
    if(corrupt==2)kon[0]=9;
    if(corrupt==3)*ne=2; /* supported plus unknown MC geometry */
    if(corrupt==4){mi[2]=2;ielmat[1]=2;} /* invalid layer after MC */
    /* reset kscale */
    return iconvergence;
}
'''


class RoundoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); d = Path(cls.temp.name)
        (d/'gate.c').write_text(candidate.instrument_scoped(SOURCE))
        subprocess.run(['cc', '-std=c99', '-Wall', '-Werror', '-shared', '-fPIC',
                        str(d/'gate.c'), '-o', str(d/'gate.so')], check=True, capture_output=True)
        cls.library = ctypes.CDLL(str(d/'gate.so')); cls.gate = cls.library.gate
        cls.gate.argtypes = [ctypes.c_double]*6+[ctypes.c_int]; cls.gate.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def check(self, correction=1e-19, increment=1e-19, residual=1e-16,
              force=1., length=1., shift=0., corrupt=0):
        return self.gate(correction, increment, residual, force, length, shift, corrupt)

    def test_zero_increment_noise_passes_at_unit_conversions_and_translations(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            for length in (1e-9, 1., 1e9):
                for offset in (0., 1e6*length):
                    with self.subTest(length=length, shift=offset):
                        self.assertEqual(self.check(correction=1e-19*length, increment=1e-19*length,
                            force=length**2, residual=1e-16*length**2, length=length, shift=offset), 1)

    def test_neither_real_correction_nor_non_roundoff_force_can_use_floor(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(correction=1e-10, increment=1e-9), 0)
            self.assertEqual(self.check(residual=1e-8), 0)
            self.assertEqual(self.check(force=1e-25, residual=1e-30), 0)
            self.assertEqual(self.check(correction=.0591, increment=1.), 0)

    def test_both_machine_scale_boundaries_are_enforced(self):
        bound = 64*np.finfo(float).eps
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(correction=bound, increment=0., residual=bound), 1)
            self.assertEqual(self.check(correction=np.nextafter(bound, np.inf), increment=0.), 0)
            self.assertEqual(self.check(correction=bound, increment=0.,
                                        residual=np.nextafter(bound, np.inf)), 0)

    def test_bad_geometry_or_connectivity_is_not_a_numerical_exception(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            for corrupt in (1, 2):
                with self.subTest(corrupt=corrupt):
                    self.assertEqual(self.check(correction=0., corrupt=corrupt), 0)

    def test_unknown_geometry_disables_floor_and_all_material_layers_are_checked(self):
        with patch.dict(os.environ, CCX_REQUIRE_ACTUAL_CORRECTION='1'):
            self.assertEqual(self.check(corrupt=3), 0)
            self.assertEqual(self.check(correction=.005, increment=1., corrupt=3), 1)
            self.assertEqual(self.check(correction=0., corrupt=4), 0)


if __name__ == '__main__': unittest.main()
