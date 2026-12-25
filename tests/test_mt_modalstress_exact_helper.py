"""Compiled tests of the actual candidate derivative C code (modalstress_exact.c).

Oracle: von Mises from principal stresses (eigvalsh of the full tensor), an
independent formula, and its central/forward finite differences.
"""
import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'verify/issue029/modalstress/modalstress_exact.c'


def tensor(v):
    xx, yy, zz, xy, yz, zx = v
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]], float)


def vm_oracle(v):
    p = np.linalg.eigvalsh(tensor(v))
    return float(np.sqrt(((p[0]-p[1])**2+(p[1]-p[2])**2+(p[2]-p[0])**2)/2))


@unittest.skipUnless(shutil.which('gcc'), 'gcc required')
class ExactHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        lib = Path(cls.tmp.name)/'libms.so'
        subprocess.run(['gcc', '-O2', '-shared', '-fPIC', '-o', str(lib), str(SOURCE), '-lm'], check=True)
        cls.lib = ctypes.CDLL(str(lib))
        D = ctypes.POINTER(ctypes.c_double)
        cls.lib.modalstress_vm_dir.argtypes = [D, D, D, D]
        cls.lib.modalstress_vm_dir.restype = ctypes.c_int
        cls.lib.modalstress_ks_valid.argtypes = [ctypes.c_double]*3
        cls.lib.modalstress_ks_valid.restype = ctypes.c_int
        cls.lib.modalstress_ks_derivative.argtypes = [ctypes.c_double]*3+[D]
        cls.lib.modalstress_ks_derivative.restype = ctypes.c_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def call(self, s, ds):
        a = (ctypes.c_double*6)(*s); b = (ctypes.c_double*6)(*ds)
        vm, dvm = ctypes.c_double(), ctypes.c_double()
        status = self.lib.modalstress_vm_dir(a, b, ctypes.byref(vm), ctypes.byref(dvm))
        return status, vm.value, dvm.value

    def test_random_tensors_match_principal_stress_oracle(self):
        rng = np.random.default_rng(29)
        for _ in range(200):
            s = rng.normal(size=6)*10.**rng.integers(-3, 9)
            ds = rng.normal(size=6)*10.**rng.integers(-3, 9)
            status, vm, dvm = self.call(s, ds)
            self.assertEqual(status, 0)
            self.assertAlmostEqual(vm/vm_oracle(s), 1., delta=1e-12)
            t = 1e-5*vm_oracle(s)/max(np.abs(ds).max(), 1e-300)
            fd = (vm_oracle(s+t*ds)-vm_oracle(s-t*ds))/(2*t)
            self.assertLessEqual(abs(dvm-fd), 1e-6*np.abs(ds).max()*3)

    def test_shear_factor_and_trace_invariance(self):
        status, vm, dvm = self.call([0, 0, 0, 2., 0, 0], [0, 0, 0, 1., 0, 0])
        self.assertEqual(status, 0)
        self.assertAlmostEqual(vm, 2*np.sqrt(3), places=14)
        self.assertAlmostEqual(dvm, np.sqrt(3), places=14)
        s = np.array([3., -1., 2., .5, -.7, .2]); ds = np.array([.1, .4, -.3, .2, .1, -.5])
        base = self.call(s, ds)
        for p in (7., -1e3):
            shifted = self.call(s+p*np.array([1, 1, 1, 0, 0, 0]), ds-p*np.array([1, 1, 1, 0, 0, 0]))
            self.assertAlmostEqual(shifted[1], base[1], delta=1e-12*abs(p))
            self.assertAlmostEqual(shifted[2], base[2], delta=1e-12*abs(p))

    def test_zero_von_mises_uses_one_sided_derivative(self):
        for s in ([0.]*6, [5., 5., 5., 0, 0, 0]):
            ds = np.array([1., -2., .5, .3, 0., -.1])
            status, vm, dvm = self.call(s, ds)
            self.assertEqual((status, vm), (1, 0.))
            t = 1e-8
            self.assertAlmostEqual(dvm, (vm_oracle(np.array(s)+t*ds)-vm_oracle(s))/t, delta=1e-6)
            self.assertAlmostEqual(dvm, vm_oracle(ds), delta=1e-12)

    def test_nonfinite_inputs_are_rejected(self):
        good = [1., 2., 3., .1, .2, .3]
        for bad in (float('nan'), float('inf'), -float('inf')):
            for i in range(6):
                v = list(good); v[i] = bad
                self.assertEqual(self.call(v, good)[0], -1)
                self.assertEqual(self.call(good, v)[0], -1)
        self.assertEqual(self.call([1e200]*3+[1e200, 0, 0], good)[0], -1)

    def test_ks_parameters_must_be_finite_positive(self):
        self.assertEqual(self.lib.modalstress_ks_valid(10., 5e7, 3.), 1)
        for bad in ((0., 5e7, 3.), (10., 0., 3.), (10., -5e7, 3.), (10., 5e7, 0.),
                    (float('nan'), 5e7, 3.), (10., float('inf'), 3.), (10., 5e7, float('inf'))):
            self.assertEqual(self.lib.modalstress_ks_valid(*bad), 0, bad)

    def test_final_ks_normalization_cannot_overflow_silently(self):
        result = ctypes.c_double()
        f = self.lib.modalstress_ks_derivative
        self.assertEqual(f(6., 2., 3., ctypes.byref(result)), 1)
        self.assertEqual(result.value, 1.)
        for values in ((1e308, .01, 1.), (1., 1., 1e-310),
                       (float('nan'), 1., 1.), (1., 0., 1.), (1., 1., 0.)):
            with self.subTest(values=values):
                self.assertEqual(f(*values, ctypes.byref(result)), 0)


if __name__ == '__main__':
    unittest.main()
