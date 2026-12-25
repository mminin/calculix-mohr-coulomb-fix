"""Native Coriolis accuracy, normalization and nonconvergence guards."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
import check_coriolis as check


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran required')
class CoriolisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(); cls.root = Path(cls.temp.name)
        cls.libraries = {t: check.compile_library(t, cls.root/t) for t in ('2.21', 'master')}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_captured_serial_and_mt_inputs_need_and_pass_the_fix(self):
        for path in (Path(check.__file__).parent/'coriolis').glob('rotor*.json'):
            data, legacy = check.fixture(path)
            self.assertGreater(max(legacy), 1e-10)
            for target, library in self.libraries.items():
                with self.subTest(target=target, fixture=path.name):
                    result = check.assess(library, data['cc'], data['d'], data['requested_modes'], data.get('expected_modes'))
                    self.assertTrue(result['passed'], result)
                    self.assertEqual(result['modes'], data.get('expected_modes', data['requested_modes']))

    def test_analytic_gyroscopic_roots_and_scaling(self):
        # det(D-w²I+iwC)=w⁴-(100+400+3²)w²+100*400.
        expected = np.sqrt(np.sort(np.roots([1., -509., 40000.])))
        for library in self.libraries.values():
            for scale in (.001, 1., 1000.):
                cc = np.array([[0., -3.], [3., 0.]])*scale
                d = np.array([100., 400.])*scale**2
                roots, vectors = check.solve(library, cc, d, 2)
                self.assertTrue(np.allclose(roots, expected*scale, rtol=1e-10, atol=1e-12))
                self.assertLessEqual(max(check.residuals(cc, d, roots, vectors)), 1e-12)
                # Retain the legacy pivot normalization rather than exposing
                # ZGGEV's different Euclidean normalization to callers.
                self.assertTrue(all(np.any(abs(v-1.) < 1e-12) for v in vectors.T))

    def child(self, library, invalid=False):
        code = '''import sys,numpy as np
sys.path.insert(0,sys.argv[1])
import check_coriolis as c
from pathlib import Path
d=[float('nan') if sys.argv[3]=='invalid' else 100.,400.]
c.solve(Path(sys.argv[2]),[[0.,-3.],[3.,0.]],d,2)
'''
        return subprocess.run([sys.executable, '-c', code, str(Path(check.__file__).parent),
            str(library), 'invalid' if invalid else 'valid'], capture_output=True, text=True, timeout=10)

    def test_nonfinite_input_is_a_real_native_failure(self):
        for library in self.libraries.values():
            self.assertEqual(self.child(library, invalid=True).returncode, 201)

    def test_qz_failure_infinite_corrections_and_iteration_limit_fail(self):
        stub = '''
      subroutine zggev(jl,jr,n,a,lda,b,ldb,alpha,beta,vl,ldvl,
     &  vr,ldvr,work,lwork,rwork,info)
      implicit none
      character*1 jl,jr
      integer n,lda,ldb,ldvl,ldvr,lwork,info,i,j
      complex*16 a(lda,*),b(ldb,*),alpha(*),beta(*),vl(ldvl,*),
     &  vr(ldvr,*),work(*)
      real*8 rwork(*)
      info=INFO_VALUE
      do i=1,n
         alpha(i)=(1.d0,0.d0)
         beta(i)=(BETA_VALUE,0.d0)
         do j=1,n
            vr(j,i)=(0.d0,0.d0)
         enddo
         vr(i,i)=(1.d0,0.d0)
      enddo
      end
'''
        for mode, info, beta, message in (('failure', 1, '1.d0', 'LAPACK'),
                ('infinite', 0, '0.d0', 'no finite root'), ('stalled', 0, '1.d0', 'no convergence')):
            directory = self.root/mode; directory.mkdir()
            f = directory/'stub.f'; f.write_text(stub.replace('INFO_VALUE', str(info)).replace('BETA_VALUE', beta))
            lib = check.compile_library('2.21', directory/'build', qz_stub=f)
            result = self.child(lib)
            self.assertEqual(result.returncode, 201, result.stdout+result.stderr)
            self.assertIn(message, result.stdout)


if __name__ == '__main__':
    unittest.main()
