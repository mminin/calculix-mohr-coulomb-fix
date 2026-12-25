"""Native mass bounds must handle unloading, zero plastic rows and invalid inputs."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('cc'), 'C compiler required for native mass controls')
class MassBoundTests(unittest.TestCase):
    def test_native_unloading_and_invalid_mass_controls(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary)/'mass-bound'
            subprocess.run(['cc', '-std=c99', '-O2', '-I', str(ROOT/'relax/stage2'),
                            str(ROOT/'verify/issue027/mass_bound.c'), '-lm', '-o', str(binary)],
                           check=True, capture_output=True, text=True)
            good = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(good.returncode, 0, good.stdout+good.stderr)
            self.assertIn('stable elastic bound', good.stdout)
            for case in ('zero-elastic', 'nan-current'):
                with self.subTest(case=case):
                    bad = subprocess.run([str(binary), case], capture_output=True, text=True)
                    self.assertEqual(bad.returncode, 201, bad.stdout+bad.stderr)
                    self.assertIn('*ERROR in STATIC,RELAXATION', bad.stderr)


if __name__ == '__main__':
    unittest.main()
