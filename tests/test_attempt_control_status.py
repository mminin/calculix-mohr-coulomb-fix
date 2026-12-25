"""A crashed or silent solver must never qualify relaxation attempt control."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AttemptStatusTests(unittest.TestCase):
    def run_fixture(self, body):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            binary = directory/'solver'
            binary.write_text('#!'+sys.executable+'\n'+body)
            binary.chmod(0o755)
            return subprocess.run([sys.executable, str(ROOT/'verify/issue027/check_attempts.py'),
                                   str(binary), str(directory/'runs'), '200'],
                                  capture_output=True, text=True, timeout=10)

    def test_crash_silent_success_and_unrelated_failure_are_rejected(self):
        for code in (0, 139, 201):
            with self.subTest(code=code):
                result = self.run_fixture(f'import sys\nsys.exit({code})\n')
                self.assertEqual(result.returncode, 1, result.stdout+result.stderr)
                self.assertIn('abnormal solver exit', result.stdout)

    def test_recognized_budget_stop_is_classified_and_later_relaxation_rejected(self):
        log = (' increment 1 attempt 1\n'
               ' relaxation: step 1 increment 1 200 pseudo-steps, unbalanced ratio 1.0 '
               '(NO EQUILIBRIUM; velocities in .relax)\n')
        for later in ('', ' relaxation: step 1 increment 1 2 pseudo-steps, unbalanced ratio 1.0 (material cutback)\n'):
            with self.subTest(later=bool(later)):
                body = ("from pathlib import Path\nimport sys\n"
                        "Path('job.relax').write_text('# fixture mechanism output\\n')\n"
                        f"print({log+later+' *ERROR: too many cutbacks'!r})\nsys.exit(201)\n")
                result = self.run_fixture(body)
                self.assertEqual(result.returncode, 1 if later else 0, result.stdout+result.stderr)


if __name__ == '__main__':
    unittest.main()
