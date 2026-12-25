"""Native-only full suites retain invocation and required-output checks."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeSuiteTests(unittest.TestCase):
    def run_suite(self, option='--full-patched', code=0, output=True):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); shutil.copytree(ROOT/'scripts', root/'scripts')
            test = root/'_work/master/patched/test'; test.mkdir(parents=True)
            (test/'case.inp').write_text('fixture\n'); (test/'case.dat.ref').write_text('field\n')
            (test/'compare').write_text('''for i in *.inp; do
    "$CCX_CHECKED" "${i%.inp}"
done
: > error.$$
''')
            binary = root/'_install/bin/ccx-master-patched'; binary.parent.mkdir(parents=True)
            binary.write_text('#!/bin/sh\n'+('echo field > "$1.dat"\n' if output else '')+f'exit {code}\n')
            binary.chmod(0o755)
            result = subprocess.run(['sh', str(root/'scripts/test.sh'), 'master', option], capture_output=True, text=True)
            statuses = root/'_work/master/test-full-patched/solver-status.txt'
            return result, statuses.read_text() if statuses.exists() else ''

    def test_native_only_needs_no_stock_and_keeps_status_records(self):
        result, records = self.run_suite()
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        self.assertEqual(records, 'case 0\n')
        self.assertIn('numerical output comparison is still required', result.stdout)

    def test_full_still_requires_stock(self):
        result, _ = self.run_suite(option='--full')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ccx-master-stock not found', result.stderr)

    def test_native_failure_and_missing_output_are_not_success(self):
        for kwargs in (dict(code=1), dict(output=False)):
            result, _ = self.run_suite(**kwargs)
            self.assertNotEqual(result.returncode, 0, result.stdout+result.stderr)


if __name__ == '__main__':
    unittest.main()
