"""The combined runner must resolve benchmarks, including colliding helper names."""
from pathlib import Path
import subprocess
import sys
import unittest


class BenchmarkImports(unittest.TestCase):
    def test_runner_imports_executable_benchmark_modules(self):
        directory = Path(__file__).resolve().parents[1] / "benchmarks"
        result = subprocess.run(
            [sys.executable, "-c",
             "import run; assert all(callable(getattr(module, 'run', None)) "
             "for module in run.BENCHMARKS.values())"],
            cwd=directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
