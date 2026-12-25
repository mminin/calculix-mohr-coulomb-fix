"""The solver-level apex regression must reject failed runs and bad controls."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import apex_stiffness


class ApexStiffnessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="calculix-apex-stiffness-")
        self.addCleanup(self.tmp.cleanup)
        self.directory = self.tmp.name
        _, self.stress, self.peeq = apex_stiffness.reference()

    def test_complete_matching_results_pass(self):
        with patch.object(apex_stiffness, "attempt", return_value=(0, self.stress, self.peeq, self.directory)):
            result = apex_stiffness.run(self.directory, "fixed")
        self.assertEqual(result[0].status, "pass")

    def test_failed_incomplete_or_nonfinite_results_fail(self):
        invalid = self.stress.copy(); invalid[-1, 0] = np.nan
        invalid_peeq = self.peeq.copy(); invalid_peeq[-1] = np.nan
        for record in ((201, self.stress, self.peeq, self.directory),
                       (0, self.stress[:-1], self.peeq[:-1], self.directory),
                       (0, invalid, self.peeq, self.directory), (0, self.stress, invalid_peeq, self.directory)):
            with self.subTest(rc=record[0], n=len(record[1])):
                with patch.object(apex_stiffness, "attempt", return_value=record):
                    result = apex_stiffness.run(self.directory, "fixed")
                self.assertEqual(result[0].status, "fail")

    def test_negative_control_requires_a_valid_preload_and_convergence_stop(self):
        (Path(self.directory)/"ccx.log").write_text(" *ERROR: too many iterations needed\n")
        good = (0, self.stress, self.peeq, self.directory)
        expected = (201, self.stress[:1], self.peeq[:1], self.directory)
        for before, status in ((expected, "ctrl"), (good, "noctrl"),
                               ((1, np.zeros((0, 6)), np.zeros(0), self.directory), "noctrl"),
                               ((201, self.stress[:1], np.zeros(0), self.directory), "noctrl"),
                               ((None, self.stress[:1], self.peeq[:1], self.directory), "noctrl")):
            with self.subTest(status=status, rc=before[0]):
                with patch.object(apex_stiffness, "attempt", side_effect=[good, before]):
                    result = apex_stiffness.run(self.directory, "fixed", before="0001-0003")
                self.assertEqual(result[1].status, status)


if __name__ == "__main__":
    unittest.main()
