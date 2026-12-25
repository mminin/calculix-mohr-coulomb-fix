"""Reject incomplete or inconsistent excavation acceptance artifacts."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"verify"))
from excavation_fields import audit


class ExcavationFieldTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.input = "*NODE\n1,0,0,0\n*ELEMENT,TYPE=CPE8\n4,1,1,1,1,1,1,1,1\n"
        (self.directory/"job.inp").write_text(self.input)
        (self.directory/"manifest.json").write_text(json.dumps(dict(
            input_sha256=hashlib.sha256(self.input.encode()).hexdigest(), binary_sha256="test")))
        (self.directory/"status.json").write_text(json.dumps(dict(exit=0, timeout=False)))
        self.sta = "1 1 1 2 1 1 1\n2 1 1U 4 1 0 1\n2 1 2 2 2 1 1\n"
        (self.directory/"job.sta").write_text(self.sta)
        self.data = ("equivalent plastic strain and time 1\n" +
                     "".join(f"4 {point} 0\n" for point in range(1, 28)) +
                     "equivalent plastic strain and time 2\n" +
                     "".join(f"4 {point} .01\n" for point in range(1, 28)) +
                     "displacements (node) and time 2\n1 .2 0 0\n")
        (self.directory/"job.dat").write_text(self.data)

    def test_complete_fields_with_rejected_sta_attempt(self):
        report = audit(self.directory)
        self.assertTrue(report["passed"])
        self.assertEqual(report["frames"], dict(P=2, U=1))
        self.assertEqual(report["integration_points"], 27)
        self.assertEqual(report["maximum_printed_peeq"], .01)
        self.assertEqual(report["minimum_printed_peeq_increment"], 0.)

    def test_rejects_failed_process_prefix_and_changed_input(self):
        for status in (dict(exit=201, timeout=False), dict(exit=None, timeout=True),
                       dict(exit=False, timeout=False), dict(exit=0, timeout=False, interrupted=True)):
            (self.directory/"status.json").write_text(json.dumps(status))
            with self.subTest(status=status), self.assertRaises(ValueError):
                audit(self.directory)
        (self.directory/"status.json").write_text(json.dumps(dict(exit=0, timeout=False)))
        (self.directory/"job.sta").write_text("1 1 1 2 1 1 1\n")
        with self.assertRaises(ValueError):
            audit(self.directory)
        (self.directory/"job.sta").write_text(self.sta)
        (self.directory/"job.inp").write_text(self.input+"** changed\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            audit(self.directory)

    def test_rejects_missing_duplicate_nonfinite_and_decreasing_fields(self):
        bad = (self.data.replace("4 27 .01\n", ""),
               self.data.replace("4 27 .01\n", "4 26 .01\n"),
               self.data.replace("4 27 .01\n", "4 27 nan\n"),
               self.data.replace("1 .2 0 0\n", "1 inf 0 0\n"),
               self.data.replace("4 1 0\n", "4 1 .02\n"),
               self.data.replace("displacements (node) and time 2", "displacements (node) and time 1.999999"),
               self.data+"displacements (node) and time 2\n1 .2 0 0\n")
        for data in bad:
            (self.directory/"job.dat").write_text(data)
            with self.subTest(data=data[-100:]), self.assertRaises(ValueError):
                audit(self.directory)


if __name__ == "__main__":
    unittest.main()
