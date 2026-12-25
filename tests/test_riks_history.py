"""Continuation reporting must distinguish an accepted prefix from its goal."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"verify"))
from riks_history import summarize


class RiksHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.status = self.directory/"status.json"
        self.status.write_text(json.dumps(dict(exit=0,timeout=False)))
        (self.directory/"job.riks").write_text("# accepted states\n3 1 .1 .2 1 2 0 0 0\n3 2 .2 .15 -1 2 0 .1 0\n")
        (self.directory/"job.sta").write_text("3 1 1 3 1.1 .1 .1\n3 2 1U 4 1.1 .1 .1\n3 2 2 3 1.2 .2 .1\n")

    def test_completed_segment_is_not_full_mapped_release(self):
        report = summarize(self.directory,.2,offset=.94,scale=.06)
        self.assertTrue(report["segment_complete"])
        self.assertFalse(report["mapped_target_reached"])
        self.assertAlmostEqual(report["mapped_peak_factor"],.952)
        self.assertEqual(report["load_decrease_increments"],[2])
        self.assertEqual(report["negative_stiffness_states"],1)

    def test_zero_exit_prefix_and_wrong_factor_bound_do_not_complete(self):
        self.assertFalse(summarize(self.directory,1.)["segment_complete"])
        self.assertFalse(summarize(self.directory,1.,max_factor=.3)["segment_complete"])
        with self.assertRaisesRegex(ValueError,"continued beyond"):
            summarize(self.directory,1.,max_factor=.1)
        path = self.directory/"job.riks"
        path.write_text(path.read_text().replace(".1 .2 1 2",".1 .05 1 2"))
        self.assertTrue(summarize(self.directory,1.,max_factor=.1)["segment_complete"])

    def test_failed_interrupted_and_timed_out_segments_are_not_successes(self):
        for status in (dict(exit=201,timeout=False),dict(exit=-15,timeout=False,interrupted=True),
                       dict(exit=None,timeout=True)):
            self.status.write_text(json.dumps(status))
            with self.subTest(status=status):
                report = summarize(self.directory,.2,target=.1)
                self.assertFalse(report["segment_complete"])
                self.assertFalse(report["mapped_target_reached"])

    def test_history_requires_complete_finite_ordered_accepted_records(self):
        path = self.directory/"job.riks"
        for text in ("3 2 .2 .2 1 2 0 0 0\n", "3 1 .1 nan 1 2 0 0 0\n",
                     "3 1 .1 .2 1 2 0 0 0\n3 1 .2 .3 1 2 0 0 0\n",
                     "3 1 .1 .2 1 2 0 0 0\n3 2 .3 .4 1 2 0 0 0\n",
                     "3 1 .1 .2 1\n"):
            path.write_text(text)
            with self.subTest(text=text),self.assertRaises(ValueError):
                summarize(self.directory,.2)


if __name__ == "__main__":
    unittest.main()
