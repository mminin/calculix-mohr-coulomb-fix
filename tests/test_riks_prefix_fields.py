"""Reject misleading acceptance and corrupt sampled fields in interrupted runs."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'))
from riks_prefix_fields import audit


class PrefixAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.write('job.inp', '*NODE\n'+''.join(f'{n},0,0,0\n' for n in range(1, 9))
                   +'*ELEMENT,TYPE=CPE8\n1,1,2,3,4,5,6,7,8\n')
        self.write('manifest.json', json.dumps(dict(input_sha256=hashlib.sha256(
            (self.d/'job.inp').read_bytes()).hexdigest())))
        self.write('status.json', json.dumps(dict(exit=-15, timeout=False, interrupted=True)))
        self.write('job.riks', '3 1 .1 .2 1 1 0 .01 0\n3 2 .2 .19 -1 1 0 .009 0\n')
        # A rejected attempt has a larger residual; only the accepted iteration counts.
        self.write('job.sta', '3 1 1 2 2.1 .1 .1\n3 2 1U 4 2.2 .2 .1\n3 2 2 3 2.2 .2 .1\n')
        self.write('job.cvg', '3 1 1 2 0 1e-7 .1\n3 2 1 4 0 100 10\n3 2 2 3 0 2e-7 .2\n')
        self.write('job.dat', self.peeq(1, .001)+self.peeq(2, .002))
        self.write('job.frd', self.disp(1, .01)+self.disp(2, .009))

    def write(self, name, text):
        (self.d/name).write_text(text)

    @staticmethod
    def peeq(inc, value):
        return f'S T E P 3\nINCREMENT {inc}\nequivalent plastic strain\n'+''.join(
            f'1 {gp} {value}\n' for gp in range(1, 28))

    @staticmethod
    def disp(inc, value):
        return f'    1PSTEP 1 {inc} 3\n -4 DISP 4 1\n'+''.join(
            f' -1{n:10d}{0.:12.5E}{value:12.5E}{0.:12.5E}\n' for n in range(1, 9))+' -3\n'

    def test_force_qualified_reversing_prefix_is_never_full_acceptance(self):
        report = audit(self.d, 1e-8)
        self.assertFalse(report['full_release_accepted'])
        self.assertEqual(report['accepted_Riks_states'], 2)
        self.assertEqual(report['peak'][1], 1)
        self.assertEqual(report['maximum_accepted_force_percent'], 2e-7)
        self.assertEqual(report['peeq_frames'][1]['points_increasing'], 27)
        self.assertEqual(report['displacement_frames'][1]['nodes'], 8)

    def test_decreasing_plastic_strain_rejected(self):
        self.write('job.dat', self.peeq(1, .002)+self.peeq(2, .001))
        with self.assertRaisesRegex(ValueError, 'PEEQ decreases'):
            audit(self.d)

    def test_duplicate_displacement_label_rejected(self):
        text = self.disp(1, .01).replace(' -3\n', self.disp(1, .01).splitlines(True)[2]+' -3\n')
        self.write('job.frd', text)
        with self.assertRaisesRegex(ValueError, 'duplicate displacement node'):
            audit(self.d)

    def test_force_bound_rejected(self):
        with self.assertRaisesRegex(ValueError, 'force ratio exceeds'):
            audit(self.d, 1e-10)

    def test_partial_last_frame_is_reported(self):
        with (self.d/'job.dat').open('a') as stream:
            stream.write('S T E P 3\nINCREMENT 3\nequivalent plastic strain\n1 1 .003\n')
        report = audit(self.d)
        self.assertEqual(report['truncated_final_frames'][0]['values'], 1)
        self.assertEqual(len(report['peeq_frames']), 2)
        self.assertFalse(report['full_release_accepted'])

    def test_incomplete_frame_is_not_accepted_on_native_failure(self):
        self.write('status.json', json.dumps(dict(exit=201, timeout=False, interrupted=False)))
        self.write('job.dat', self.peeq(1, .001)+'equivalent plastic strain\n1 1 .003\n')
        with self.assertRaisesRegex(ValueError, 'incomplete or nonfinite'):
            audit(self.d)

    def test_changed_input_rejected(self):
        with (self.d/'job.inp').open('a') as stream:
            stream.write('** edited after solve\n')
        with self.assertRaisesRegex(ValueError, 'input differs'):
            audit(self.d)

    def test_repeated_field_frame_rejected(self):
        self.write('job.dat', self.peeq(1, .001)*2)
        with self.assertRaisesRegex(ValueError, 'repeated PEEQ'):
            audit(self.d)

    def test_unknown_native_exit_requires_observed_interruption(self):
        self.write('status.json', json.dumps(dict(exit=None, timeout=False, interrupted=True,
                   native_exit_observed=False, supervisor_exit=143)))
        report = audit(self.d)
        self.assertIsNone(report['status']['exit'])
        self.assertFalse(report['full_release_accepted'])

    def test_missing_native_status_rejected(self):
        self.write('status.json', json.dumps(dict(timeout=False, interrupted=True)))
        with self.assertRaisesRegex(ValueError, 'explicit native status'):
            audit(self.d)


if __name__ == '__main__':
    unittest.main()
