"""A printed correction excess requires the exact dual-floor certificate."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hold_certificate', ROOT/'verify/issue021/check_elastic_hold.py')
hold = importlib.util.module_from_spec(spec); spec.loader.exec_module(hold)


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.history = {'accepted_states': [dict(step=2, increment=1, attempt=1,
                                                iteration=2, exceeds_printed_bound=True)]}
        eps = 64*float.fromhex('0x1p-52')
        self.parts = ['2', '1', '1', '2', '1e-19', '1e-21', repr(eps),
                      '1e-17', repr(1/12), repr(eps/12), '1']

    def event(self, parts=None):
        return ('actual-correction roundoff floor: step {} inc {} attempt {} it {} '
                'correction {} relative_limit {} displacement_limit {} force_residual {} '
                'instantaneous_force {} force_limit {} reference_length {}').format(*(parts or self.parts))

    def test_exact_accepted_key_and_both_machine_floors_are_required(self):
        self.assertEqual(len(hold.certify_events(self.event(), self.history, 1.)), 1)
        with self.assertRaises(ValueError): hold.certify_events('', self.history, 1.)
        with self.assertRaises(ValueError): hold.certify_events(self.event()*2, self.history, 1.)
        for index, value in ((0, '1'), (2, '2'), (3, '3'), (4, '1e-10'),
                             (6, '1e-8'), (7, '1e-8'), (8, '1e20'),
                             (9, '1e-8'), (10, '1e6'), (4, 'nan')):
            parts = self.parts.copy(); parts[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                hold.certify_events(self.event(parts), self.history, 1.)


if __name__ == '__main__': unittest.main()
