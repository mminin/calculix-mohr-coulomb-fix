"""Thread precision checks must preserve identities and measure unrounded stress."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks'))
import frd_binary


def fixture(stress=1., *, time=.02, ids=(1, 2), names=('DISP', 'STRESS', 'PE', 'ERROR'),
            component='SXX', displacement=1., estimate=0., coordinate=0.):
    out = b'    1C\n    2C                             2                                     3\n'
    out += struct.pack('<i3di3d', 1, coordinate, 0., 0., 2, 1., 0., 0.)
    out += b'    3C                             1                                     2\n'
    out += struct.pack('<6i', 1, 11, 0, 1, 1, 2)
    for name in names:
        out += b'    1PSTEP                         1           1           1\n'
        header = bytearray(b' '*75)
        header[:7] = b'  100CL'; header[7:12] = b'  101'
        header[12:24] = f'{time:12.5E}'.encode(); header[24:36] = f'{len(ids):12d}'.encode()
        header[54:58] = b'   0'; header[74:75] = b'3'
        components = {'DISP': ('D1', 'D2', 'D3'), 'STRESS': (component,), 'PE': ('PE',), 'ERROR': ('ERROR',)}[name]
        all_component = name == 'DISP'
        out += header+b'\n'+f' -4  {name:<8}{len(components)+all_component:5d}{1:5d}\n'.encode()
        out += b''.join(f' -5  {c:<8}    1    2    1    0\n'.encode() for c in components)
        if all_component:
            out += b' -5  ALL         1    2    0    0    1ALL\n'
        value = {'STRESS': stress, 'DISP': displacement, 'PE': .001, 'ERROR': estimate}[name]
        for identity in ids:
            out += struct.pack('<i'+len(components)*'d', identity, *([value]*len(components)))
    return out+b' 9999\n'


class BinaryFRDTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root/'reference.frd'; self.actual = self.root/'actual.frd'
        self.reference.write_bytes(fixture())

    def compare(self, **changes):
        self.actual.write_bytes(fixture(**changes))
        return frd_binary.compare(self.actual, self.reference)

    def test_double_stress_resolves_difference_hidden_in_ascii(self):
        result = self.compare(stress=1.+1e-8)
        self.assertFalse(result['passed'])
        self.assertTrue(result['ascii_precision_equal']['STRESS'])
        self.assertAlmostEqual(result['double_relative_errors']['STRESS'], 1e-8)

    def test_ascii_rounding_boundary_cannot_amplify_double_stress_error(self):
        high = np.float32(1.000005)
        middle = (float(high)+float(np.nextafter(high, np.float32(-np.inf))))/2
        self.reference.write_bytes(fixture(stress=middle-1e-12))
        result = self.compare(stress=middle+1e-12)
        self.assertTrue(result['passed'])
        self.assertFalse(result['ascii_precision_equal']['STRESS'])
        self.assertLess(result['double_relative_errors']['STRESS'], 1e-10)

    def test_displacement_keeps_existing_ascii_precision_requirement(self):
        self.assertTrue(self.compare(displacement=1.+1e-8)['passed'])
        self.assertFalse(self.compare(displacement=1.+1e-4)['passed'])

    def test_every_identity_and_metadata_must_match(self):
        for changes in (dict(time=.03), dict(ids=(2, 1)), dict(component='SYY'), dict(coordinate=1e-9),
                        dict(names=('DISP', 'STRESS', 'PE'))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.compare(**changes)

    def test_missing_required_physical_quantity_is_not_a_pass(self):
        self.reference.write_bytes(fixture(names=('DISP', 'STRESS')))
        self.assertFalse(self.compare(names=('DISP', 'STRESS'))['passed'])

    def test_invalid_payloads_and_encodings_fail_closed(self):
        source = fixture()
        for data in (source[:-10], source+b'extra', source.replace(b'  100CL', b'  100CX', 1).replace(b'3\n -4', b'1\n -4', 1),
                     fixture(ids=(1, 1)), fixture(ids=(1, 3)), fixture(stress=float('nan')),
                     fixture(stress=float('inf')), fixture(time=float('nan')), source.replace(b' -5', b' -6', 1)):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                self.actual.write_bytes(data); frd_binary.read(self.actual)

    def test_mesh_estimator_exclusion_keeps_metadata_checks(self):
        self.assertTrue(self.compare(estimate=100.)['passed'])
        self.assertEqual(set(self.compare()['double_relative_errors']), {'DISP', 'STRESS', 'PE'})


if __name__ == '__main__':
    unittest.main()
