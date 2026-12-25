"""Generated reports must not disappear behind the same-stem input filter."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
from audit_generated import audit
from test_mt_binary_mesh import fixture


class GeneratedTests(unittest.TestCase):
    def check(self, actual, reference):
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary)/'a', Path(temporary)/'b'; a.mkdir(); b.mkdir()
            for p, files in ((a, actual), (b, reference)):
                for name, data in files.items():
                    (p/name).write_bytes(data)
            return audit(a, b)

    def test_generated_opaque_output_can_use_exact_certificate(self):
        r = self.check({'generated.frd': b'opaque'}, {'generated.frd': b'opaque'})
        self.assertTrue(r['passed']); self.assertEqual(len(r['files']), 1)

    def test_binary_refinement_uses_physical_coordinates(self):
        r = self.check({'x.rfn.frd': fixture(width=4)}, {'x.rfn.frd': fixture(width=8)})
        self.assertTrue(r['passed'])
        r = self.check({'x.rfn.frd': fixture(coordinate=2.)}, {'x.rfn.frd': fixture()})
        self.assertFalse(r['passed'])

    def test_missing_extra_changed_topology_and_unknown_differences_block(self):
        for a, b in (({}, {'x.frd': b'field'}), ({'x.frd': b'field'}, {}),
                     ({'x.frd': b'changed'}, {'x.frd': b'field'}),
                     ({'x.rfn.frd': fixture(connection=(1,3,2,4))}, {'x.rfn.frd': fixture()})):
            with self.subTest(a=a, b=b):
                self.assertFalse(self.check(a, b)['passed'])


if __name__ == '__main__':
    unittest.main()
