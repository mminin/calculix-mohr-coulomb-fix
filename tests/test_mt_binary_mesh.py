"""Binary refinement assessment must preserve topology and reject malformed data."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('binary_mesh',ROOT/'verify/issue029/compare_binary_mesh.py')
mesh=importlib.util.module_from_spec(spec);spec.loader.exec_module(mesh)


def fixture(coordinate=1.,connection=(1,2,3,4),ids=(1,2,3,4),endian='<',width=8):
    scalar='d' if width==8 else 'f';flag=3 if width==8 else 2
    result=b'    1C\n    2C 4 '+str(flag).encode()+b'\n'
    for node,xyz in zip(ids,[(0,0,0),(coordinate,0,0),(0,1,0),(0,0,1)]):
        result+=struct.pack(endian+'i3'+scalar,node,*xyz)
    return result+b'    3C 1 2\n'+struct.pack(endian+'4i',1,3,0,0)+struct.pack(endian+'4i',*connection)+b' 9999\n'


class BinaryMeshTests(unittest.TestCase):
    def compare(self,actual,reference):
        with tempfile.TemporaryDirectory() as temporary:
            a,b=Path(temporary)/'a.frd',Path(temporary)/'b.frd';a.write_bytes(actual);b.write_bytes(reference)
            return mesh.compare(a,b)

    def test_float32_and_float64_coordinates_are_physical_values(self):
        self.assertTrue(self.compare(fixture(width=4),fixture(width=8))['passed'])
        result=self.compare(fixture(coordinate=2.),fixture())
        self.assertFalse(result['passed'])
        self.assertEqual(result['reference_coordinate_scale'],1.)

    def test_connectivity_and_identity_changes_cannot_be_numeric_roundoff(self):
        for data in (fixture(connection=(1,3,2,4)),fixture(connection=(1,2,3,5)),fixture(ids=(1,2,2,4))):
            with self.subTest(data=data),self.assertRaises(ValueError):self.compare(data,fixture())

    def test_large_x_cannot_hide_changed_y(self):
        reference=fixture(coordinate=1.e9)
        actual=reference.replace(struct.pack('<i3d',3,0.,1.,0.),struct.pack('<i3d',3,0.,1.01,0.))
        result=self.compare(actual,reference)
        self.assertFalse(result['passed'])
        self.assertEqual([r['component'] for r in result['coordinate_checks'] if not r['passed']],['Y'])

    def test_nonfinite_wrong_endian_truncated_and_extra_results_fail(self):
        for data in (fixture(float('nan')),fixture(endian='>'),fixture()[:-12],fixture()+b' 100CL extra field\n'):
            with self.subTest(data=data),self.assertRaises(ValueError):self.compare(data,fixture())


if __name__=='__main__':unittest.main()
