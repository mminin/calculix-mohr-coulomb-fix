"""MT assessment must preserve field identity and avoid unrelated numeric scales."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mt_physical_fields',ROOT/'verify/issue029/compare_fields.py')
fields=importlib.util.module_from_spec(spec);spec.loader.exec_module(fields)


class PhysicalFieldTests(unittest.TestCase):
    def test_native_peeq_header_without_space_is_assessed(self):
        header=' equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time 1\n\n'
        result,unassessed=self.compare(header+' 1 1 .02\n\n',header+' 1 1 .01\n\n')
        self.assertEqual(len(result),1)
        self.assertFalse(result[0]['passed'])
        self.assertFalse(unassessed)

    def compare(self, actual, expected):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);a=directory/'actual.dat';b=directory/'reference.dat'
            a.write_text(actual);b.write_text(expected)
            return fields.compare(a,b)

    def frame(self, node, value, time=1):
        return f' temperatures for set MID and time {time}\n\n {node} {value}\n\n'

    def test_large_identifiers_cannot_hide_a_physical_error(self):
        result,_=self.compare(self.frame(999999999,2.),self.frame(999999999,1.))
        self.assertFalse(result[0]['passed'])

    def test_times_ids_and_nonfinite_fields_are_rejected(self):
        reference=self.frame(4,1.)
        for actual in (self.frame(5,1.),self.frame(4,1.,2),self.frame(4,'NaN')):
            with self.subTest(actual=actual),self.assertRaises(ValueError):
                self.compare(actual,reference)

    def test_frames_and_quantities_keep_separate_scales(self):
        big=' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set E and time 1\n\n 1 1 1e20 0 0 0 0 0\n\n'
        result,_=self.compare(big+self.frame(4,2.),big+self.frame(4,1.))
        self.assertEqual([r['passed'] for r in result],[True,False])
        result,_=self.compare(self.frame(4,1.,1)+self.frame(4,2.,2),self.frame(4,1.,1)+self.frame(4,2.,2))
        self.assertEqual(len(result),2)

    def test_coordinate_system_labels_and_empty_sets_are_explicit(self):
        prefix=' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set E and time 1\n\n'
        result,_=self.compare(prefix+' 1 1 1 2 3 4 5 6 OR1_shell_9999\n',
                              prefix+' 1 1 1 2 3 4 5 6 OR1_shell_9999\n')
        self.assertTrue(result[0]['passed'])
        node=' displacements (vx,vy,vz) for set N and time 1\n\n 1 1 2 3 L\n'
        result,_=self.compare(node,node)
        self.assertTrue(result[0]['passed'])
        with self.assertRaises(ValueError):
            self.compare(prefix+' 1 1 1 2 3 4 5 6 OR2_shell_9999\n',
                         prefix+' 1 1 1 2 3 4 5 6 OR1_shell_9999\n')
        result,unassessed=self.compare(prefix,prefix)
        self.assertFalse(result)
        self.assertIn('empty',unassessed[0]['reason'])

    def test_modal_and_unsupported_quantities_remain_unassessed(self):
        text=(' S T E P 1\n E I G E N V A L U E O U T P U T\n'+self.frame(4,2.)+
              ' S T E P 2\n'+self.frame(4,1.)+
              ' total volume for set E and time 2\n 1.0\n')
        result,unassessed=self.compare(text,text)
        self.assertEqual(len(result),1)
        self.assertEqual(len(unassessed),2)
        self.assertIn('modal',unassessed[0]['reason'])
        self.assertIn('unsupported',unassessed[1]['reason'])


if __name__=='__main__':unittest.main()
