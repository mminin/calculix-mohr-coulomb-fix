"""Retained frames never conceal missing accepted increments."""
import importlib.util
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prefix_inventory', ROOT/'verify/issue027/prefix_inventory.py')
inventory = importlib.util.module_from_spec(spec); spec.loader.exec_module(inventory)


def frame(kind, time, rows):
    headers = {'P': 'equivalent plastic strain (elem, integ.pnt.,pe)for set EALL',
               'S': 'stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL',
               'U': 'displacements (vx,vy,vz) for set NALL'}
    return headers[kind]+' and time '+time+'\n'+'\n'.join(rows)+'\n'


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.accepted = [['1','1','1','2','1.0','1','1'],
                         ['2','1','1','2','1.05','.05','.05'],
                         ['2','2','1','2','1.10','.10','.05']]
        self.text = (frame('P','1.0',['7 1 0'])+frame('P','1.05',['7 1 .1'])
                     +frame('P','1.10',['7 1 .2'])
                     +frame('S','1.05',['7 1 1 2 3 4 5 6'])
                     +frame('S','1.10',['7 1 1 2 3 4 5 6'])
                     +frame('U','1.05',['8 1 2 3'])+frame('U','1.10',['8 1 2 3']))

    def assess(self, text):
        return inventory.field_inventory(text.splitlines(), self.accepted, [8], [7], nip=1)

    def test_complete_retained_fields_and_explicit_intermediate_gap(self):
        self.assertTrue(self.assess(self.text)['complete_required_prefix_fields'])
        text = self.text.replace(frame('P','1.05',['7 1 .1']), '')
        result = self.assess(text)
        self.assertFalse(result['complete_required_prefix_fields'])
        self.assertEqual(result['missing_accepted_keys']['PEEQ'], [(2, 1, 1)])

    def test_missing_entire_quantity_is_not_a_pass(self):
        result = self.assess(frame('P','1.0',['7 1 0']))
        self.assertFalse(result['complete_required_prefix_fields'])
        self.assertEqual(len(result['missing_accepted_keys']['U']), 2)

    def test_bad_field_or_time_cannot_disappear(self):
        for text in (self.text+'\n'+frame('P','1.10',['7 1 .2']),
                     self.text.replace('7 1 .2','7 1 nan'),
                     self.text.replace('7 1 .2','7 1 -.1'),
                     self.text.replace('7 1 .2','7 1 .01'),
                     self.text.replace('7 1 .2','7 1 .2\n7 1 .2'),
                     self.text.replace('7 1 .2','9 1 .2'),
                     self.text.replace('7 1 .2','7 2 .2'),
                     self.text.replace('time 1.10','time 1.11'),
                     self.text.replace('7 1 .2','')):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                self.assess(text)

    def frd(self, time='1.05', ids=(8,), values=None):
        return SimpleNamespace(modal=False, quantity='DISP', ids=ids,
            values=np.zeros((1, 3)) if values is None else values,
            header=('  100CL  102'+time.rjust(12),))

    def test_frd_displacements_fill_only_their_own_accepted_states(self):
        result = inventory.frd_frames_inventory([self.frd()], self.accepted, [8])
        self.assertEqual(result['missing_accepted_release_keys']['DISP'], [(2, 2, 1)])
        self.assertFalse(result['complete_prefix_qualification'])
        self.assertEqual(len(result['missing_accepted_release_keys']['PE']), 2)

    def test_bad_frd_frame_cannot_disappear(self):
        for frames in ([self.frd(), self.frd()], [self.frd(time='1.11')],
                       [self.frd(ids=(9,))], [self.frd(values=np.full((1, 3), np.nan))],
                       [self.frd(time='1.10'), self.frd()]):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                inventory.frd_frames_inventory(frames, self.accepted, [8])


if __name__ == '__main__': unittest.main()
