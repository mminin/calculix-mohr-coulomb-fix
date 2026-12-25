"""A multi-increment mass regression must retain every printed output frame."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mass_control', ROOT/'verify/issue027/check_mass_bound.py')
mass_control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mass_control)


class PrintedMassControlTests(unittest.TestCase):
    def test_blank_lines_before_later_frames_do_not_discard_them(self):
        text = ''
        for time, displacement in ((.5, -.00175), (1., -.0000175)):
            text += (f' displacements (vx,vy,vz) for set TOP and time {time}\n\n'
                     f' 5 {displacement} 0. 0.\n\n'
                     f' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) time {time}\n\n'
                     ' 1 1 0. 0. 0. 0. .5 0.\n\n'
                     f' equivalent plastic strain (elem, integ.pnt.,pe) time {time}\n\n'
                     ' 1 1 0.\n\n')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'job.dat'
            path.write_text(text)
            fields = mass_control.printed(path)
        self.assertEqual(fields['u'].shape, (2, 3))
        self.assertEqual(fields['u'][:, 0].tolist(), [-.00175, -.0000175])
        self.assertEqual(fields['stress'].shape, (2, 6))
        self.assertEqual(fields['stress'][:, 4].tolist(), [.5, .5])
        self.assertEqual(fields['peeq'].shape, (2, 1))


if __name__ == '__main__':
    unittest.main()
