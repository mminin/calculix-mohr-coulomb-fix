"""Controls for plot provenance: exact iteration keys and complete matched-load fields."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'/'issue049'))
from plot_full_vs_crop import read_displacements, read_gp, read_history


class PlotDataTests(unittest.TestCase):
    def test_native_history_excludes_initial_step_and_cross_checks_cvg(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p/'job.sta').write_text('2 1 1 1 1.02 .02 .02\n')
            (p/'job.cvg').write_text('1 1 1 1 0 1 1\n2 1 1 1 0 1 1\n')
            log = p/'native.log'
            log.write_text(' increment 1 attempt 1\n actual total time=1.0\n iteration 1\n'
                           ' largest residual force= 50.0 in node 99 and dof 1\n'
                           ' increment 1 attempt 1\n actual total time=1.02\n iteration 1\n'
                           ' time avg. forc=1000\n largest residual force= 10.0 in node 7 and dof 2\n')
            sta, rows = read_history(p, log)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['node'], 7)
            self.assertEqual(rows[0]['force_N'], 10.)
            self.assertEqual(sta[0]['release'], .02)
            (p/'job.cvg').write_text('2 1 1 2 0 1 1\n')
            with self.assertRaisesRegex(ValueError, 'keys differ'):
                read_history(p, log)

    def test_displacements_keep_signed_fixed_width_values_and_reject_missing_data(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'job.frd'
            text = '  100CL 102 1.415\n -4  DISP 4 1\n'
            for node, x, y in [(7, -.02, .03), (29, .04, -.05)]:
                text += ' -1'+f'{node:10d}{x:12.5E}{y:12.5E}'+ '\n'
            p.write_text(text+' -3\n')
            u = read_displacements(p, 1.415, {7,29})
            np.testing.assert_allclose(u[7], [-.02,.03])
            np.testing.assert_allclose(u[29], [.04,-.05])
            for time, ids in [(1.416, {7}), (1.415, {7,30})]:
                with self.assertRaises(ValueError): read_displacements(p, time, ids)

    def test_gauss_fields_require_all_points_at_the_same_load(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'job.dat'
            stress = 'stresses for time 1.415\n'+''.join(f'42 {gp} 1 2 3 4 5 6\n' for gp in range(1,28))
            peeq = 'equivalent plastic strain for time 1.415\n'+''.join(f'42 {gp} .001\n' for gp in range(1,28))
            p.write_text(stress+peeq)
            fields = read_gp(p, 1.415, {42})
            np.testing.assert_allclose(fields['S'][0,:,1], 2.)
            np.testing.assert_allclose(fields['PEEQ'], .001)
            p.write_text(stress+peeq.rsplit('\n',2)[0]+'\n')
            with self.assertRaisesRegex(ValueError, 'incomplete'): read_gp(p, 1.415, {42})


if __name__ == '__main__':
    unittest.main()
