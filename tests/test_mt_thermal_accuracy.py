"""Physical thermal scales must not hide wrong temperatures, states or identities."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'verify/issue029'))
from check_thermal_accuracy import assess


class ThermalAccuracyTests(unittest.TestCase):
    def fields(self):
        # Two independent affine positions, with a single synthetic stress row.
        coords={1:np.array([0.,0.,0.]),2:np.array([1.,1.,0.])}
        blocks=[]
        for time,temperature,displacement in [(1.,0.,[[.012,0,0],[0,-.012,0]]),
                                               (1.5,500.,[[.006,0,0],[0,-.006,0]]),
                                               (2.,1000.,[[0,0,0],[0,0,0]])]:
            blocks.extend([(f'displacements (vx,vy,vz) for set nall and time {time}',[(1,),(2,)],np.array(displacement)),
                           (f'temperatures for set nall and time {time}',[(1,),(2,)],np.full((2,1),temperature)),
                           (f'stresses (sxx) for set eall and time {time}',[(1,1)],np.zeros((1,6)))])
        return coords,blocks

    def test_known_affine_motion_and_small_zero_stress_roundoff(self):
        coords,blocks=self.fields();blocks[2][2][0,0]=1e-7
        self.assertTrue(all(x['passed'] for x in assess(blocks,coords,[(1,1)])))

    def test_wrong_field_cannot_hide_behind_other_units(self):
        for index,error in [(0,1e-7),(1,1e-3),(2,1e-3)]:
            coords,blocks=self.fields();blocks[index][2][0,0]+=error
            with self.subTest(index=index):
                self.assertFalse(all(x['passed'] for x in assess(blocks,coords,[(1,1)])))

    def test_missing_frames_wrong_ids_and_nonfinite_values_fail(self):
        coords,original=self.fields()
        for change in ('missing','duplicate','ids','nan'):
            blocks=copy.deepcopy(original)
            if change=='missing':blocks.pop()
            elif change=='duplicate':blocks.append(blocks[0])
            elif change=='ids':blocks[0][1][0]=(999999999,)
            else:blocks[0][2][0,0]=float('nan')
            with self.subTest(change=change),self.assertRaises(ValueError):assess(blocks,coords,[(1,1)])


if __name__=='__main__':unittest.main()
