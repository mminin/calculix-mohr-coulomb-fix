"""Different refinement coordinates require joint coordinate/field evidence."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
import assess_refinement as refinement


def model(x=1., value=1., node=2, connection=2, time=1.):
    text = '    2C 4 1\n'
    for identity, xyz in ((1, (0., 0., 0.)), (node, (x, 0., 0.)), (3, (0., 1., 0.)), (4, (0., 0., 1.))):
        text += f' -1{identity:10d}'+''.join(f'{v:12.5E}' for v in xyz)+'\n'
    text += f' -3\n    3C 1 1\n -1         1    3    0    0\n -2         1{connection:10d}         3         4\n -3\n'
    line = list(' '*75); line[:7] = '  100CL'; line[12:24] = f'{time:12.5E}'
    line[24:36] = f'{1:12d}'; line[54:58] = '   0'; line[74] = '1'
    text += '    1PSTEP                         1           1           1\n'+''.join(line)+'\n'
    text += ' -4  TEMP            1    1\n -5  T1           1    1    0    0\n'
    return text+f' -1{1:10d}{value:12.5E}\n -3\n'


class RefinementTests(unittest.TestCase):
    def compare(self, actual, reference, controls=()):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, text in enumerate((actual, reference, *controls)):
                p = Path(folder)/f'{i}.frd'; p.write_text(text); paths.append(p)
            return refinement.compare(paths[0], paths[1], paths[2:])

    def test_identical_joint_output_is_strict(self):
        rows = self.compare(model(), model())
        self.assertEqual(len(rows), 4)
        self.assertEqual({r['verdict'] for r in rows}, {'strict'})

    def test_moved_coordinate_and_changed_field_both_need_evidence(self):
        changed = model(x=1.01, value=1.01)
        rows = self.compare(changed, model(), [model(x=1.005)])
        self.assertEqual([r['component'] for r in rows if r['verdict'] == 'BLOCKS'], ['frame 1 TEMP T1'])
        rows = self.compare(changed, model(), [model(x=1.005, value=1.005)])
        self.assertFalse(any(r['verdict'] == 'BLOCKS' for r in rows))

    def test_connectivity_ids_and_times_are_never_waived(self):
        for text in (model(node=5), model(connection=3), model(time=2.)):
            with self.assertRaises(ValueError):
                self.compare(text, model(), [text])

    def test_malformed_control_cannot_supply_partial_coordinate_scatter(self):
        for text in (model(x=float('nan')), model()[:-6], model().replace('2C 4', '2C 5')):
            with self.assertRaises(ValueError):
                self.compare(model(x=1.01), model(), [text])


if __name__ == '__main__':
    unittest.main()
