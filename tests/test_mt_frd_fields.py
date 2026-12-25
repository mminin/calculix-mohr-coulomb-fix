"""FRD assessment must not hide errors behind IDs, units or modal conventions."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mt_frd_fields', ROOT/'verify/issue029/compare_frd.py')
frd = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = frd
spec.loader.exec_module(frd)


def frame(values=(1.,), ids=(999999999,), modal=False, time=1., components=None, kinds=None):
    components = components or [f'C{i}' for i in range(len(values))]
    line = list(' '*75)
    line[:7] = '  100CL'
    line[12:24] = f'{time:12.5E}'
    line[24:36] = f'{len(ids):12d}'
    line[54:58] = f'{2 if modal else 0:4d}'
    line[74] = '1'
    text = '    1PSTEP                         1           1           1\n'
    if modal:
        text += '    1PMODE                         1\n'
    text += ''.join(line)+'\n'+f' -4  CONTACT {len(components):5d}    1\n'
    for component, kind in zip(components, kinds or ['1']*len(components)):
        text += f' -5  {component:<8}    1{kind:>5}    0    0\n'
    for node in ids:
        for offset in range(0, len(values), 6):
            text += (f' -1{node:10d}' if offset == 0 else ' -2          ')
            text += ''.join(f'{v:12.5E}' for v in values[offset:offset+6])+'\n'
    return text+' -3\n'


class FRDFieldTests(unittest.TestCase):
    def compare(self, actual, reference):
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary)/'a.frd', Path(temporary)/'b.frd'
            a.write_text(actual); b.write_text(reference)
            return frd.compare(a, b)

    def test_node_ids_and_unrelated_units_cannot_hide_errors(self):
        results, _ = self.compare(frame((1e20, 2.)), frame((1e20, 1.)))
        self.assertEqual([r['passed'] for r in results], [True, False])

    def test_tensor_components_share_one_scale(self):
        # SYZ of a plane model is roundoff; judge it against the stress, not itself.
        names, kinds = ['SXX', 'SYY', 'SYZ'], ['4', '4', '4']
        results, _ = self.compare(frame((1810., 5., 7.57e-11), components=names, kinds=kinds),
                                  frame((1810., 5., 2.06e-11), components=names, kinds=kinds))
        self.assertEqual([r['reference_scale'] for r in results], [1810.]*3)
        self.assertTrue(all(r['passed'] for r in results))
        # A real error in a small component still fails against the tensor scale.
        results, _ = self.compare(frame((1810., 5., 1.), components=names, kinds=kinds),
                                  frame((1810., 5., 0.), components=names, kinds=kinds))
        self.assertEqual([r['passed'] for r in results], [True, True, False])

    def test_vector_and_tensor_groups_do_not_mix(self):
        names, kinds = ['U1', 'U2', 'S1', 'S2'], ['2', '2', '4', '4']
        results, _ = self.compare(frame((1e20, 1., 2e-11, 1e-11), components=names, kinds=kinds),
                                  frame((1e20, 1., 2e-11, 1e-11), components=names, kinds=kinds))
        self.assertEqual([r['reference_scale'] for r in results], [1e20, 1e20, 2e-11, 2e-11])
        results, _ = self.compare(frame((1e20, 1., 1., 0.), components=names, kinds=kinds),
                                  frame((1e20, 1., 0., 0.), components=names, kinds=kinds))
        self.assertEqual([r['passed'] for r in results], [True, True, False, True])

    def test_times_ids_descriptors_and_nonfinite_values_are_rejected(self):
        ref = frame()
        for actual in (frame(ids=(1,)), frame(time=2.), frame((float('nan'),)),
                       frame(components=['OTHER']), frame(ids=(1, 1))):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                self.compare(actual, ref)

    def test_continuations_and_negative_adjacent_numbers(self):
        data = frame(tuple((-1.)**i*i for i in range(15)))
        results, _ = self.compare(data, data)
        self.assertEqual(len(results), 15)
        self.assertTrue(all(r['passed'] for r in results))
        with self.assertRaises(ValueError):
            self.compare(data.replace(' -2', ' -1', 1), data)

    def test_derived_all_descriptor_is_not_a_stored_component(self):
        data = frame()
        data = data.replace('CONTACT     1', 'CONTACT     2').replace(
            ' -1', ' -5  ALL         1    2    0    0    1ALL\n -1')
        results, _ = self.compare(data, data)
        self.assertEqual(len(results), 1)

    def test_modal_vectors_are_explicitly_unassessed(self):
        results, unassessed = self.compare(frame((-1.,), modal=True), frame(modal=True))
        self.assertFalse(results)
        self.assertIn('modal', unassessed[0]['reason'])
        with self.assertRaises(ValueError):
            self.compare(frame(modal=True), frame(modal=False))

    def test_truncation_counts_mesh_and_binary_are_not_matches(self):
        ref = frame()
        mesh = '    2C          1          1\n -1         1 0.00000E+00\n -3\n'
        for actual in (ref.removesuffix(' -3\n'), ref+ref, mesh+ref, ref+'corrupt \u00e9\n',
                       ref.replace('  100CL', '  100CL', 1).replace(' -1', ' -2', 1)):
            with self.subTest(actual=actual), self.assertRaises(ValueError):
                self.compare(actual, ref)
        with self.assertRaises(frd.BinaryFRD):
            self.compare('    2C          1          2\n', ref)
        with self.assertRaisesRegex(frd.UnsupportedFRD,'legacy short-ID ASCII'):
            self.compare('    2C          1          0\n',ref)


if __name__ == '__main__':
    unittest.main()
