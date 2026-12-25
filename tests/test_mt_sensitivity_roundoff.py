"""Round-off sensitivity control must translate rigidly and parse .eig strictly."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'verify/issue029'))
spec = importlib.util.spec_from_file_location('mt_sens_roundoff', ROOT/'verify/issue029/check_sensitivity_roundoff.py')
control = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = control
spec.loader.exec_module(control)

DECK = '*NODE,NSET=Nall\n1, 0.25, 0.5, 7.0\n2, 1.0, 0.0, 0.0\n*ELEMENT, TYPE=C3D8\n1, 1, 2,'


class RoundoffControlTests(unittest.TestCase):
    def test_translation_is_rigid_and_leaves_other_cards(self):
        moved = control.translate(DECK, (0.1, 0., 0.7))
        rows = [l.split(',') for l in moved.split('\n')[1:3]]
        old = [l.split(',') for l in DECK.split('\n')[1:3]]
        for new, ref in zip(rows, old):
            self.assertEqual(new[0], ref[0])
            np.testing.assert_allclose([float(new[k])-float(ref[k]) for k in (1, 2, 3)],
                                       [0.1, 0., 0.7], rtol=0, atol=1e-15)
        self.assertEqual(moved.split('\n')[3:], DECK.split('\n')[3:])

    def test_malformed_node_record_is_rejected(self):
        with self.assertRaises(ValueError):
            control.translate(DECK.replace('1, 0.25, 0.5, 7.0', '1, 0.25, 0.5'), (0., 0., 0.))

    def make(self, d, values=(4., 9.), vectors=None, header=(0, 1, 0), logged=None,
             table=None, vold=0, sen=((1., 2.), (3., 4.)), quantity='SENSTRE', neq=3):
        d.mkdir(parents=True, exist_ok=True)
        vectors = np.arange(1., 1.+len(values)*neq).reshape(len(values), neq) if vectors is None else vectors
        logged = len(values) if logged is None else logged
        table = values if table is None else table
        (d/'out.log').write_text(f' number of equations\n {neq}\n'
                                 + ''.join(f'U^T*M*U=1.0 for eigenmode {i+1}\n' for i in range(logged)))
        (d/f'{control.DECK}.dat').write_text('     E I G E N V A L U E   O U T P U T\n\n MODE NO\n\n'
            + ''.join(f'      {i+1}   {v:.7E}   0.0   0.0   0.0\n' for i, v in enumerate(table)) + '\n')
        payload = np.asarray(header, '<i4').tobytes()+np.full(vold, 3.5, '<f8').tobytes()
        payload += np.asarray([len(values)], '<i4').tobytes()+np.asarray(values, '<f8').tobytes()
        payload += np.zeros(2*neq+4, '<f8').tobytes()+np.asarray(vectors, '<f8').tobytes()
        (d/f'{control.DECK}.eig').write_bytes(payload)
        text = ''
        for rows in sen:
            line = list(' '*75); line[:7] = '  100CL'; line[12:24] = f'{1.:12.5E}'
            line[24:36] = f'{1:12d}'; line[54:58] = '   3'; line[74] = '1'
            text += '    1PSTEP                         1           1           2\n'
            text += ''.join(line)+'\n'+f' -4  {quantity:<8}    2    1\n'
            text += ' -5  DFDN        1    1    0    0\n -5  DFDNFIL     1    1    0    0\n'
            text += ' -1         1'+''.join(f'{v:12.5E}' for v in rows)+'\n -3\n'
        (d/f'{control.DECK}.frd').write_text(text)
        return d

    def test_supported_layouts_are_read(self):
        with tempfile.TemporaryDirectory() as t:
            for header, vold in (((0, 1, 0), 0), ((0, 1, 1), 7)):
                with self.subTest(header=header):
                    d = self.make(Path(t)/str(vold), header=header, vold=vold)
                    values, vectors = control.eigenpairs(d)
                    np.testing.assert_array_equal(values, [4., 9.])
                    self.assertEqual(vectors.shape, (2, 3))

    def test_inconsistent_eig_files_are_rejected(self):
        bad = [dict(header=(1, 1, 0)), dict(header=(0, 0, 0)), dict(header=(0, 1, 2)),
               dict(logged=1), dict(table=(4., 9.1)), dict(values=(-4., 9.)),
               dict(values=(9., 4.)), dict(values=(4., float('nan'))),
               dict(vectors=np.zeros((2, 3))), dict(header=(0, 1, 0), vold=1),
               dict(header=(0, 1, 1), vold=0)]
        with tempfile.TemporaryDirectory() as t:
            for i, kwargs in enumerate(bad):
                with self.subTest(kwargs=kwargs):
                    d = self.make(Path(t)/str(i), **kwargs)
                    with self.assertRaises(ValueError):
                        control.eigenpairs(d)
            d = self.make(Path(t)/'trunc')
            raw = (d/f'{control.DECK}.eig').read_bytes()
            (d/f'{control.DECK}.eig').write_bytes(raw[:40])
            with self.assertRaises(ValueError):
                control.eigenpairs(d)

    def test_missing_or_different_fields_cannot_narrow_comparison(self):
        with tempfile.TemporaryDirectory() as t:
            base = self.make(Path(t)/'base')
            cases = dict(fewer=dict(sen=((1., 2.),)), other=dict(quantity='SENFREQ'),
                         modes=dict(values=(4., 9., 16.)))
            for name, kwargs in cases.items():
                with self.subTest(case=name), self.assertRaises(ValueError):
                    control.differences(self.make(Path(t)/name, **kwargs), base)
            with self.assertRaises(ValueError):
                control.differences(self.make(Path(t)/'none', quantity='SENFREQ'),
                                    self.make(Path(t)/'none_base', quantity='SENFREQ'))

    def test_equal_distance_to_baseline_is_not_repeat_identity(self):
        with tempfile.TemporaryDirectory() as t:
            base = self.make(Path(t)/'base')
            up = self.make(Path(t)/'up', values=(4.000001, 9.), sen=((1.01, 2.), (3., 4.04)))
            down = self.make(Path(t)/'down', values=(3.999999, 9.), sen=((0.99, 2.), (3., 3.96)))
            self.assertEqual(control.differences(up, base)['senstre'],
                             control.differences(down, base)['senstre'])
            self.assertFalse(control.identical(up, down))
            self.assertTrue(control.identical(up, self.make(Path(t)/'up2', values=(4.000001, 9.),
                                                            sen=((1.01, 2.), (3., 4.04)))))

    def test_assess_uses_direct_identity_and_records_failures(self):
        with tempfile.TemporaryDirectory() as t:
            work = Path(t)
            for label in ('serial', 'serial_repeat', 'mt1', 'serial_tx', 'serial_ty', 'serial_tz'):
                self.make(work/label)
            self.make(work/'mt4', values=(4.000001, 9.), sen=((1.01, 2.), (3., 4.04)))
            self.make(work/'mt4_repeat', values=(3.999999, 9.), sen=((0.99, 2.), (3., 3.96)))
            runs = {l: dict(exit=0, spooles_threads=[4 if l.startswith('mt4') else 1])
                    for l in ('serial', 'serial_repeat', 'serial_tx', 'serial_ty', 'serial_tz',
                              'mt1', 'mt4', 'mt4_repeat')}
            integrity, classification = control.assess(runs, work, control.DECK, 'SENSTRE')
            self.assertEqual(runs['mt4']['senstre'], runs['mt4_repeat']['senstre'])
            self.assertFalse(integrity['mt4_repeat_identical'])
            self.assertTrue(integrity['mt1_identical_to_serial'])
            self.assertTrue(integrity['serial_repeat_identical'])
            self.assertFalse(classification['serial_controls_show_comparable_spread'])
            runs['serial_ty']['exit'] = 'timeout'
            runs = {l: dict(exit=e['exit'], spooles_threads=e['spooles_threads']) for l, e in runs.items()}
            integrity, classification = control.assess(runs, work, control.DECK, 'SENSTRE')
            self.assertFalse(integrity['native_exits_zero'])
            self.assertIsNone(classification['envelope'])


if __name__ == '__main__':
    unittest.main()
