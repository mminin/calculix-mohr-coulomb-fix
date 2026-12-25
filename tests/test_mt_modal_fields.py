"""Modal subset assessment must align one sign per mode and refuse the rest."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'verify/issue029'))
spec = importlib.util.spec_from_file_location('mt_modal_fields', ROOT/'verify/issue029/compare_modal.py')
modal = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = modal
spec.loader.exec_module(modal)

IDS = (1, 2, 3)
DISP = [[1., 0.5, -0.2], [0.3, -1., 0.4], [-0.6, 0.2, 0.9]]
STRESS = [[10., -2., 3., 0.5, 0.1, -0.4], [-4., 6., 1., 0.2, -0.3, 0.6], [2., 1., -7., 0.4, 0.2, 0.1]]
ERROR = [[1.5], [2.5], [0.5]]


def frame(mode, gk, quantity, components, rows, hid=-1, gm=1., freq=None):
    freq = (gk**0.5)/6.283185307 if freq is None else freq
    line = list(' '*75)
    line[:7] = '  100CL'
    line[12:24] = f'{freq:12.5E}'
    line[24:36] = f'{len(IDS):12d}'
    line[54:58] = '   2'
    line[74] = '1'
    text = ('    1PSTEP                         1           1           1\n'
            f'    1PGM                {gm:12.6E}\n'
            f'    1PGK                {gk:12.6E}\n'
            f'    1PHID                       {hid:3d}\n'
            '    1PSUBC                         0\n'
            f'    1PMODE                       {mode:3d}\n')
    text += ''.join(line)+'\n'+f' -4  {quantity:<8}{len(components):5d}    1\n'
    for component in components:
        text += f' -5  {component:<8}    1    2    1    0\n'
    for node, values in zip(IDS, rows):
        for offset in range(0, len(values), 6):
            text += (f' -1{node:10d}' if offset == 0 else ' -2          ')
            text += ''.join(f'{v:12.5E}' for v in values[offset:offset+6])+'\n'
    return text+' -3\n'


def scaled(rows, factor):
    return [[factor*v for v in row] for row in rows]


def model(eigen=(100., 400., 900.), middle=None, hid=-1, quantity='DISP', gm=1., freq=None):
    """Three modes; only the middle one has both computed neighbours."""
    middle = middle or {}
    text = ''
    for mode, gk in enumerate(eigen, 1):
        fields = middle if mode == 2 else {}
        text += frame(mode, gk, quantity, ['D1', 'D2', 'D3'],
                      fields.get('DISP', DISP), hid=hid, gm=gm if mode == 2 else 1., freq=freq if mode == 2 else None)
        if quantity == 'DISP':
            text += frame(mode, gk, 'STRESS', ['SXX', 'SYY', 'SZZ', 'SXY', 'SYZ', 'SZX'],
                          fields.get('STRESS', STRESS), hid=hid, gm=gm if mode == 2 else 1., freq=freq if mode == 2 else None)
            text += frame(mode, gk, 'ERROR', ['STR(%)'], fields.get('ERROR', ERROR),
                          hid=hid, gm=gm if mode == 2 else 1., freq=freq if mode == 2 else None)
    return text


class ModalSubsetTests(unittest.TestCase):
    def compare(self, actual, reference):
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary)/'a.frd', Path(temporary)/'b.frd'
            a.write_text(actual); b.write_text(reference)
            return modal.compare(a, b)

    def fields(self, results, mode=2):
        return [r for r in results if r['kind'] == 'field' and
                (mode is None or r['mode'] == mode)]

    def test_identical_endpoint_fields_can_be_certified_without_a_gap(self):
        results, unassessed = self.compare(model(), model())
        fields = self.fields(results, mode=None)
        self.assertEqual({(r['mode'], r['quantity']) for r in fields},
                         {(m, q) for m in (1, 2, 3) for q in ('DISP', 'STRESS', 'ERROR')})
        self.assertTrue(all(r['passed'] for r in results))
        self.assertEqual(unassessed, [])
        self.assertEqual(sum(r['kind'] == 'eigenvalue' for r in results), 9)

    def test_coupled_sign_flip_passes_with_one_sign(self):
        flipped = model(middle=dict(DISP=scaled(DISP, -1), STRESS=scaled(STRESS, -1)))
        results, _ = self.compare(flipped, model())
        fields = self.fields(results)
        self.assertTrue(all(r['passed'] for r in fields))
        self.assertEqual({r['sign'] for r in fields if r['quantity'] != 'ERROR'}, {-1.})
        self.assertEqual({r['sign'] for r in fields if r['quantity'] == 'ERROR'}, {1.})

    def test_inconsistent_sign_between_coupled_fields_fails(self):
        results, _ = self.compare(model(middle=dict(STRESS=scaled(STRESS, -1))), model())
        self.assertFalse(any(r['passed'] for r in self.fields(results)
                             if r['quantity'] in ('DISP', 'STRESS')))

    def test_one_component_sign_change_fails(self):
        disp = [[row[0], row[1], -row[2]] for row in DISP]
        results, _ = self.compare(model(middle=dict(DISP=disp)), model())
        failed = {r['component'] for r in self.fields(results) if not r['passed']}
        self.assertIn('D3', failed)

    def test_error_estimate_is_not_negated(self):
        flipped = model(middle=dict(DISP=scaled(DISP, -1), STRESS=scaled(STRESS, -1),
                                    ERROR=scaled(ERROR, -1)))
        results, _ = self.compare(flipped, model())
        self.assertFalse(any(r['passed'] for r in self.fields(results) if r['quantity'] == 'ERROR'))

    def test_small_field_difference_fails(self):
        disp = [row[:] for row in DISP]
        disp[1][1] *= 1.0001
        results, _ = self.compare(model(middle=dict(DISP=disp)), model())
        self.assertEqual([r['component'] for r in self.fields(results) if not r['passed']], ['D2'])

    def test_roundoff_components_cannot_outvote_the_mode_shape(self):
        # Out-of-plane mode: D1/D2 are round-off whose sign differs between runs.
        ref = [[1e-19, -2e-19, 1.], [3e-19, 1e-19, 0.5], [-1e-19, 2e-19, -0.7]]
        act = [[1e-19, -2e-19, -1.], [3e-19, 1e-19, -0.5], [-1e-19, 2e-19, 0.7]]
        results, _ = self.compare(model(quantity='DISP', middle=dict(DISP=act, STRESS=scaled(STRESS, -1))),
                                  model(quantity='DISP', middle=dict(DISP=ref)))
        fields = self.fields(results)
        self.assertTrue(all(r['passed'] for r in fields), [r for r in fields if not r['passed']])
        self.assertEqual({r['sign'] for r in fields if r['quantity'] == 'DISP'}, {-1.})

    def test_directly_matching_near_repeated_fields_need_no_basis_assumption(self):
        eigen = (100., 400., 400.01, 900.)
        results, unassessed = self.compare(model(eigen), model(eigen))
        self.assertTrue(self.fields(results))
        self.assertTrue(all(r['passed'] for r in results))
        self.assertEqual(unassessed, [])
        self.assertEqual(sum(r['kind'] == 'eigenvalue' for r in results), 12)

    def test_changed_repeated_basis_is_not_certified_by_direct_equality(self):
        eigen = (100., 400., 400.01, 900.)
        results, unassessed = self.compare(model(eigen, middle={'DISP': scaled(DISP, 1.01)}),
                                           model(eigen))
        self.assertEqual(self.fields(results), [])
        self.assertTrue(any(u['mode'] == 2 and 'repeated' in u['reason'] for u in unassessed))

    def test_zero_frequency_response_is_compared_directly(self):
        text = frame(1, 0., 'DISP', ['D1', 'D2', 'D3'], DISP)
        results, unassessed = self.compare(text, text)
        self.assertTrue(self.fields(results, mode=1))
        self.assertTrue(all(r['passed'] for r in results))
        self.assertEqual(unassessed, [])

    def test_paired_complex_fields_are_directly_assessed_without_phase_fitting(self):
        text = frame(0, 100., 'EMFE', ['E1', 'E2', 'E3'], DISP)
        imaginary = frame(0, 100., 'EMFEI', ['E1', 'E2', 'E3'], scaled(DISP, .3))
        results, unassessed = self.compare(text+imaginary, text+imaginary)
        self.assertTrue(self.fields(results, mode=0))
        self.assertEqual(unassessed, [])
        wrong = frame(0, 100., 'EMFEI', ['E1', 'E2', 'E3'], scaled(DISP, -.3))
        results, unassessed = self.compare(text+wrong, text+imaginary)
        self.assertEqual(self.fields(results, mode=0), [])
        self.assertTrue(unassessed)

    def test_eigenvalue_and_normalization_changes_fail(self):
        for actual in (model((100., 400.004, 900.)), model(gm=1.00001)):
            with self.subTest():
                results, _ = self.compare(actual, model())
                self.assertFalse(all(r['passed'] for r in results if r['kind'] == 'eigenvalue'))

    def test_cyclic_and_unsigned_quantities_are_unassessed(self):
        for kwargs, phrase in ((dict(hid=2), 'cyclic'), (dict(quantity='EMFE'), 'sign convention')):
            with self.subTest(kwargs=kwargs):
                results, unassessed = self.compare(model(**kwargs), model(**kwargs))
                self.assertEqual(self.fields(results), [])
                self.assertTrue(all(phrase in u['reason'] or 'lowest' in u['reason']
                                    for u in unassessed))
                self.assertTrue(any(phrase in u['reason'] for u in unassessed))

    def test_invalid_metadata_fails_even_when_both_outputs_match(self):
        for kwargs in (dict(gm=-1.), dict(gm=0.), dict(freq=-20**0.5/6.283185307*10),
                       dict(freq=0.), dict(freq=4.)):
            with self.subTest(kwargs=kwargs):
                results, unassessed = self.compare(model(**kwargs), model(**kwargs))
                middle = [r for r in results if r['mode'] == 2]
                self.assertTrue(middle)
                self.assertFalse(any(r['passed'] for r in middle))
                self.assertEqual(self.fields(results), [])
                self.assertTrue(any('invalid' in u['reason'] for u in unassessed))

    def test_duplicate_or_malformed_critical_headers_are_rejected(self):
        gk = '    1PGK                4.000000E+02\n'
        duplicate = model().replace(gk, gk+gk, 1)
        malformed = model().replace(gk, '    1PGK                not-a-number\n', 1)
        for text in (duplicate, malformed):
            with self.subTest(), self.assertRaises(ValueError):
                self.compare(text, text)

    def test_mode_identity_mismatch_is_rejected(self):
        swapped = model().replace('    1PMODE                         2',
                                  '    1PMODE                         4')
        with self.assertRaises(ValueError):
            self.compare(swapped, model())


if __name__ == '__main__':
    unittest.main()
