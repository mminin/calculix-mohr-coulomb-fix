"""Input failures must never qualify as exact-MODALSTRESS guard coverage."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('modal_domain', ROOT/'verify/issue029/modalstress/check_domain.py')
domain = importlib.util.module_from_spec(spec); spec.loader.exec_module(domain)

DECK = ('*ELSET,ELSET=EALL,GENERATE\n1,32\n*ELASTIC\n  210000.0,        .3\n'
        '*DENSITY\n7.8E-9\n*STEP\n*FREQUENCY,STORAGE=YES\n10\n*END STEP\n'
        '*STEP\n*SENSITIVITY\nMODALSTRESS,NALL,10.,5.e7\n*END STEP\n')


class DomainTests(unittest.TestCase):
    def test_variants_are_separate_and_have_valid_stress_point_labels(self):
        v = domain.variants(DECK)
        self.assertEqual(v['original'], (DECK, None))
        initial = v['prestress_zero'][0].split('*INITIAL CONDITIONS,TYPE=STRESS\n')[1].split('*STEP')[0]
        rows = [r.split(',') for r in initial.splitlines()]
        self.assertEqual(len(rows), 256)
        self.assertEqual({(int(r[0]),int(r[1])) for r in rows},
                         {(e,g) for e in range(1,33) for g in range(1,9)})
        self.assertTrue(all(len(r)==8 and all(float(x)==0 for x in r[2:]) for r in rows))
        self.assertIn('*TEMPERATURE\nNALL,0.', v['thermal_zero'][0])
        self.assertIn('MODALSTRESS,NALL,10.,1.e30', v['nlgeom'][0])
        with self.assertRaises(ValueError): domain.variants(DECK.replace('1,32','1,33'))

    def test_only_specific_enabled_guard_rejection_counts(self):
        message = ('*ERROR in stress_sen_dv: MODALSTRESS_EXACT_DGDU requested, but prestress\n'
                   ' is outside the supported linear-elastic small-strain modal domain\n')
        self.assertTrue(domain.outcome_ok(201, message, 'enabled', 'prestress'))
        for code,log,mode,reason in ((201,'*ERROR in calinput','enabled','prestress'),
                (201,message,'default','prestress'),(201,message,'zero','prestress'),
                (201,message,'enabled','thermal analysis'),(-11,message,'enabled','prestress'),
                ('timeout',message,'enabled','prestress'),(201,message+'*ERROR extra','enabled','prestress'),
                (False,'','default',None)):
            with self.subTest(code=code,mode=mode,reason=reason):
                self.assertFalse(domain.outcome_ok(code,log,mode,reason))
        self.assertTrue(domain.outcome_ok(0,'','enabled',None))

    def test_empty_or_nonfinite_fields_are_not_native_success_evidence(self):
        f = SimpleNamespace(ids=(1,), values=np.array([[np.nan]]))
        for fields in ([], [f]):
            with self.subTest(fields=fields),patch.object(domain,'read_frd',return_value=((),fields)),self.assertRaises(ValueError):
                domain.frames(Path('/unused'))


if __name__ == '__main__': unittest.main()
