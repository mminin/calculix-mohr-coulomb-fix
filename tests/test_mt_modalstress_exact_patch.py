"""The private exact-derivative patch must refuse unrecognized sources."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('exact_vm_patch', ROOT/'verify/issue029/modalstress/exact_vm_patch.py')
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

SOURCE = '''void stress_sen_dv(ITG *node,ITG *idir,double *stn,ITG *ialnneigh,ITG *naneigh,
  double *expks,char *objectset,ITG *iobject,double *dgdu,ITG *ithermal,ITG *iprestr,
  ITG *iperturb,ITG *nelcon,ITG *nplicon,ITG *nplkcon,ITG *ntmat_,ITG *ielmat,
  ITG *ipkon,char *lakon,ITG *mi,ITG *ne){
  ITG mt=4;
  /* calculating the perturbed stresses */
  resultsmech();
  /* Calculate KS-function and sensitivity */
  FORTRAN(objective_stress_se,(&dksper));
  dgdu[*idof]=dksper/(*dispmin**expks);
  SFREE(fn);
}
'''


class ExactPatchTests(unittest.TestCase):
    def test_patch_gates_modalstress_and_keeps_original_fd(self):
        out = patcher.patch(SOURCE)
        self.assertEqual(out.count('dgdu[*idof]=dksper/(*dispmin**expks);'), 1)
        self.assertIn('"MODALSTRESS")==0', out)
        self.assertIn('getenv("MODALSTRESS_DIAG_FD")', out)
        self.assertIn('strcmp(getenv("MODALSTRESS_EXACT_DGDU"),"1")==0', out)
        self.assertIn('!modalstress_ks_derivative(sum,xstress,*expks,&dgdu[*idof])', out)
        self.assertIn('getenv("MODALSTRESS_EXACT_DGDU")!=NULL', out)
        for reason in ('thermal analysis', 'prestress', 'geometric nonlinearity', 'user element',
                       'not linear elastic', 'plastic material', 'invalid MODALSTRESS KS', 'nonfinite'):
            self.assertIn(reason, out)
        self.assertGreaterEqual(out.count('exit(201)'), 4)
        # nplicon/nplkcon are NULL without plasticity: never dereference unguarded
        self.assertIn('(nplicon!=NULL)&&(nplicon[', out)
        self.assertIn('(nplkcon!=NULL)&&(nplkcon[', out)
        self.assertNotIn('if((nplicon[', out)
        exact = out.index('if(exactvm){\n    char field')
        self.assertLess(out.index('ITG exactvm=0;'), out.index('if(exactvm){\n    memset'))
        self.assertLess(exact, out.index('}else{'))
        self.assertLess(out.index('}else{'), out.index('FORTRAN(objective_stress_se'))
        self.assertLess(out.index('dv[(*node-1)*mt+*idir]=1.;'), out.index('resultsmech'))
        self.assertEqual(out.count('{'), out.count('}'))

    def test_unrecognized_sources_are_refused(self):
        cases = [SOURCE.replace('  /* calculating the perturbed stresses */\n', ''),
                 SOURCE.replace('  /* Calculate KS-function and sensitivity */',
                                '  /* Calculate KS-function and sensitivity */\n'*2),
                 SOURCE.replace('dgdu[*idof]=dksper/(*dispmin**expks);', 'dgdu[*idof]=dksper;'),
                 SOURCE.replace('ITG *ialnneigh', 'ITG *other'),
                 SOURCE.replace('ITG *nplkcon', 'ITG *other')]
        for text in cases:
            with self.subTest(), self.assertRaises(ValueError):
                patcher.patch(text)


if __name__ == '__main__':
    unittest.main()
