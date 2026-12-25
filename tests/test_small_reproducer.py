"""Compact labels must preserve the model; failed experiments must stay visible."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'verify/issue020'))
import small_reproducer as model
import run_small as runner


def rows(text, card):
    return [model.data(r) for c,r in model.blocks(text) if c.upper().startswith(card.upper())]


class CompactModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = model.FIXTURE.read_text()
        cls.dense, cls.manifest = model.compact(cls.source)

    def test_every_coordinate_connectivity_stress_and_load_is_preserved(self):
        nm = self.manifest['node_labels_old_to_new']; em = self.manifest['element_labels_old_to_new']
        self.assertEqual((len(nm),len(em)),(623,180))
        self.assertEqual(set(nm.values()),set(range(1,624)))
        self.assertEqual(set(em.values()),set(range(1,181)))
        self.assertGreater(max(nm),20000); self.assertGreater(max(em),6000)
        for a,b in zip(rows(self.source,'*NODE,' )[0],rows(self.dense,'*NODE,')[0]):
            x,y = ([s.strip() for s in line.split(',')] for line in (a,b))
            self.assertEqual(int(y[0]),nm[int(x[0])]); self.assertEqual(x[1:],y[1:])
        for a,b in zip(rows(self.source,'*ELEMENT')[0],rows(self.dense,'*ELEMENT')[0]):
            x,y = (list(map(int,line.split(','))) for line in (a,b))
            self.assertEqual(y,[em[x[0]],*(nm[n] for n in x[1:])])
        for a,b in zip(rows(self.source,'*INITIAL CONDITIONS, TYPE=STRESS')[0],rows(self.dense,'*INITIAL CONDITIONS, TYPE=STRESS')[0]):
            x,y = ([s.strip() for s in line.split(',')] for line in (a,b))
            self.assertEqual(int(y[0]),em[int(x[0])]); self.assertEqual(x[1:],y[1:])
        for a,b in zip(rows(self.source,'*CLOAD')[0],rows(self.dense,'*CLOAD')[0]):
            x,y = ([s.strip() for s in line.split(',')] for line in (a,b))
            self.assertEqual(int(y[0]),nm[int(x[0])]); self.assertEqual(x[1:],y[1:])
        for name in ('*NSET, NSET=Ncut','*NSET, NSET=Ncrown'):
            a=[int(s.strip().rstrip(',')) for s in rows(self.source,name)[0]]
            b=[int(s.strip().rstrip(',')) for s in rows(self.dense,name)[0]]
            self.assertEqual(b,[nm[n] for n in a])
        self.assertEqual(rows(self.source,'*BOUNDARY'),rows(self.dense,'*BOUNDARY'))
        for name in ('*ELASTIC','*MOHR COULOMB','*MOHR COULOMB HARDENING','*DENSITY','*AMPLITUDE','*DLOAD'):
            self.assertEqual(rows(self.source,name),rows(self.dense,name))

    def test_hold_and_ramp_share_model_data_and_have_explicit_budgets(self):
        hold=model.profile(self.dense,'relaxation',True,200)
        for amp in rows(hold,'*AMPLITUDE'):
            f=[s.strip() for s in amp[0].split(',')]; self.assertEqual(f[1],f[3])
        time=rows(hold,'*STATIC')[0][0].split(',')
        self.assertEqual(time[0].strip(),time[1].strip()); self.assertEqual(time[0].strip(),time[3].strip())
        self.assertIn('*STATIC,RELAXATION,RATIO=1e-5,STEPS=200',hold)
        self.assertIn('4,8,9,16,10,4,0,1',hold)
        self.assertIn('*EL PRINT,ELSET=Eall\nS,PEEQ',hold)
        self.assertEqual(rows(hold,'*INITIAL CONDITIONS'),rows(self.dense,'*INITIAL CONDITIONS'))
        self.assertEqual(rows(hold,'*CLOAD'),rows(self.dense,'*CLOAD'))

    def test_missing_points_unknown_references_and_unsupported_cards_fail_closed(self):
        stress=rows(self.source,'*INITIAL CONDITIONS, TYPE=STRESS')[0][-1]
        cases=(self.source.replace(stress+'\n',''), self.source+'*INCLUDE,INPUT=elsewhere.inp\n',
               self.source.replace('*NSET, NSET=Ncut','*NSET, NSET=Ncut, GENERATE'),
               self.source.replace('199, 1, 4.687699000e+06','999999, 1, 4.687699000e+06'))
        for text in cases:
            with self.subTest(length=len(text)),self.assertRaises(ValueError):model.compact(text)
        with self.assertRaises(ValueError):model.profile(self.dense.replace('*STATIC\n','*STATIC,RIKS\n'))

    def test_output_creation_never_overwrites_an_existing_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'inputs';manifest=model.build(root)
            before=(root/'manifest.json').read_bytes()
            self.assertEqual(manifest['integration_points'],4860)
            self.assertFalse(manifest['full_original_model_accepted'])
            with self.assertRaises(FileExistsError):model.build(root)
            self.assertEqual((root/'manifest.json').read_bytes(),before)

    def test_changed_material_with_same_mesh_is_not_the_pinned_reproducer(self):
        with tempfile.TemporaryDirectory() as temp:
            fixture=Path(temp)/'changed.inp';fixture.write_text(self.source.replace('1833498.0','1833499.0'))
            output=Path(temp)/'outputs'
            with patch.object(model,'FIXTURE',fixture),self.assertRaisesRegex(ValueError,'pinned'):
                model.build(output)
            self.assertFalse(output.exists())


class DiagnosticAssessmentTests(unittest.TestCase):
    def test_relaxation_budget_failure_is_not_equilibrium_acceptance(self):
        log=' increment 1 attempt 1\nrelaxation: step 1 increment 1 20 pseudo-steps, unbalanced ratio .02 (NO EQUILIBRIUM; velocities in .relax)\n'
        self.assertEqual(runner.relaxation_history(log,[],1e-5,20)[0]['outcome'],'NO EQUILIBRIUM')
        with self.assertRaises(ValueError):runner.relaxation_history(log,[['1','1','1','1','1','1','1']],1e-5,20)
        with self.assertRaises(ValueError):runner.relaxation_history(log+log,[],1e-5,20)
        with self.assertRaises(ValueError):runner.relaxation_history(log.replace('20 pseudo','21 pseudo'),[],1e-5,20)
        with self.assertRaises(ValueError):runner.relaxation_history(log.replace('.02','nan'),[],1e-5,20)

    def test_complete_printed_fields_are_required_at_every_accepted_state(self):
        accepted=[['1','1','1','2','1.000000E+00','1.000000E+00','1.000000E+00']]
        text=(' displacements (vx,vy,vz) for set NALL and time 1.0000000E+00\n\n 1 .1 0 0\n\n'
              ' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time 1.0000000E+00\n\n 1 1 1 0 0 0 0 0\n\n'
              ' equivalent plastic strain (elem, integ.pnt.,pe)for set EALL and time 1.0000000E+00\n\n 1 1 .01\n\n')
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'job.dat';p.write_text(text)
            self.assertTrue(runner.printed_fields(p,accepted,[1],[1],1)['all_printed_accepted_fields_complete_and_finite'])
            for bad in (text.replace(' 1 1 .01',' 1 1 nan'),text.replace(' 1 1 .01\n',''),
                        text.replace(' 1 .1 0 0',' 2 .1 0 0'),text+text,
                        text.replace('time 1.0000000E+00','time 1.1000000E+00')):
                p.write_text(bad)
                with self.subTest(length=len(bad)),self.assertRaises(ValueError):runner.printed_fields(p,accepted,[1],[1],1)

    def fake(self, root, message='*ERROR: too many cutbacks', sleep=0):
        p=root/'solver with spaces';p.write_text('#!/usr/bin/env python3\nfrom pathlib import Path\nimport time\n'
                "Path('job.sta').write_text('header\\n')\nPath('job.cvg').write_text('header\\n')\nPath('job.dat').write_text('')\n"
                f'print({message!r},flush=True)\ntime.sleep({sleep})\nraise SystemExit(201)\n');p.chmod(0o755);return p

    def test_valid_native_failure_stays_distinct_from_success_and_bad_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);binary=self.fake(root)
            with patch.dict(os.environ,CCX_MC_TCUT='999',CCX_MC_MW='1'):
                code=runner.run(binary,root/'valid',['newton-ramp'])
            report=json.loads((root/'valid/results.json').read_text())
            self.assertEqual(code,0);self.assertTrue(report['experiment_valid'])
            self.assertFalse(report['all_small_cases_converged']);self.assertFalse(report['full_original_model_accepted'])
            env=report['runs'][0]['environment']
            self.assertEqual(env['CCX_MC_TCUT_RATIO'],'0.2840254');self.assertNotIn('CCX_MC_TCUT',env);self.assertNotIn('CCX_MC_MW',env)
            binary=self.fake(root,'*ERROR reading input')
            self.assertEqual(runner.run(binary,root/'bad',['newton-ramp']),1)
            self.assertFalse(json.loads((root/'bad/results.json').read_text())['experiment_valid'])

    def test_timeout_and_missing_candidate_support_are_not_passing_tests(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);binary=self.fake(root,sleep=2)
            self.assertEqual(runner.run(binary,root/'timeout',['newton-ramp'],timeout=.1),1)
            report=json.loads((root/'timeout/results.json').read_text());self.assertTrue(report['runs'][0]['timeout'])
            with self.assertRaises(ValueError):runner.run(binary,root/'unsupported',['newton-ramp'],actual_correction=True)
            self.assertFalse((root/'unsupported').exists())

    def test_line_search_cannot_silently_run_on_unsupported_binary_or_procedure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);binary=self.fake(root)
            with self.assertRaisesRegex(ValueError,'Newton'):
                runner.run(binary,root/'bad-procedure',['relaxation-hold-20'],line_search=True)
            with self.assertRaisesRegex(ValueError,'lacks'):
                runner.run(binary,root/'bad-binary',['newton-hold'],line_search=True)
            self.assertFalse((root/'bad-procedure').exists());self.assertFalse((root/'bad-binary').exists())

    def test_native_arc_requires_its_binary_and_explicit_supported_procedure(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);binary=self.fake(root)
            for name,cases,options in (
                ('wrong-procedure',['relaxation-hold-20'],{'native_arc':True}),
                ('wrong-binary',['newton-hold'],{'native_arc':True}),
                ('wrong-control',['elastic-native-arc-control'],{}),
                ('mixed-methods',['newton-hold'],{'native_arc':True,'line_search':True})):
                with self.subTest(name=name),self.assertRaises(ValueError):
                    runner.run(binary,root/name,cases,**options)
                self.assertFalse((root/name).exists())


if __name__=='__main__':unittest.main()
