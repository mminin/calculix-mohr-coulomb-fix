"""CLI-level controls for the release-rule assessor: structural problems must
block even when reordered serial controls reproduce them identically.

Mock executables stand in for native solvers: they copy chosen reference
DAT/FRD files into the run directory and exit with a chosen status, which
exercises the full assess_differences.py CLI without launching a solver.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ASSESSEOR = ROOT/'verify/issue029/assess_differences.py'
spec = importlib.util.spec_from_file_location('mt_release_assessor', ASSESSEOR)
assessor = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = assessor
spec.loader.exec_module(assessor)

MOCK = '''#!/usr/bin/env python3
"""Mock solver: copies chosen files from the source suite into the run directory."""
import argparse, shutil, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument('deck')
p.add_argument('--source', required=True)
p.add_argument('--copy', nargs='*', default=[])
p.add_argument('--perturb', nargs='*', default=[])  # 'old->new' text replacements
p.add_argument('--exit', type=int, default=0)
a = p.parse_args()
source = Path(a.source)
for name in a.copy:
    src = source/name
    if src.is_file():
        text = src.read_text()
        for rule in a.perturb:
            old, new = rule.split('->')
            text = text.replace(old, new)
        Path(name).write_text(text)
sys.exit(a.exit)
'''


def dat_frame(node, value, time=1):
    return f' temperatures for set MID and time {time}\n\n {node} {value}\n\n'


def frd_text(value=1., mesh_node='999999999'):
    # Fixed-width FRD: 12-char fields. The quantity descriptor carries the
    # component count and entity type in its last two whitespace fields.
    line = list(' '*75)
    line[:7] = '  100CL'
    line[12:24] = f'{1.:12.5E}'
    line[24:36] = f'{1:12d}'
    line[54:58] = '   0'
    line[74] = '1'
    text = '    2C                          NALL                   1\n'
    text += f' {mesh_node},1.0,0.,0.,0.,\n -3\n'
    text += '    1PSTEP                         1           1           1\n'
    text += ''.join(line)+'\n'+' -4  TEMP            1    1\n'
    text += ' -5  T1           1    1    0    0\n'
    text += f' -1{999999999:10d}'+''.join(f'{value:12.5E}')+'\n'
    return text+' -3\n'


class AssessorCLITests(unittest.TestCase):
    def setUp(self):
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.serial = self.root/'serial'; self.serial.mkdir()
        self.mt = self.root/'mt'; self.mt.mkdir()
        (self.serial/'deck.inp').write_text('*INITIAL CONDITIONS\n')

    def cli(self, base_args, reordered_args, output=None):
        out = Path(output or (self.root/'out'))
        cmd = [sys.executable, str(ASSESSEOR), str(self.mt), str(self.serial), str(out),
               '--base', base_args, '--reordered', *reordered_args,
               '--jobs', '2', '--timeout', '60']
        done = subprocess.run(cmd, capture_output=True, text=True)
        report = json.loads((out/'report.json').read_text()) if (out/'report.json').is_file() else None
        return done, report

    def wrapper(self, name, script, copies, perturb=None, exit=0):
        path = self.root/name
        import shutil
        shutil.copyfile(script, path.with_name(name+'.py'))
        cmd = f'exec {sys.executable} {path.with_name(name+".py")} "$@" --source {self.serial}'
        if copies:
            cmd += ' --copy '+' '.join(copies)
        for rule in perturb or []:
            cmd += f' --perturb "{rule}"'
        cmd += f' --exit {exit}'
        path.write_text('#!/bin/sh\n'+cmd+'\n')
        path.chmod(0o755)
        return str(path)

    def write_mock_script(self):
        (self.root/'mock.py').write_text(MOCK)

    def test_missing_output_blocks_despite_identical_control_failures(self):
        # Reproduction: the reference has good.dat and missing.dat; MT has only
        # good.dat; the reordered control also lacks missing.dat and exits 0.
        # Old code classified 'missing output' as serial reordering and passed.
        (self.serial/'good.inp').write_text('*INITIAL CONDITIONS\n')
        (self.serial/'missing.inp').write_text('*INITIAL CONDITIONS\n')
        (self.serial/'good.dat').write_text(dat_frame(4, 1.))
        (self.serial/'missing.dat').write_text(dat_frame(5, 2.))
        (self.mt/'good.dat').write_text(dat_frame(4, 1.))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['good.dat', 'missing.dat'])
        reordered = self.wrapper('reordered', self.root/'mock.py', ['good.dat'])
        done, report = self.cli(base, [reordered])
        self.assertEqual(done.returncode, 1, done.stdout+done.stderr)
        self.assertFalse(report['passed'])
        self.assertEqual(report['invalid'], [])
        self.assertTrue(any('missing.dat reordered: missing output' in text
                            for text in report['excluded_controls']))
        structural = [r for r in report['results'] if 'structure' in r]
        self.assertTrue(structural)
        for r in structural:
            self.assertEqual(r['structure'], 'missing output')
            self.assertEqual(r['structure_kind'], 'blocks')
            self.assertEqual(r['verdict'], 'BLOCKS')

    def test_missing_output_in_every_run_blocks(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', [])
        reordered = self.wrapper('reordered', self.root/'mock.py', [])
        done, report = self.cli(base, [reordered])
        self.assertEqual(done.returncode, 1)
        structural = [r for r in report['results'] if 'structure' in r]
        self.assertTrue(any(r['structure'] == 'missing output' and r['verdict'] == 'BLOCKS'
                            for r in structural))

    def test_nonfinite_output_blocks_despite_identical_control_failures(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 'NaN'))
        (self.mt/'deck.dat').write_text(dat_frame(4, 'NaN'))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat'])
        reordered = self.wrapper('reordered', self.root/'mock.py', ['deck.dat'])
        done, report = self.cli(base, [reordered])
        self.assertEqual(done.returncode, 1, done.stdout+done.stderr)
        self.assertFalse(report['passed'])
        structural = [r for r in report['results'] if 'structure' in r]
        self.assertTrue(structural)
        for r in structural:
            self.assertEqual(r['structure'], 'nonfinite physical field')
            self.assertEqual(r['verdict'], 'BLOCKS')

    def test_malformed_output_blocks_despite_identical_control_failures(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(' temperatures for set MID and time 1\n\n 4 x\n\n')
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat'])
        reordered = self.wrapper('reordered', self.root/'mock.py', ['deck.dat'])
        done, report = self.cli(base, [reordered])
        self.assertEqual(done.returncode, 1)
        structural = [r for r in report['results'] if 'structure' in r]
        self.assertTrue(structural)
        for r in structural:
            self.assertEqual(r['verdict'], 'BLOCKS')

    def test_valid_numeric_difference_still_passes_via_reordering(self):
        # Strict tolerance is 1e-12 + 1e-6*scale: a 1.1e-6 error on scale 1
        # fails strict. Reordered controls showing 1.0e-6 (>= a third) make it
        # a serial-reordering acceptance, exactly as before the fix.
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(dat_frame(4, 1.0000011))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat'])
        reordered = self.wrapper('reordered', self.root/'mock.py', ['deck.dat'],
                                 perturb=[' 4 1.0-> 4 1.000001'])
        done, report = self.cli(base, [reordered])
        self.assertEqual(done.returncode, 0, done.stdout+done.stderr)
        self.assertTrue(report['passed'])
        components = [r for r in report['results'] if 'component' in r]
        self.assertTrue(components)
        for r in components:
            self.assertEqual(r['verdict'], 'serial reordering')

    def test_changed_mesh_stays_scoped_and_reproduced_by_controls(self):
        (self.serial/'deck.frd').write_text(frd_text(value=1., mesh_node='999999999'))
        (self.mt/'deck.frd').write_text(frd_text(value=1., mesh_node='999999998'))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.frd'])
        reordered = self.wrapper('reordered', self.root/'mock.py', ['deck.frd'],
                                 perturb=[' 999999999,1.0-> 999999998,1.0'])
        done, report = self.cli(base, [reordered])
        structural = [r for r in report['results'] if 'structure' in r]
        self.assertTrue(structural)
        for r in structural:
            self.assertEqual(r['structure_kind'], 'mesh changed')
            self.assertEqual(r['verdict'], 'serial reordering')
        self.assertEqual(report['verdicts']['BLOCKS'], 0)
        # A mesh-only difference assesses no components, so nothing is
        # qualified: passed stays false even though nothing blocks.
        self.assertEqual(report['assessed'], 0)
        self.assertFalse(report['passed'])

    def test_incomplete_reordered_control_cannot_authorize_numeric_difference(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(dat_frame(4, 1.00002))
        (self.serial/'deck.frd').write_text(frd_text(value=2.))
        (self.mt/'deck.frd').write_text(frd_text(value=2.))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat', 'deck.frd'])
        bad = self.wrapper('bad', self.root/'mock.py', ['deck.dat'],
                           perturb=[' 4 1.0-> 4 1.00001'])
        good = self.wrapper('good', self.root/'mock.py', ['deck.dat', 'deck.frd'],
                            perturb=[' 4 1.0-> 4 1.000001'])
        done, report = self.cli(base, [bad, good])
        self.assertEqual(done.returncode, 1, done.stdout+done.stderr)
        self.assertFalse(report['passed'])
        self.assertTrue(any('deck.frd bad: missing output' in e for e in report['excluded_controls']))
        components = [r for r in report['results'] if 'component' in r]
        self.assertEqual(len(components), 1)
        self.assertEqual(components[0]['verdict'], 'BLOCKS')
        self.assertEqual(len(components[0]['serial_errors']), 1)
        self.assertLess(components[0]['serial_errors'][0], 2.e-6)

    def test_nonfinite_reordered_control_cannot_authorize_numeric_difference(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(dat_frame(4, 1.00002))
        (self.serial/'deck.frd').write_text(frd_text(value=2.))
        (self.mt/'deck.frd').write_text(frd_text(value=2.))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat', 'deck.frd'])
        bad = self.wrapper('bad', self.root/'mock.py', ['deck.dat', 'deck.frd'],
                           perturb=[' 4 1.0-> 4 1.00001',
                                    f'{2.:12.5E}->{"nan":>12}'])
        done, report = self.cli(base, [bad])
        self.assertEqual(done.returncode, 1, done.stdout+done.stderr)
        self.assertFalse(report['passed'])
        self.assertTrue(any('deck.frd bad:' in e for e in report['excluded_controls']))
        components = [r for r in report['results'] if 'component' in r]
        self.assertEqual(components[0]['serial_errors'], [])
        self.assertEqual(components[0]['verdict'], 'BLOCKS')

    def test_valid_control_can_qualify_despite_an_excluded_control(self):
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(dat_frame(4, 1.00002))
        (self.serial/'deck.frd').write_text(frd_text(value=2.))
        (self.mt/'deck.frd').write_text(frd_text(value=2.))
        self.write_mock_script()
        base = self.wrapper('base', self.root/'mock.py', ['deck.dat', 'deck.frd'])
        bad = self.wrapper('bad', self.root/'mock.py', ['deck.dat'],
                           perturb=[' 4 1.0-> 4 1.01'])
        good = self.wrapper('good', self.root/'mock.py', ['deck.dat', 'deck.frd'],
                            perturb=[' 4 1.0-> 4 1.00001'])
        done, report = self.cli(base, [bad, good])
        self.assertEqual(done.returncode, 0, done.stdout+done.stderr)
        self.assertTrue(report['passed'])
        self.assertEqual(report['invalid'], [])
        self.assertTrue(report['excluded_controls'])
        component = next(r for r in report['results'] if 'component' in r)
        self.assertEqual(len(component['serial_errors']), 1)
        self.assertLess(component['serial_errors'][0], 2.e-5)
        self.assertEqual(component['verdict'], 'serial reordering')

    def test_unsupported_format_stays_unassessed(self):
        # Encoding '2' is a recognized binary format needing a different
        # reader: it must stay explicitly unassessed, never qualified, and
        # cannot block. The parser raises before any component is compared.
        binary = frd_text(value=1.).replace(
            "    2C                          NALL                   1",
            "    2C                          NALL                   2")
        (self.serial/'deck.frd').write_text(binary)
        (self.mt/'deck.frd').write_text(binary)
        (self.serial/'deck.dat').write_text(dat_frame(4, 1.))
        (self.mt/'deck.dat').write_text(dat_frame(4, 1.))
        self.write_mock_script()
        # No solver control should be launched just to rediscover that this
        # format needs a separate reader. These executables would fail if run.
        base = self.wrapper('base', self.root/'mock.py', ['deck.frd', 'deck.dat'], exit=23)
        reordered = self.wrapper('reordered', self.root/'mock.py', ['deck.frd', 'deck.dat'], exit=23)
        done, report = self.cli(base, [reordered])
        self.assertEqual(report['verdicts']['BLOCKS'], 0)
        # DAT can pass its assessed scope while binary FRD is explicitly left
        # unassessed. This cannot establish complete output/MT qualification.
        self.assertEqual(report['assessed'], 1)
        rows = [r for r in report['results'] if r.get('file') == 'deck.frd']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['verdict'], 'unassessed')
        self.assertFalse(report['complete_output_assessment'])
        self.assertFalse(report['full_mt_qualified'])
        self.assertTrue(report['passed'])

    def test_structure_kind_classification(self):
        self.assertEqual(assessor.structure_kind('missing output'), 'blocks')
        self.assertEqual(assessor.structure_kind('nonfinite physical field'), 'blocks')
        self.assertEqual(assessor.structure_kind('nonfinite FRD field'), 'blocks')
        self.assertEqual(assessor.structure_kind('invalid fixed-width FRD value record'), 'blocks')
        self.assertEqual(
            assessor.structure_kind('FRD mesh differs; geometry/connectivity require assessment'),
            'mesh changed')
        self.assertEqual(assessor.structure_kind('binary mesh requires separate assessment'), 'unassessed')
        self.assertEqual(
            assessor.structure_kind('legacy short-ID ASCII field requires separate assessment'),
            'unassessed')


if __name__ == '__main__':
    unittest.main()
