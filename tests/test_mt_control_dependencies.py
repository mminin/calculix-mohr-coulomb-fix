"""Reordering controls regenerate inputs with their own solver, like test.sh."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
import check_ordering_null as control


class DependencyTests(unittest.TestCase):
    def check(self, fail=False, missing=False, view=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root/'source'; source.mkdir()
            deck, parent, dest = ('axrad2', 'axrad2', 'axrad2.vwf') if view else \
                ('beamhtfc2', 'beamhtfc', 'beamhtfc2.rin')
            for name in (deck, parent):
                (source/f'{name}.inp').write_text('*VIEWFACTOR,READ\n' if view else '*STEP\n')
            (source/dest).write_text('retained serial input')
            binary = root/'native'
            binary.write_text('#!'+sys.executable+'\n'+f'''
from pathlib import Path
import sys
deck=sys.argv[1]
prereq=deck=='beamhtfc' or '*VIEWFACTOR,WRITE' in Path(deck+'.inp').read_text()
if prereq:
 if {fail!r}:raise SystemExit(3)
 if not {missing!r}:Path('axrad2.vwf' if deck=='axrad2' else deck+'.rout').write_text('this solver input')
else:
 assert Path({dest!r}).read_text()=='this solver input'
 Path(deck+'.dat').write_text('dependent completed')
''')
            binary.chmod(0o755)
            status = control.run(binary, deck, source, root/'run', 1, 3)
            self.assertEqual((source/dest).read_text(), 'retained serial input')
            if fail or missing:
                self.assertIsNone(status['exit'])
                self.assertFalse((root/f'run/{deck}.dat').exists())
                self.assertIn('prerequisite', status['error'])
            else:
                self.assertEqual(status['exit'], 0)
                self.assertEqual((root/f'run/{dest}').read_text(), 'this solver input')
                self.assertEqual(status['prerequisites'][0]['generated_sha256'],
                                 control.sha(root/f'run/{dest}'))

    def test_restart_reads_its_own_generated_input(self):
        self.check()

    def test_failed_prerequisite_stops_dependent_solver(self):
        self.check(fail=True)

    def test_success_without_checkpoint_stops_dependent_solver(self):
        self.check(missing=True)

    def test_viewfactor_read_uses_write_prerequisite_without_editing_source(self):
        self.check(view=True)


if __name__ == '__main__':
    unittest.main()
