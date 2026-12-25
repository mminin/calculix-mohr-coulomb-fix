"""Stage sensitivity dependencies without reading outside the test tree."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('modal_controls', ROOT/'verify/issue029/modalstress/run_controls.py')
controls = importlib.util.module_from_spec(spec); spec.loader.exec_module(controls)


class ResourcesTests(unittest.TestCase):
    def test_nested_and_repeated_dependencies_are_staged(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'source'; dest = root/'run'
            source.mkdir(); dest.mkdir(); (source/'sub').mkdir()
            (source/'one.inc').write_text('*include, input=sub/two.inc\n')
            (source/'sub/two.inc').write_text('*NODE\n1,0,0,0\n')
            controls.stage_includes('*INCLUDE,INPUT=one.inc\n'*2, source, dest)
            self.assertEqual((dest/'sub/two.inc').read_text(), '*NODE\n1,0,0,0\n')
            self.assertEqual((dest/'one.inc').read_text(), (source/'one.inc').read_text())

    def test_missing_and_escaping_dependencies_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); source = root/'source'; dest = root/'run'
            source.mkdir(); dest.mkdir(); outside = root/'outside.inc'; outside.write_text('x')
            (source/'escape.inc').symlink_to(outside)
            for name in ('missing.inc', '../outside.inc', str(outside), 'escape.inc'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    controls.stage_includes('*INCLUDE,INPUT='+name, source, dest)


if __name__ == '__main__': unittest.main()
