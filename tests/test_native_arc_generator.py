"""Native overlays must reject ambiguous anchors and preserve input sources."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue020'))
from native_arc import SPOOL, generate, instrument

TEXT = ('#include "riksbordered.h"\nvoid driver(){\n  Riks riks={0};\n'
        '    iit=1;\n'+SPOOL+'\n'+6*'  results(co,arg);\n'+
        '        if(mc_ls_failed&&(qa[2]<=0.||qa[2]>0.5)) qa[2]=0.5;\n'
        '\tcheckconvergence(args);\n}\n')


class NativeArcGeneratorTests(unittest.TestCase):
    def test_normal_build_patches_embed_the_qualified_controller(self):
        root = Path(__file__).resolve().parents[1]
        header = (root/'verify/issue020/native_arc.h').read_text()
        for target in ('2.21', 'master'):
            patch = (root/'patches'/target/'retired/0029-add-bounded-native-residual-arc.patch').read_text()
            additions = patch.split('+++ b/src/mc_native_arc.h\n', 1)[1]
            embedded = ''.join(line[1:] for line in additions.splitlines(True) if line.startswith('+'))
            self.assertEqual(embedded, header, target)

    @unittest.skipUnless(shutil.which('patch'), 'patch required')
    def test_generated_patch_applies_exactly_without_editing_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'input'; source.mkdir()
            (source/'nonlingeo.c').write_text(TEXT)
            (source/'checkconvergence.c').write_text('CCX_REQUIRE_ACTUAL_CORRECTION')
            out = root/'overlay'; generate(source, out)
            self.assertEqual((source/'nonlingeo.c').read_text(), TEXT)
            tree = root/'tree'; (tree/'src').mkdir(parents=True)
            (tree/'src/nonlingeo.c').write_text(TEXT)
            with (out/'native-arc.patch').open() as patch:
                subprocess.run(['patch', '--batch', '--fuzz=0', '-p1', '-d', str(tree)],
                               stdin=patch, capture_output=True, check=True)
            self.assertEqual((tree/'src/nonlingeo.c').read_bytes(), (out/'nonlingeo.c').read_bytes())
            self.assertEqual((tree/'src/mc_native_arc.h').read_bytes(), (out/'mc_native_arc.h').read_bytes())

    def test_duplicate_or_missing_native_hook_is_rejected(self):
        for text in (TEXT.replace(SPOOL, ''), TEXT+SPOOL):
            with self.subTest(text=text[-50:]), self.assertRaises(ValueError):
                instrument(text)

    def test_repeated_instrumentation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'already'):
            instrument(instrument(TEXT))

    def test_missing_actual_correction_guard_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root/'input'; source.mkdir()
            (source/'nonlingeo.c').write_text(TEXT)
            (source/'checkconvergence.c').write_text('ordinary source')
            with self.assertRaisesRegex(ValueError, 'hardened'):
                generate(source, root/'out')
            self.assertFalse((root/'out').exists())


if __name__ == '__main__':
    unittest.main()
