"""The default build must not silently enable an experimental convergence policy."""
import importlib.util
import os
from pathlib import Path
import tempfile
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('patch_series', ROOT/'scripts/patch_series.py')
series = importlib.util.module_from_spec(spec)
spec.loader.exec_module(series)


class PatchSeriesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.directory = self.root/'patches/2.21'
        (self.directory/'candidate').mkdir(parents=True)
        for name in ('0001-fix.patch', '0021-restart.patch', '0023-material.patch', '0026-stabilize.patch'):
            (self.directory/name).write_text('fixture\n')
        (self.directory/'candidate'/series.FORECAST).write_text('candidate\n')
        (self.directory/'candidate'/series.MT_SOLVE).write_text('MT solve safety\n')
        (self.directory/'candidate'/series.MT_CORIOLIS).write_text('Coriolis QZ\n')
        (self.directory/'candidate/0099-unrequested.patch').write_text('another candidate\n')

    def test_default_excludes_candidates(self):
        self.assertEqual([p.name[:4] for p in series.select(self.root, '2.21')],
                         ['0001', '0021', '0023', '0026'])

    def test_forecast_is_inserted_in_numeric_order(self):
        paths = series.select(self.root, '2.21', forecast=True)
        self.assertEqual([p.name[:4] for p in paths], ['0001', '0021', '0022', '0023', '0026'])
        self.assertEqual(paths[2].parent.name, 'candidate')

    def test_missing_explicit_candidate_fails(self):
        (self.directory/'candidate'/series.FORECAST).unlink()
        with self.assertRaisesRegex(ValueError, 'missing requested'):
            series.select(self.root, '2.21', forecast=True)

    def test_mt_and_combined_builds_require_the_safe_solve_candidate(self):
        self.assertEqual([p.name[:4] for p in series.select(self.root, '2.21', mt=True)],
                         ['0001', '0021', '0023', '0026', '0027', '0030'])
        self.assertEqual([p.name[:4] for p in series.select(self.root, '2.21', forecast=True, mt=True)],
                         ['0001', '0021', '0022', '0023', '0026', '0027', '0030'])
        (self.directory/'candidate'/series.MT_SOLVE).unlink()
        with self.assertRaisesRegex(ValueError, 'missing requested MT solve'):
            series.select(self.root, '2.21', mt=True)

    def test_duplicate_numbers_fail(self):
        (self.directory/'0022-accidental-default.patch').write_text('fixture\n')
        with self.assertRaisesRegex(ValueError, 'duplicate patch number'):
            series.select(self.root, '2.21', forecast=True)

    def test_empty_series_fails(self):
        with self.assertRaisesRegex(ValueError, 'no patches'):
            series.select(self.root, 'master')

    def test_real_default_series_omits_0022_on_both_targets(self):
        for target in ('2.21', 'master'):
            with self.subTest(target=target):
                default = series.select(ROOT, target)
                enabled = series.select(ROOT, target, forecast=True)
                # 0031: local Mohr-Coulomb convergence check (issues 020/021)
                # 0032: reject older restart files (issue 022)
                # 0033: optional viscous regularization (issue 049)
                # 0034: adaptive damping for *STATIC,RELAXATION (issue 023)
                expected = (set(range(1, 27))-{22})|{31, 32, 33, 34}
                if target == 'master':
                    expected.remove(11)  # initial-solution reader fix is 2.21-only
                self.assertEqual({int(p.name[:4]) for p in default}, expected)
                self.assertFalse(any(p.name.startswith('0022-') for p in default))
                self.assertEqual([p for p in enabled if p not in default],
                                 [ROOT/'patches'/target/'candidate'/series.FORECAST])
                mt = series.select(ROOT, target, mt=True)
                self.assertEqual([p for p in mt if p not in default],
                                 [ROOT/'patches'/target/'candidate'/name for name in
                                  (series.MT_SOLVE, series.MT_CORIOLIS)])
                self.assertFalse(any(p.parent.name == 'retired' for p in default+enabled+mt))


class BuildSelectionTests(unittest.TestCase):
    def test_default_and_forecast_builds_are_separate_and_preserve_symlinked_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(ROOT/'scripts', root/'scripts')
            (root/'scripts/fetch.sh').write_text('#!/bin/sh\nexit 0\n')
            original = root/'cache/src'
            original.mkdir(parents=True)
            (original/'marker').write_text('stock\n')
            (original/'solve_marker').write_text('original-solve\n')
            (original/'coriolis_marker').write_text('legacy\n')
            (root/'_work/master').mkdir(parents=True)
            (root/'_work/master/upstream').symlink_to(original.parent, target_is_directory=True)
            (root/'_work/SPOOLES.2.2').mkdir()
            (root/'_work/SPOOLES.2.2/spooles.a').touch()
            (root/'_work/SPOOLES.2.2/MT/src').mkdir(parents=True)
            (root/'_work/SPOOLES.2.2/MT/src/spoolesMT.a').touch()
            (root/'_work/SPOOLES.2.2/list_marker').write_text('unlocked\n')
            listfix = root/'patches/spooles/0001-lock-shared-list-handoffs.patch'
            listfix.parent.mkdir(parents=True)
            listfix.write_text('--- a/list_marker\n+++ b/list_marker\n@@ -1 +1 @@\n-unlocked\n+locked\n')
            patches = root/'patches/master'
            (patches/'candidate').mkdir(parents=True)
            def edit(before, after, filename='marker'):
                return f'--- a/src/{filename}\n+++ b/src/{filename}\n@@ -1 +1 @@\n-{before}\n+{after}\n'
            (patches/'0001-fix.patch').write_text(edit('stock', 'default'))
            (patches/'candidate'/series.FORECAST).write_text(edit('default', 'forecast'))
            (patches/'candidate'/series.MT_SOLVE).write_text(edit('original-solve', 'safe-mt-solve', 'solve_marker'))
            (patches/'candidate'/series.MT_CORIOLIS).write_text(edit('legacy', 'qz', 'coriolis_marker'))
            fake_tools = root/'tools'
            fake_tools.mkdir()
            make = fake_tools/'make'
            make.write_text('''#!/bin/sh
shift
directory=$1
printf '%s\\n' "$@" > "$directory/build-args.txt"
case " $* " in *" lib "*) mkdir -p "$directory/src"; touch "$directory/spooles.a" "$directory/src/spoolesMT.a"; exit 0;; esac
printf '#!/bin/sh\\nexit 0\\n' > "$directory/CalculiX"
chmod +x "$directory/CalculiX"
''')
            make.chmod(0o755)
            env = dict(os.environ, PATH=str(fake_tools)+os.pathsep+os.environ['PATH'])
            for flags in ([], ['--forecast'], ['--mt'], ['--forecast', '--mt', '--stock']):
                result = subprocess.run(['sh', str(root/'scripts/build.sh'), 'master', *flags],
                                        env=env, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertEqual((original/'marker').read_text(), 'stock\n')
                self.assertEqual((original/'solve_marker').read_text(), 'original-solve\n')
            self.assertEqual((root/'_work/master/patched/src/marker').read_text(), 'default\n')
            self.assertEqual((root/'_work/master/patched-forecast/src/marker').read_text(), 'forecast\n')
            for suffix in ('-mt', '-forecast-mt'):
                self.assertEqual((root/f'_work/master/patched{suffix}/src/solve_marker').read_text(), 'safe-mt-solve\n')
                self.assertEqual((root/f'_work/master/patched{suffix}/src/coriolis_marker').read_text(), 'qz\n')
            self.assertEqual((root/'_work/master/patched/src/solve_marker').read_text(), 'original-solve\n')
            self.assertEqual((root/'_work/master/stock/src/marker').read_text(), 'stock\n')
            stock_args=(root/'_work/master/stock/src/build-args.txt').read_text()
            self.assertNotIn('-DUSE_MT', stock_args)
            self.assertNotIn('spoolesMT.a', stock_args)
            mt_args=(root/'_work/master/patched-forecast-mt/src/build-args.txt').read_text()
            self.assertIn('-DUSE_MT', mt_args)
            self.assertIn('spoolesMT.a', mt_args)
            # MT links the patched private library first; the pinned one stays as released.
            self.assertIn('SPOOLES.2.2-mt/spooles.a', mt_args)
            self.assertLess(mt_args.index('SPOOLES.2.2-mt/spooles.a'), mt_args.index('SPOOLES.2.2/spooles.a'))
            self.assertNotIn('SPOOLES.2.2-mt', stock_args)
            self.assertNotIn('SPOOLES.2.2-mt', (root/'_work/master/patched/src/build-args.txt').read_text())
            self.assertEqual((root/'_work/SPOOLES.2.2-mt/list_marker').read_text(), 'locked\n')
            self.assertEqual((root/'_work/SPOOLES.2.2/list_marker').read_text(), 'unlocked\n')
            result = subprocess.run(['sh', str(root/'scripts/build.sh'), 'master', '--residual-arc'],
                                    env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 2)  # retired option
            listfix.unlink()
            result = subprocess.run(['sh', str(root/'scripts/build.sh'), 'master', '--mt'],
                                    env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('missing required MT patch', result.stderr)
            for name in ('ccx-master-patched', 'ccx-master-patched-forecast', 'ccx-master-patched-mt',
                         'ccx-master-patched-forecast-mt',
                         'ccx-master-stock'):
                self.assertTrue((root/'_install/bin'/name).is_file())


if __name__ == '__main__':
    unittest.main()
