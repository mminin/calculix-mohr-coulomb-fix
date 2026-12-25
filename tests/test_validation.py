"""Regression tests for the validation tooling; no solver build or network needed.

Run: python3 -m unittest discover -s tests -v (requires numpy, like verify.sh).
"""
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))
spec = importlib.util.spec_from_file_location("element", ROOT / "verify/element.py")
element = importlib.util.module_from_spec(spec)
spec.loader.exec_module(element)


def executable(path, body):
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return path


def dat(stresses, peeq):
    text = ""
    for stress in stresses:
        text += "stresses (elem, integ.pnt.)\n1 1 " + " ".join(map(str, stress)) + "\n"
    for pe in peeq:
        text += "equivalent plastic strain\n1 1 " + str(pe) + "\n"
    return text


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stress = [[1., 2., 3., 4., 5., 6.], [2., 3., 4., 5., 6., 7.]]
        self.peeq = [0.1, 0.2]
        self.output = self.root / "expected.dat"
        self.output.write_text(dat(self.stress, self.peeq))
        self.binary = self.root / "solver"

    def run_verifier(self, body):
        executable(self.binary, body)
        with patch.object(element, "cases", return_value=[("case", "unload", 10, False, "C3D8")]), \
             patch.object(element, "reference", return_value=list(zip(np.array(self.stress), self.peeq))), \
             contextlib.redirect_stdout(io.StringIO()):
            return element.run(str(self.root / "work"), [("patched", str(self.binary))])

    def test_valid_fresh_results_pass(self):
        self.assertTrue(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_stale_matching_results_do_not_mask_nonzero_exit(self):
        self.assertTrue(self.run_verifier('cp "../../../expected.dat" job.dat'))
        self.assertFalse(self.run_verifier("exit 7"))

    def test_stale_matching_results_do_not_mask_zero_exit_without_output(self):
        self.assertTrue(self.run_verifier('cp "../../../expected.dat" job.dat'))
        self.assertFalse(self.run_verifier("exit 0"))

    def test_nonzero_exit_fails_even_with_matching_new_output(self):
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat\nexit 7'))

    def test_extra_stress_records_fail(self):
        self.output.write_text(dat(self.stress + [self.stress[-1]], self.peeq))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_extra_peeq_records_fail(self):
        self.output.write_text(dat(self.stress, self.peeq + [0.2]))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_missing_records_fail(self):
        self.output.write_text(dat(self.stress[:-1], self.peeq[:-1]))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_wrong_stress_fails(self):
        self.output.write_text(dat(np.array(self.stress) + 1, self.peeq))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_wrong_peeq_fails(self):
        self.output.write_text(dat(self.stress, [0.1, 0.3]))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_wrong_intermediate_peeq_fails_with_matching_final_value(self):
        self.output.write_text(dat(self.stress, [999.0, self.peeq[-1]]))
        self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_nonfinite_intermediate_peeq_fails(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.output.write_text(dat(self.stress, [value, self.peeq[-1]]))
                self.assertFalse(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_peeq_tolerance_is_applied_at_each_increment(self):
        self.peeq = [0.0, 1e-6, 0.2]
        self.stress.append(self.stress[-1])
        for value, accepted in ((0.0, False), (1e-6, True), (1e-8, False)):
            with self.subTest(value=value):
                self.output.write_text(dat(self.stress, [0.0, value, self.peeq[-1]]))
                self.assertEqual(self.run_verifier('cp "../../../expected.dat" job.dat'), accepted)

    def test_print_roundoff_in_peeq_is_accepted(self):
        peeq = np.array(self.peeq) * (1 + element.TOL / 2)
        self.output.write_text(dat(self.stress, peeq))
        self.assertTrue(self.run_verifier('cp "../../../expected.dat" job.dat'))

    def test_binary_tags_cannot_escape_generated_run_directory(self):
        with self.assertRaisesRegex(ValueError, "not paths"):
            element.run(str(self.root / "work"), [("patched", str(self.binary)), ("../../..", str(self.binary))])

    def test_patched_tag_is_required(self):
        with self.assertRaisesRegex(ValueError, "patched="):
            element.run(str(self.root / "work"), [("stock", str(self.binary))])


class ScriptFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="calculix-validation-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        shutil.copytree(ROOT / "scripts", self.root / "scripts")

    def script(self, name, *args):
        return subprocess.run(["sh", str(self.root / "scripts" / name), *args],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=30)

    def assert_pass(self, result):
        self.assertEqual(result.returncode, 0, result.stdout)

    def assert_fail(self, result, message):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stdout)


class SuiteTests(ScriptFixture):
    def setUp(self):
        super().setUp()
        self.inputs = self.root / "_work/master/patched/test"
        self.inputs.mkdir(parents=True)
        self.bin = self.root / "_install/bin"
        self.bin.mkdir(parents=True)
        self.compare = self.inputs / "compare"
        # Preserve upstream compare's important behavior: solver statuses are
        # ignored, some inputs are skipped, and the script itself returns zero.
        self.compare.write_text('''#!/bin/sh
for input in *.inp; do
    case "$input" in *.rfn.inp) continue ;; esac
    ~/CalculiX/src/CalculiX "${input%.inp}"
done
: > error.$$
exit 0
''')
        self.job("elastic")
        self.solvers()

    def job(self, name, frd=False):
        (self.inputs / f"{name}.inp").write_text("** fixture\n")
        (self.inputs / f"{name}.dat.ref").write_text("data\n")
        if frd:
            (self.inputs / f"{name}.frd.ref").write_text("results\n")

    def solvers(self, patched='printf "data\\n" > "$1.dat"', stock=None):
        for tag, body in (("patched", patched), ("stock", stock if stock is not None else patched)):
            executable(self.bin / f"ccx-master-{tag}", body)

    def test_both_solvers_failing_without_output_fail(self):
        self.solvers("exit 7")
        self.assert_fail(self.script("test.sh", "master", "--full"), "solver exit 7")

    def test_one_failed_solver_fails(self):
        self.solvers("exit 7", 'printf "data\\n" > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"), "solver exit 7")

    def test_zero_exit_without_output_fails(self):
        self.solvers("exit 0")
        self.assert_fail(self.script("test.sh", "master", "--full"), "missing elastic.dat")

    def test_empty_output_with_nonempty_reference_fails(self):
        self.solvers(': > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"), "empty elastic.dat")

    def test_legitimate_empty_output_with_empty_reference_passes(self):
        (self.inputs / "elastic.dat.ref").write_text("")
        self.solvers(': > "$1.dat"')
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def test_copied_stale_output_is_not_accepted(self):
        (self.inputs / "elastic.dat").write_text("stale\n")
        self.solvers("exit 0")
        self.assert_fail(self.script("test.sh", "master", "--full"), "missing elastic.dat")

    def test_cleanup_failure_is_not_hidden_by_other_successful_jobs(self):
        (self.inputs / "elastic.dat").mkdir()
        self.job("other")
        self.assert_fail(self.script("test.sh", "master", "--full"), "elastic: solver exit")

    def test_success_without_optional_frd_passes(self):
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def test_missing_required_frd_fails(self):
        self.job("elastic", frd=True)
        self.assert_fail(self.script("test.sh", "master", "--full"), "missing elastic.frd")

    def test_non_mohr_output_difference_fails(self):
        self.solvers('printf "changed\\n" > "$1.dat"', 'printf "data\\n" > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"), "elastic.dat is not a Mohr-Coulomb example")

    def test_mohr_difference_passes(self):
        (self.inputs / "elastic.inp").unlink()
        self.job("mohr3")
        self.solvers('printf "changed\\n" > "$1.dat"', 'printf "data\\n" > "$1.dat"')
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def test_frd_date_headers_are_ignored(self):
        self.job("elastic", frd=True)
        self.solvers('printf "data\\n" > "$1.dat"\nprintf "    1U date one\\nresults\\n" > "$1.frd"',
                     'printf "data\\n" > "$1.dat"\nprintf "    1U date two\\nresults\\n" > "$1.frd"')
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def test_empty_frd_on_one_side_is_still_a_difference(self):
        self.solvers('printf "data\\n" > "$1.dat"\n: > "$1.frd"', 'printf "data\\n" > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"), "elastic.frd is not a Mohr-Coulomb example")

    def test_upstream_script_failure_is_propagated(self):
        self.compare.write_text("exit 9\n")
        self.assert_fail(self.script("test.sh", "master", "--full"), "comparison script failed")

    def test_no_solver_invocations_fails(self):
        self.compare.write_text(": > error.$$\nexit 0\n")
        self.assert_fail(self.script("test.sh", "master", "--full"), "no solver invocations")

    def test_skipped_refinement_inputs_are_not_compared(self):
        self.job("skip.rfn")
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def expect_exit(self, line):
        with open(self.root / "scripts/expected-exits.txt", "a") as f:
            f.write(line + "\n")

    def test_listed_expected_exit_passes(self):
        self.expect_exit("master elastic 201 fixture")
        self.solvers('printf "data\\n" > "$1.dat"\nexit 201')
        self.assert_pass(self.script("test.sh", "master", "--full"))

    def test_other_exit_of_a_listed_job_fails(self):
        self.expect_exit("master elastic 201 fixture")
        self.solvers('printf "data\\n" > "$1.dat"\nexit 7')
        self.assert_fail(self.script("test.sh", "master", "--full"), "solver exit 7, expected 201")

    def test_listed_job_exiting_zero_fails(self):
        self.expect_exit("master elastic 201 fixture")
        self.assert_fail(self.script("test.sh", "master", "--full"), "solver exit 0, expected 201")

    def test_expected_exit_is_per_target(self):
        self.expect_exit("2.21 elastic 201 fixture")
        self.solvers('printf "data\\n" > "$1.dat"\nexit 201')
        self.assert_fail(self.script("test.sh", "master", "--full"), "solver exit 201, expected 0")

    def restart_solver(self, tag):
        # writers leave a .rout naming the binary; readers need their own binary's .rin
        return ('case "$1" in\n'
                f'  beamwrite) printf "{tag}\\n" > beamwrite.rout ;;\n'
                f'  beamread) grep -qx {tag} beamread.rin || exit 3 ;;\n'
                'esac\n'
                'printf "data\\n" > "$1.dat"')

    def test_prerequisites_are_generated_with_each_binary(self):
        (self.inputs / "elastic.inp").unlink()
        self.job("beamread")
        self.job("beamwrite")
        self.solvers(self.restart_solver("patched"), self.restart_solver("stock"))
        self.assert_pass(self.script("test.sh", "master", "--full"))
        for tag in ("patched", "stock"):
            run = self.root / f"_work/master/test-full-{tag}"
            self.assertEqual((run / "beamread.rin").read_text(), f"{tag}\n")
            self.assertIn("beamwrite beamwrite.rout -> beamread.rin", (run / "prerequisites.txt").read_text())

    def test_failed_prerequisite_fails(self):
        self.job("beamread")
        self.job("beamwrite")
        self.solvers('[ "$1" = beamwrite ] && exit 5\nprintf "data\\n" > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"), "prerequisite beamwrite exited nonzero")

    def test_inherited_mesh_only_refinement_is_excluded_before_the_input_glob(self):
        (self.inputs/"beam10psmooth.rfn.inp").write_text("** *STEP is only a comment\n*NODE\n1,0,0,0\n")
        self.compare.write_text('''#!/bin/sh
for input in *.inp; do
    ~/CalculiX/src/CalculiX "${input%.inp}"
done
: > error.$$
exit 0
''')
        self.solvers('case "$1" in *.rfn) exit 66 ;; esac\nprintf "data\\n" > "$1.dat"')
        self.assert_pass(self.script("test.sh", "master", "--full"))
        for tag in ("patched", "stock"):
            run = self.root/f"_work/master/test-full-{tag}"
            self.assertEqual((run/"solver-status.txt").read_text(), "elastic 0\n")
            self.assertEqual((run/"excluded-refinements.txt").read_text(), "beam10psmooth.rfn.inp\n")
            self.assertTrue((run/"beam10psmooth.rfn.inp").is_file())

    def test_excluded_refinement_mesh_remains_available_to_its_reader(self):
        self.job("reader")
        (self.inputs/"reader.rfn.inp").write_text("*NODE\n1,0,0,0\n")
        self.compare.write_text('''#!/bin/sh
for input in *.inp; do
    ~/CalculiX/src/CalculiX "${input%.inp}"
done
: > error.$$
exit 0
''')
        self.solvers('''case "$1" in
    reader) test -s reader.rfn.inp || exit 3 ;;
    *.rfn) exit 66 ;;
esac
printf "data\\n" > "$1.dat"''')
        self.assert_pass(self.script("test.sh", "master", "--full"))
        for tag in ("patched", "stock"):
            run = self.root/f"_work/master/test-full-{tag}"
            self.assertEqual((run/"solver-status.txt").read_text(), "elastic 0\nreader 0\n")
            self.assertTrue((run/"reader.rfn.inp").is_file())

    def test_stale_prerequisite_cannot_mask_a_writer_that_produces_nothing(self):
        self.job("beamwrite")
        self.job("beamread")
        stale = self.inputs/"_prereq/beamwrite"
        stale.mkdir(parents=True)
        (stale/"beamwrite.rout").write_text("stale restart\n")
        self.solvers('printf "data\\n" > "$1.dat"')
        self.assert_fail(self.script("test.sh", "master", "--full"),
                         "prerequisite beamwrite did not write beamwrite.rout")

    def test_refinement_inspection_error_is_fatal(self):
        self.job("mesh.rfn")
        tools = self.root/"tools"
        tools.mkdir()
        executable(tools/"grep", '''for arg in "$@"; do
    case "$arg" in *.rfn.inp) exit 2 ;; esac
done
exec /bin/grep "$@"''')
        with patch.dict(os.environ, {"PATH": f"{tools}:{os.environ['PATH']}"}):
            self.assert_fail(self.script("test.sh", "master", "--full"),
                             "cannot inspect refinement input mesh.rfn.inp")

    def test_refined_input_with_an_analysis_step_is_retained(self):
        self.job("beam10psmooth.rfn")
        (self.inputs/"beam10psmooth.rfn.inp").write_text("*STEP,INC=100\n*STATIC\n*END STEP\n")
        self.compare.write_text('''#!/bin/sh
for input in *.inp; do
    ~/CalculiX/src/CalculiX "${input%.inp}"
done
: > error.$$
exit 0
''')
        self.assert_pass(self.script("test.sh", "master", "--full"))
        for tag in ("patched", "stock"):
            run = self.root/f"_work/master/test-full-{tag}"
            self.assertIn("beam10psmooth.rfn 0", (run/"solver-status.txt").read_text())
            self.assertEqual((run/"excluded-refinements.txt").read_text(), "")

    def test_quick_mode_detects_solver_failure(self):
        self.job("mohr3")
        self.solvers("exit 7")
        self.assert_fail(self.script("test.sh", "master"), "solver exit 7")

    def test_quick_mode_success(self):
        self.job("mohr3")
        self.assert_pass(self.script("test.sh", "master"))


class FetchTests(ScriptFixture):
    def setUp(self):
        super().setUp()
        self.upstream = self.root / "origin"
        self.upstream.mkdir()
        self.git("init", "-q")
        (self.upstream / "source").write_text("upstream source\n")
        self.git("add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "fixture")
        revision = self.git("rev-parse", "HEAD").stdout.strip()
        self.dl = self.root / "_work/dl"
        self.dl.mkdir(parents=True)
        archives = [
            ("ccx-2.21-src", "ccx_2.21.src.tar.bz2", {"CalculiX/ccx_2.21/src/mohrcoulomb.f": "source"}),
            ("ccx-2.21-test", "ccx_2.21.test.tar.bz2", {"CalculiX/ccx_2.21/test/compare": "compare"}),
            ("spooles-2.2", "spooles.2.2.tgz", {"makefile": "all:\n\ttrue\n"}),
        ]
        pins = [f"ccx-master {self.upstream} {revision}\n"]
        for name, filename, members in archives:
            archive = self.dl / filename
            self.archive(archive, members)
            pins.append(f"{name} file://{archive} {hashlib.sha256(archive.read_bytes()).hexdigest()}\n")
        (self.root / "UPSTREAM").write_text("".join(pins))

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.upstream), *args], check=True,
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def archive(self, path, members):
        with tarfile.open(path, "w:gz" if path.suffix == ".tgz" else "w:bz2") as tar:
            for name, value in members.items():
                content = value.encode()
                info = tarfile.TarInfo(name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))

    def change_pin(self, name):
        pinfile = self.root / "UPSTREAM"
        lines = []
        for line in pinfile.read_text().splitlines():
            fields = line.split()
            if fields[0] == name:
                fields[2] = "0" * len(fields[2])
            lines.append(" ".join(fields) + "\n")
        pinfile.write_text("".join(lines))

    def test_master_cold_fetch_and_matching_cache_pass(self):
        self.assert_pass(self.script("fetch.sh", "master"))
        self.assert_pass(self.script("fetch.sh", "master"))

    def test_master_wrong_revision_fails(self):
        self.assert_pass(self.script("fetch.sh", "master"))
        self.change_pin("ccx-master")
        self.assert_fail(self.script("fetch.sh", "master"), "HEAD does not match")

    def test_master_local_changes_fail_without_removing_them(self):
        self.assert_pass(self.script("fetch.sh", "master"))
        source = self.root / "_work/master/upstream/source"
        source.write_text("local work\n")
        self.assert_fail(self.script("fetch.sh", "master"), "local changes")
        self.assertEqual(source.read_text(), "local work\n")

    def test_arbitrary_existing_directory_fails(self):
        (self.root / "_work/master/upstream").mkdir(parents=True)
        self.assert_fail(self.script("fetch.sh", "master"), "not a fetched Git checkout")

    def test_archive_cold_fetch_and_matching_cache_pass(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        self.assert_pass(self.script("fetch.sh", "2.21"))

    def test_archive_changed_pin_fails(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        self.change_pin("ccx-2.21-src")
        self.assert_fail(self.script("fetch.sh", "2.21"), "mismatched pin record")

    def test_archive_missing_file_fails(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        (self.root / "_work/2.21/upstream/src/mohrcoulomb.f").unlink()
        self.assert_fail(self.script("fetch.sh", "2.21"), "incomplete")

    def test_archive_modified_file_fails(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        (self.root / "_work/2.21/upstream/src/mohrcoulomb.f").write_text("changed\n")
        self.assert_fail(self.script("fetch.sh", "2.21"), "source files changed")

    def test_unmarked_archive_cache_fails(self):
        (self.root / "_work/2.21/upstream").mkdir(parents=True)
        self.assert_fail(self.script("fetch.sh", "2.21"), "missing or mismatched pin record")

    def test_spooles_changed_pin_fails(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        self.change_pin("spooles-2.2")
        self.assert_fail(self.script("fetch.sh", "2.21"), "mismatched pin record")

    def test_spooles_build_products_do_not_invalidate_cache(self):
        self.assert_pass(self.script("fetch.sh", "2.21"))
        (self.root / "_work/SPOOLES.2.2/spooles.a").write_text("build product\n")
        self.assert_pass(self.script("fetch.sh", "2.21"))

    def test_corrupt_download_is_rejected(self):
        (self.dl / "ccx_2.21.src.tar.bz2").write_bytes(b"corrupt")
        self.assert_fail(self.script("fetch.sh", "2.21"), "checksum mismatch")
        self.assertFalse((self.root / "_work/2.21/upstream").exists())


if __name__ == "__main__":
    unittest.main()
