"""Known limitations must be distinguished from broken solver invocations."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import apex
import common
import tunnel
import uniaxial


class ExpectedFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="calculix-benchmarks-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def solver(self, tag="patched", n=7, rc=201, message="*ERROR: too many cutbacks",
               stress="0", peeq="0", npeeq=None):
        output = self.root / f"{tag}.dat"
        output.write_text(("stresses (elem, integ.pnt.)\n1 1 " + " ".join([stress] * 6) + "\n") * n
                          + ("equivalent plastic strain\n1 1 " + peeq + "\n") * (n if npeeq is None else npeeq))
        binary = self.root / tag
        binary.write_text("#!/bin/sh\n"
                          f"cp {shlex.quote(str(output))} job.dat\n"
                          f"printf '%s\\n' {shlex.quote(message)}\nexit {rc}\n")
        binary.chmod(0o755)
        return str(binary)

    def apex_statuses(self, patched, stock=None):
        return [r.status for r in apex.run(str(self.root / "runs"), patched, stock)]

    def test_apex_cli_rejects_two_immediately_failed_solvers(self):
        binary = self.solver(n=0, rc=1, message="")
        result = subprocess.run([sys.executable, str(ROOT / "benchmarks/run.py"), str(self.root / "runs"),
                                 f"patched={binary}", f"stock={binary}", "only=apex"],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("fail 3", result.stdout)

    def test_only_zero_dilation_apex_failure_is_expected(self):
        binary = self.solver()
        self.assertEqual(self.apex_statuses(binary), ["xfail", "fail", "fail"])
        self.assertEqual(self.apex_statuses(binary, self.solver("stock")), ["xfail", "fail", "fail"])

    def test_apex_rejects_invalid_or_unrelated_failures(self):
        for kwargs in ({"n": 0}, {"rc": 0}, {"rc": 139}, {"message": "*ERROR: invalid input"},
                       {"stress": "nan"}, {"peeq": "inf"}, {"npeeq": 0}, {"n": 61}):
            with self.subTest(**kwargs):
                self.assertEqual(self.apex_statuses(self.solver(**kwargs)), ["fail"] * 3)

    def test_apex_timeout_is_a_failure(self):
        binary = self.solver()
        def timeout_after_output(*args, **kwargs):
            common.run_ccx(*args, **kwargs)
            return None
        with patch.object(apex, "run_ccx", side_effect=timeout_after_output):
            self.assertEqual(self.apex_statuses(binary), ["fail"] * 3)

    def test_apex_requires_valid_stock_failure_at_same_increment(self):
        binary = self.solver()
        for kwargs in ({"n": 6}, {"rc": 1}, {"npeeq": 0}):
            with self.subTest(**kwargs):
                self.assertEqual(self.apex_statuses(binary, self.solver("stock", **kwargs)), ["fail"] * 3)

    def test_apex_completion_is_an_unexpected_pass_only_with_valid_output(self):
        self.assertEqual(self.apex_statuses(self.solver(n=60, rc=0)), ["xpass", "fail", "fail"])
        for kwargs in ({"rc": 201}, {"rc": 0, "npeeq": 0}, {"rc": 0, "stress": "nan"}):
            with self.subTest(**kwargs):
                self.assertEqual(self.apex_statuses(self.solver(n=60, **kwargs)), ["fail"] * 3)

    def test_positive_dilation_requires_correct_stress_and_peeq_at_every_increment(self):
        zero = (201, 8, True, True, np.zeros((8, 6)), np.zeros(8))
        expected = []
        for psi in (10, 30):
            ref = apex.reference(psi)
            expected.append((0, 60, True, False, np.array([r[0] for r in ref]), np.array([r[1] for r in ref])))
        with patch.object(apex, "reached", side_effect=[zero, *expected]):
            self.assertEqual(self.apex_statuses("fixed"), ["xfail", "pass", "pass"])
        for index in (4, 5):
            damaged = list(expected[0])
            damaged[index] = damaged[index].copy()
            damaged[index][20] += 1.
            with self.subTest(damaged=index):
                with patch.object(apex, "reached", side_effect=[zero, tuple(damaged), expected[1]]):
                    self.assertEqual(self.apex_statuses("fixed"), ["xfail", "fail", "pass"])

    def test_convergence_error_requires_exit_code_and_final_fatal_diagnostic(self):
        messages = ("too many cutbacks", "increment size smaller than minimum", "too many iterations needed",
                    "solution seems to diverge; please try automatic incrementation")
        log = self.root / "ccx.log"
        self.assertFalse(common.nonconvergence(str(self.root), 201))
        for message in messages:
            log.write_text(f" *ERROR: {message}\n")
            self.assertTrue(common.nonconvergence(str(self.root), 201))
            for rc in (0, 1, 255, -11, None):
                with self.subTest(message=message, rc=rc):
                    self.assertFalse(common.nonconvergence(str(self.root), rc))
        log.write_text(" *ERROR: too many cutbacks\n *ERROR: invalid input\n")
        self.assertFalse(common.nonconvergence(str(self.root), 201))

    def test_uniaxial_known_failure_requires_correct_stresses_through_yield(self):
        (self.root / "ccx.log").write_text(" *ERROR: solution seems to diverge; please try\n")
        for rc, n, error, status in ((201, 6, 0.0, "xfail"), (201, 10, 0.0, "xfail"),
                                     (201, 0, 0.0, "fail"), (201, 5, 0.0, "fail"),
                                     (201, 6, 1.0, "fail"), (None, 6, 0.0, "fail"),
                                     (139, 6, 0.0, "fail"), (0, 6, 0.0, "fail"),
                                     (0, 40, 0.0, "xpass"), (0, 40, 1.0, "fail")):
            with self.subTest(rc=rc, n=n, error=error):
                dat, sta = [], []
                for i, stress in enumerate(uniaxial.closed_form()[:n]):
                    time = (i+1)/uniaxial.NINC
                    dat += [f"stresses (elem, integ.pnt.) for set EALL and time {time:.8f}"]
                    dat += [f"1 {gp} "+" ".join(map(str, stress)) for gp in range(1, 9)]
                    dat += [f"equivalent plastic strain for set EALL and time {time:.8f}"]
                    q = max(i+2-uniaxial.FIRST_YIELD, 0)*1.e-6
                    dat += [f"1 {gp} {q:.12e}" for gp in range(1, 9)]
                    step, increment = divmod(i, uniaxial.NINC)
                    sta.append(f"{step+1} {increment+1} 1 2 {time:.8f} {(increment+1)/uniaxial.NINC:.8f} .05")
                (self.root/"job.dat").write_text("\n".join(dat)+"\n")
                (self.root/"job.sta").write_text("\n".join(sta)+"\n")
                attempts = [(0, 40, 0.0, str(self.root))] * 2 + [(rc, n, error, str(self.root))] * 2
                with patch.object(uniaxial, "attempt", side_effect=attempts):
                    outcomes = uniaxial.run(str(self.root), "patched")
                statuses = ["pass", "xpass"] if status == "xpass" else [status, status]
                self.assertEqual([o.status for o in outcomes[-2:]], statuses)

    def test_uniaxial_extra_output_fails_without_broadcast_error(self):
        binary = self.solver(n=41, rc=0)
        outcomes = uniaxial.run(str(self.root / "runs"), binary)
        self.assertEqual([r.status for r in outcomes], ["fail"] * 4)

    def test_nonassociated_tunnel_failure_is_no_longer_expected(self):
        for rc, time, message, status in (
                (201, 0.865, "*ERROR: too many cutbacks", "fail"),
                (201, 0.915, "*ERROR: increment size smaller than minimum", "fail"),
                (201, 0.0, "*ERROR: too many cutbacks", "fail"),
                (201, 0.865, "*ERROR: invalid input", "fail"),
                (None, 0.865, "*ERROR: too many cutbacks", "fail"),
                (139, 0.865, "*ERROR: too many cutbacks", "fail"),
                (0, 0.865, "", "fail"), (0, 1.0, "", "fail")):
            with self.subTest(rc=rc, time=time, message=message):
                def run_ccx(binary, d, **kwargs):
                    (Path(d) / "ccx.log").write_text(message + "\n")
                    (Path(d) / "job.sta").write_text(f"1 1 1 1 {time} {time} 0.01\n")
                    return 1 if "psi30" in Path(d).parts else rc
                with patch.object(tunnel, "deck", return_value=[]), \
                     patch.object(tunnel, "run_ccx", side_effect=run_ccx):
                    outcomes = tunnel.run(str(self.root / "runs"), "patched", threads=(1,))
                self.assertEqual([r.status for r in outcomes[1:]], [status] * 2)

    def test_completed_nonassociated_tunnel_requires_accurate_finite_fields(self):
        def run_ccx(binary, d, **kwargs):
            (Path(d)/"job.sta").write_text("1 1 1 3 1.0 1.0 0.01\n")
            return 1 if "psi30" in Path(d).parts else 0
        for errors, status in ((dict(R=.001, sr=.001, st=.007, u=.002), "pass"),
                               (dict(R=.001, sr=.001, st=.007, u=.02), "fail"),
                               (dict(R=.001, sr=.001, st=.007, u=np.nan), "fail")):
            with self.subTest(errors=errors):
                with patch.object(tunnel, "deck", return_value=[]), \
                     patch.object(tunnel, "run_ccx", side_effect=run_ccx), \
                     patch.object(tunnel, "closed_form_errors", return_value=errors):
                    outcomes = tunnel.run(str(self.root/"runs"), "patched", threads=(1,))
                self.assertEqual([r.status for r in outcomes[1:]], [status]*2)

    def test_tunnel_zero_exit_without_valid_fields_is_a_failure(self):
        def run_ccx(binary, d, **kwargs):
            (Path(d)/'job.sta').write_text('1 1 1 3 1.0 1.0 0.01\n')
            (Path(d)/'job.frd').write_text('corrupt or incomplete output\n')
            return 0
        with patch.object(tunnel, 'deck', return_value=[]), \
             patch.object(tunnel, 'run_ccx', side_effect=run_ccx):
            outcomes = tunnel.run(str(self.root/'runs'), 'patched')
        self.assertEqual([r.status for r in outcomes], ['fail']*5)

    def test_thread_peer_must_finish_even_with_matching_fields(self):
        def run_ccx(binary, d, **kwargs):
            time = .9 if 'patched_t4' in Path(d).parts else 1.
            (Path(d)/'job.sta').write_text(f'1 1 1 3 {time} {time} 0.01\n')
            return 0
        with patch.object(tunnel, 'deck', return_value=[]), \
             patch.object(tunnel, 'run_ccx', side_effect=run_ccx), \
             patch.object(tunnel, 'closed_form_errors', return_value=dict(R=0., sr=0., st=0., u=0.)), \
             patch.object(tunnel.frd_binary, 'compare', return_value=dict(passed=True, double_relative_errors={})):
            outcomes = tunnel.run(str(self.root/'runs'), 'patched')
        self.assertEqual([r.status for r in outcomes], ['pass', 'fail', 'pass', 'pass', 'pass'])


if __name__ == "__main__":
    unittest.main()
