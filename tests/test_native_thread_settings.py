"""Requested MT settings must survive native system caps and be observed in logs."""
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('thread_check',ROOT/'verify/issue029/check_tunnel_threads.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)


class NativeThreadSettingsTests(unittest.TestCase):
    def test_system_cap_cannot_silently_force_serial_factorization(self):
        for assembly,solver in ((1,4),(4,1),(16,4)):
            with self.subTest(assembly=assembly,solver=solver):
                env=check.thread_environment(assembly,solver)
                self.assertEqual(env['NUMBER_OF_CPUS'],str(max(assembly,solver)))
                self.assertEqual(env['CCX_NPROC_EQUATION_SOLVER'],str(solver))
                self.assertEqual(env['OMP_NUM_THREADS'],str(assembly))

    def test_serial_capped_or_missing_solver_log_is_rejected(self):
        for log in ('',' Using up to 1 cpu(s) for spooles.\n',' Using 1 cpu for spooles.\n',
                    ' Using up to 4 cpu(s) for spooles.\n Using up to 1 cpu(s) for spooles.\n'):
            with self.subTest(log=log),self.assertRaises(ValueError):check.observed_threads(log,4)

    def test_native_observation_handles_serial_and_mt_messages(self):
        result=check.observed_threads(' Using up to 4 cpu(s) for spooles.\n Using up to 1 cpu(s) for the stress calculation.\n',4)
        self.assertEqual(result,dict(solver=[4],stress_calculation=[1]))
        self.assertEqual(check.observed_threads(' Using 1 cpu for spooles.\n',1)['solver'],[1])


if __name__=='__main__':unittest.main()
