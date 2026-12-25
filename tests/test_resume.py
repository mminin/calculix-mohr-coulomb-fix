"""Issue 028: rounded times, chained restarts, and retained checkpoint files."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('resume', ROOT/'verify/issue028/resume.py')
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)


def deck(periods, base=0):
    lines = [f'*RESTART, READ, STEP={base}'] if base else ['** model']
    for i, period in enumerate(periods):
        lines += [f'** part {i+1}', '*STEP', '*STATIC, RELAXATION',
                  f'0.001, {period}', '*RESTART, WRITE', '*END STEP']
    return '\n'.join(lines)+'\n'


def sta(step, time, attempt='1'):
    return f'{step} 1 {attempt} 2 0.100000E+01 {time} 0.100000E-02\n'


def checkpoint(steps, endian='<', width=4):
    def record(data):
        marker = struct.pack(endian+('i' if width == 4 else 'q'), len(data))
        return marker+data+marker
    return b''.join(record(b'Version 2.21'.ljust(80))+record(struct.pack(endian+'i', step))+
                    record(b'state fixture') for step in steps)


class ResumeTests(unittest.TestCase):
    def test_rounded_down_completed_period(self):
        step, out = resume.plan(deck(['.021366115689', '.05']), sta(1, '.213661E-01'))
        self.assertEqual(step, 1)
        self.assertTrue(out.startswith('*RESTART, READ, STEP=1\n** part 2\n'))
        self.assertEqual(out.count('*STEP\n'), 1)

    def test_chained_resume_uses_global_step_numbers(self):
        step, out = resume.plan(deck(['.05', '.05', '.05'], base=11),
                                sta(12, '.500000E-01')+sta(13, '.500000E-01'))
        self.assertEqual(step, 13)
        self.assertIn('** part 3', out)
        self.assertNotIn('** part 2', out)

    def test_failed_attempt_and_partial_step_do_not_complete(self):
        with self.assertRaisesRegex(ValueError, 'no newly completed'):
            resume.plan(deck(['.05', '.05']),
                        sta(1, '.500000E-01', '1U')+sta(1, '.499990E-01'))

    def test_complete_job_is_not_resumed(self):
        with self.assertRaisesRegex(ValueError, 'all steps'):
            resume.plan(deck(['.05']), sta(1, '.500000E-01'))

    def test_missing_restart_base_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'specify READ'):
            resume.plan('*RESTART, READ\n'+deck(['.05', '.05']), '')

    def test_nonstatic_step_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'static split'):
            resume.plan(deck(['.05']).replace('*STATIC', '*DYNAMIC'), '')

    def test_native_record_formats_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'job.rout'
            for endian in ('<', '>'):
                for width in (4, 8):
                    with self.subTest(endian=endian, width=width):
                        data = checkpoint([1, 3], endian, width)
                        path.write_bytes(data)
                        self.assertEqual(resume.checkpoint_steps(path), [1, 3])
                        path.write_bytes(data[:-1])
                        with self.assertRaisesRegex(ValueError, 'truncated'):
                            resume.checkpoint_steps(path)

    def test_wrapper_resolves_binary_before_chdir_and_preserves_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root/'run with spaces'
            run.mkdir()
            (run/'job.inp').write_text(deck(['.021366115689', '.05']))
            (run/'job.sta').write_text(sta(1, '.213661E-01'))
            (run/'job.rout').write_bytes(checkpoint([1]))
            solver = root/'fake solver'
            solver.write_text('#!/bin/sh\nprintf "%s" "$CCX_MC_TCUT_RATIO"\nexit 201\n')
            solver.chmod(0o755)
            command = ['sh', str(ROOT/'verify/issue028/resume.sh'), str(run), 'job', './fake solver']
            env = dict(os.environ, CCX_MC_TCUT_RATIO='0.28', GFORTRAN_UNBUFFERED_ALL='1')
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 201, result.stderr)
            receipt = json.loads((run/'job_r1.resume.json').read_text())
            self.assertEqual(receipt['state'], 'solver_failed')
            self.assertEqual(receipt['solver_exit'], 201)
            self.assertEqual(receipt['environment']['CCX_MC_TCUT_RATIO'], '0.28')
            self.assertEqual(receipt['environment']['GFORTRAN_UNBUFFERED_ALL'], '1')
            self.assertEqual((run/'job_r1.log').read_text(), '0.28')
            self.assertEqual((run/'job_r1.rin').read_bytes(), (run/'job.rout').read_bytes())
            before = {p.name: p.read_bytes() for p in run.iterdir()}
            result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn('destination already exists', result.stderr)
            self.assertEqual(before, {p.name: p.read_bytes() for p in run.iterdir()})

    def test_qualification_driver_log_does_not_reserve_the_solver_job(self):
        path = str(ROOT/'verify/issue028')
        sys.path.insert(0, path)
        try:
            import check_r160_restart as qualifier
        finally:
            sys.path.remove(path)
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run/'job.inp').write_text(deck(['.05', '.05']))
            (run/'job.sta').write_text(sta(1, '.500000E-01'))
            (run/'job.rout').write_bytes(checkpoint([1]))
            # The log is open before resume is invoked, exactly as in the
            # qualification controller that previously blocked every restart.
            with qualifier.driver_log(run, 'job_r1') as log:
                self.assertEqual(resume.run(run, 'job', '/bin/true'), 0)
                log.write('controller output\n')
            self.assertEqual((run/'driver-logs/job_r1.log').read_text(), 'controller output\n')
            self.assertEqual((run/'job_r1.rin').read_bytes(), (run/'job.rout').read_bytes())
            self.assertEqual(json.loads((run/'job_r1.resume.json').read_text())['solver_exit'], 0)

    def test_missing_selected_checkpoint_step_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'job.inp').write_text(deck(['.05', '.05', '.05']))
            (root/'job.sta').write_text(sta(2, '.500000E-01'))
            (root/'job.rout').write_bytes(checkpoint([1]))
            before = sorted(p.name for p in root.iterdir())
            with self.assertRaisesRegex(ValueError, 'does not contain completed step 2'):
                resume.run(root, 'job', '/bin/true')
            self.assertEqual(before, sorted(p.name for p in root.iterdir()))


if __name__ == '__main__':
    unittest.main()
