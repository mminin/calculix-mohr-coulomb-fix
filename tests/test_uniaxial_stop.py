"""Scope the singular-matrix exception to a fully checked known null mode."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
import uniaxial


def output(directory, count=6):
    reference = uniaxial.closed_form()
    lines, sta = [], []
    for i in range(count):
        time = (i+1)/uniaxial.NINC
        lines += [f" stresses (elem, integ.pnt.) for set EALL and time {time:.8f}"]
        lines += [f"1 {gp} "+" ".join(f"{x:.12e}" for x in reference[i]) for gp in range(1, 9)]
        lines += [f" equivalent plastic strain for set EALL and time {time:.8f}"]
        q = max(i+2-uniaxial.FIRST_YIELD, 0)*1.e-6
        lines += [f"1 {gp} {q:.12e}" for gp in range(1, 9)]
        sta.append(f"1 {i+1} 1 2 {time:.8f} {time:.8f} .05")
    (directory/"job.dat").write_text("\n".join(lines)+"\n")
    (directory/"job.sta").write_text("\n".join(sta)+"\n")
    (directory/"ccx.log").write_text("Factoring the system of equations\n")
    (directory/"spooles.out").write_text("\n matrix found to be singular\n")


class UniaxialStopTests(unittest.TestCase):
    def test_explicit_singular_stop_requires_complete_correct_yielded_fields(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            output(directory)
            self.assertTrue(uniaxial.expected_free_stop(directory, 255, 6))
            for case in ("early", "missing_diagnostic", "crash", "nonfinite_log", "missing_point", "wrong_point"):
                output(directory, 5 if case == "early" else 6)
                code, count = 255, 5 if case == "early" else 6
                if case == "missing_diagnostic": (directory/"spooles.out").write_text("unrelated error")
                elif case == "crash": code = -11
                elif case == "nonfinite_log": (directory/"ccx.log").write_text("largest residual force= NaN")
                elif case in ("missing_point", "wrong_point"):
                    lines = (directory/"job.dat").read_text().splitlines()
                    index = next(i for i, line in enumerate(lines) if line.startswith("1 8 ") and len(line.split()) == 8)
                    if case == "missing_point": del lines[index]
                    else: lines[index] = "1 8 10. 0. 0. 0. 0. 0."
                    (directory/"job.dat").write_text("\n".join(lines)+"\n")
                with self.subTest(case=case):
                    self.assertFalse(uniaxial.expected_free_stop(directory, code, count))


if __name__ == "__main__":
    unittest.main()
