"""Modal phase ambiguity must not hide amplitude, frequency or record errors."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from check_modal_maxstress import check


def frame(sign=1.,factor=1.,frequency=1.,eigenvalue=4.):
    lines = ["geometry", "    1PSTEP 1 1 2", "    1PGM 1.",f"    1PGK {eigenvalue}",
             "    1PHID 2", "    1PMODE 1",f"  100CL 102 {frequency} 2 2 2MODAL 1",
             " -4  MSTRESS 7 1"]
    lines += [f" -5  {name} 1 4 0 0" for name in ("SXX","SYY","SZZ","SXY","SYZ","SZX","MAG")]
    for node,magnitude in ((1,3.),(2,4.)):
        values = [sign*factor*magnitude,sign*factor*2.,sign*factor,0.,0.,0.]
        lines += [" -1"+f"{node:10d}"+"".join(f"{v:12.5E}" for v in values),
                  " -2"+" "*10+f"{magnitude*factor:12.5E}"]
    return "\n".join(lines+[" -3"])+"\n"


class ModalMaxStressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.reference = self.directory/"reference.frd"
        self.output = self.directory/"output.frd"
        self.reference.write_text(frame())

    def test_half_cycle_sign_and_small_amplitude_changes_pass(self):
        self.output.write_text(frame(sign=-1.,factor=1.00002))
        self.assertIn("every nodal MAG",check(self.output,self.reference))

    def test_wrong_amplitude_frequency_and_eigenvalue_fail(self):
        for options in (dict(factor=1.01),dict(frequency=1.01),dict(eigenvalue=4.1)):
            self.output.write_text(frame(**options))
            with self.subTest(options=options),self.assertRaises(ValueError):
                check(self.output,self.reference)

    def test_tensor_and_peak_magnitude_must_agree(self):
        text = frame().replace(f"{3.:12.5E}\n",f"{6.:12.5E}\n")
        self.output.write_text(text)
        with self.assertRaisesRegex(ValueError,"inconsistent"):
            check(self.output,self.reference)

    def test_incomplete_duplicate_nonfinite_and_wrong_geometry_fail(self):
        original = frame()
        bad = [original.replace("geometry","other geometry"),
               original.replace(" -1         2"," -1         1"),
               original.replace(f"{3.:12.5E}\n","         NaN\n"),
               "\n".join(line for line in original.splitlines() if not line.startswith(" -2"))+"\n",
               original.replace(" -4  MSTRESS 7 1"," -4  STRESS 7 1"),
               original.rsplit(" -3",1)[0]]
        for text in bad:
            self.output.write_text(text)
            with self.subTest(text=text),self.assertRaises(ValueError):
                check(self.output,self.reference)


if __name__ == "__main__":
    unittest.main()
