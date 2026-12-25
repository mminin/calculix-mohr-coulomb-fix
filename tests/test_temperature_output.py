"""Expected temperature changes must not conceal failed numerical references."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from check_temperature_output import check


class TemperatureOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        (self.directory/"acou3.inp").write_text("*INITIAL CONDITIONS,TYPE=TEMPERATURE\nNall,273.\n")
        (self.directory/"acou3.dat").write_text("1.00001\n")
        (self.directory/"acou3.dat.ref").write_text("1.0\n")
        # The real upstream checker also signals a numerical deviation by
        # printing a diagnostic while exiting zero. Preserve that interface.
        (self.directory/"datcheck.pl").write_text(
            'open(my $f,"<","$ARGV[0].dat") or die "missing data";\n'
            'my $x=<$f>; if(abs($x-1)>0.001){print "deviation in file $ARGV[0].dat\\n";}\n')

    def test_expected_change_must_pass_reference(self):
        self.assertIn("passes upstream",check(self.directory,"acou3.dat"))
        (self.directory/"acou3.dat").write_text("2.0\n")
        with self.assertRaisesRegex(ValueError,"numerical reference check failed"):
            check(self.directory,"acou3.dat")

    def test_unlisted_outputs_are_rejected(self):
        for name in ("elastic.dat","acou3.frd","../acou3.dat","acou3.dat.extra"):
            with self.subTest(name=name),self.assertRaisesRegex(ValueError,"not an expected"):
                check(self.directory,name)

    def test_reference_and_complete_finite_output_are_required(self):
        for content in ("","1.0\n2.0\n","NaN\n","-Infinity\n","1.0 Inf\n"):
            (self.directory/"acou3.dat").write_text(content)
            with self.subTest(content=content),self.assertRaises(ValueError):
                check(self.directory,"acou3.dat")
        (self.directory/"acou3.dat").write_text("1.0\n")
        (self.directory/"acou3.dat.ref").unlink()
        with self.assertRaises(OSError):
            check(self.directory,"acou3.dat")

    def test_checker_errors_and_missing_temperature_are_rejected(self):
        (self.directory/"datcheck.pl").write_text('die "checker failed";\n')
        with self.assertRaisesRegex(ValueError,"numerical reference check failed"):
            check(self.directory,"acou3.dat")
        (self.directory/"acou3.inp").write_text("*NODE\n1,0.,0.,0.\n")
        with self.assertRaisesRegex(ValueError,"temperature definition is absent"):
            check(self.directory,"acou3.dat")


if __name__ == "__main__":
    unittest.main()
