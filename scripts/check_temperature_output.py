"""Validate the specific upstream output changes caused by patch 0018.

These examples use C3D20 temperatures and temperature-dependent properties.
They must still pass the pinned upstream numerical reference checker. All
other non-Mohr outputs remain subject to the bitwise comparison in test.sh.
"""
import argparse
from pathlib import Path
import re
import subprocess


EXPECTED = frozenset(("acou3.dat","acou4.dat","acou4.frd","acou5.frd","beam20t.dat",
                      "ring1.dat","segmenttemp.dat","segmentlintemp.frd","segmenttemp.frd",
                      "submodeltwobeam.frd","submodeltwobeamnlgeom.frd",
                      "thermomech.dat","thermomech.frd","thermomech2.dat"))
NONFINITE = re.compile(r"(?<![A-Za-z])[-+]?(?:nan|inf(?:inity)?)(?![A-Za-z])",re.I)


def check(directory, filename):
    directory = Path(directory).resolve()
    if filename not in EXPECTED:
        raise ValueError("not an expected temperature-projection output change")
    job, extension = filename.rsplit(".",1)
    deck = (directory/(job+".inp")).read_text()
    if not re.search(r"^\*TEMPERATURE\b|^\*INITIAL CONDITIONS[^\n]*TYPE=TEMPERATURE",deck,re.M|re.I):
        raise ValueError("expected temperature definition is absent")
    output = directory/filename
    reference = directory/(filename+".ref")
    text, ref = output.read_text(), reference.read_text()
    if not text.strip() or not ref.strip() or len(text.splitlines()) != len(ref.splitlines()):
        raise ValueError("missing, empty or incomplete reference/output")
    if NONFINITE.search(text) or NONFINITE.search(ref):
        raise ValueError("nonfinite output/reference")
    if filename == "segmenttemp.frd":
        from check_modal_maxstress import check as modal_check
        return filename+": "+modal_check(output,reference)
    result = subprocess.run(["perl",str(directory/(extension+"check.pl")),job],
                            cwd=directory,capture_output=True,text=True,timeout=60)
    if result.returncode or result.stdout.strip() or result.stderr.strip():
        raise ValueError("upstream numerical reference check failed: "+result.stdout+result.stderr)
    return filename+": expected temperature correction passes upstream numerical reference"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("filename")
    args = parser.parse_args()
    try:
        print(check(args.directory,args.filename))
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        parser.exit(1,"FAILED: "+str(error)+"\n")
