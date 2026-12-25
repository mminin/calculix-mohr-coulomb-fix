"""Keep supporting refinement meshes while excluding standalone mesh-only jobs."""
from pathlib import Path
import re
import sys


def prepare(source, destination):
    text = Path(source).read_text()
    pattern = re.compile(r"(?m)^[ \t]*for[ \t]+([A-Za-z_][A-Za-z_0-9]*)[ \t]+in[ \t]+\*\.inp[ \t]*;[ \t]*do[ \t]*$")
    matches = list(pattern.finditer(text))
    excluded = Path("excluded-refinements.txt")
    if len(matches) > 1 or not matches and excluded.read_text().strip():
        raise ValueError("unsupported upstream input loop with refinement exclusions")

    def loop(match):
        variable = match.group(1)
        return match.group(0)+f'''
    exclude_status=0
    grep -Fxq -- "${{{variable}}}" excluded-refinements.txt || exclude_status=$?
    case "$exclude_status" in
        0) continue ;;
        1) ;;
        *) echo "FAILED: cannot read refinement exclusions"; exit 1 ;;
    esac'''

    text = pattern.sub(loop, text)
    text = text.replace("~/CalculiX/src/CalculiX", '"$CCX_CHECKED"')
    Path(destination).write_text(text)


if __name__ == "__main__":
    prepare(*sys.argv[1:])
