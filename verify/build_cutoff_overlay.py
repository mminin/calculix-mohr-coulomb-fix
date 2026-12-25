"""Build the pinned external LLT cutoff overlay without modifying the core build.

python3 verify/build_cutoff_overlay.py TARGET PATCHED_SRC OUTPUT EXTERNAL_PATCH \
    --spooles /path/to/spooles.a [--fc gfortran] [--libs '...']

EXTERNAL_PATCH is issue 027's 0010-llt-tension-cutoff-softening.patch in the
excavation-study repository. Its algorithm remains owned
by that project. This script adapts only master's unpacked-tangent variable name.
The overlay is an optional acceptance-test dependency, not a core patch.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


OVERLAY_SHA256 = "1572bd39176277dc8e8e66793c7d8574c2538b718152897e3a45f8dda78c9d9f"
BASE_SHA256 = {
    "master": ("9fc07d050f3118d19971998d6e05d8fc7c8f8ecda4e5023deb72e89f109eead0",
               "5950345e97ef2c63d05d8422d186e746c0a15984e20f3f475c94167f4a172b35"),
    "2.21": ("eb7d59235ab2c6a29c606364e46226f9e384ec43f12a92abd5368ea5aeee6928",
             "72e2d2627946bb5b0fb393bb00624cb83b3abd79fd0587ec2cd11115e183213e"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=BASE_SHA256)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--spooles", required=True, type=Path)
    parser.add_argument("--fc", default=os.environ.get("FC", "gfortran"))
    parser.add_argument("--libs", default="-larpack -llapack -lblas -lpthread -lm -lc")
    parser.add_argument("--point-library", action="store_true",
                        help="also build point.so for independent tangent checks")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    original = source / "mohrcoulomb.f"
    if sha(original) not in BASE_SHA256[args.target]:
        parser.error("unsupported base mohrcoulomb.f; use the qualified core patch chain")
    if sha(args.overlay) != OVERLAY_SHA256:
        parser.error("external overlay does not match the pinned acceptance dependency")
    if output == source or output == source.parent:
        parser.error("choose a separate output directory")
    destination = output / "src"
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(original, destination / "mohrcoulomb.f")
    patch = args.overlay.read_text()
    if args.target == "master":
        # Change added lines only. Existing master code and its eigensolver stay.
        patch = "\n".join(line.replace("stiff(", "dsde(") if line.startswith("+") else line
                          for line in patch.splitlines()) + "\n"
    adapted = output / "overlay.patch"
    adapted.write_text(patch)
    compiler = shlex.split(args.fc)
    executable = "CalculiX" if args.target == "master" else "ccx_2.21"
    archive, entry = source / (executable + ".a"), source / (executable + ".o")
    obj, binary = output / "mohrcoulomb.o", output / "ccx-cutoff"
    compile_command = compiler + ["-O2", "-fallow-argument-mismatch", "-cpp", "-fopenmp",
                                  "-c", str(destination / "mohrcoulomb.f"), "-o", str(obj)]
    link_command = compiler + ["-O2", "-fopenmp", "-o", str(binary), str(obj), str(entry),
                               str(archive), str(args.spooles.resolve())] + shlex.split(args.libs)
    with (output / "build.log").open("w") as log, adapted.open() as patch_input:
        try:
            subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-d", str(output)],
                           stdin=patch_input, stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run(compile_command, stdout=log, stderr=subprocess.STDOUT, check=True)
            # Defining both material entry points here prevents the original
            # archive member from being pulled; the core archive is unchanged.
            subprocess.run(link_command, stdout=log, stderr=subprocess.STDOUT, check=True)
            if args.point_library:
                eigen = "eigsymd.f" if args.target == "master" else "rs.f"
                point_command = compiler + ["-O2", "-shared", "-fPIC", "-fopenmp", "-o",
                                            str(output / "point.so"), str(destination / "mohrcoulomb.f"),
                                            str(source / "ident.f"), str(source / eigen)] + shlex.split(args.libs)
                subprocess.run(point_command, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"overlay build failed ({error.returncode}); see {output / 'build.log'}") from error
    manifest = dict(target=args.target, external_patch_sha256=sha(args.overlay),
                    base_material_sha256=sha(original), overlay_material_sha256=sha(destination / "mohrcoulomb.f"),
                    core_archive_sha256=sha(archive), binary_sha256=sha(binary),
                    compile_command=compile_command, link_command=link_command)
    if args.point_library:
        manifest.update(point_library_sha256=sha(output / "point.so"), point_command=point_command)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(binary)


if __name__ == "__main__":
    main()
