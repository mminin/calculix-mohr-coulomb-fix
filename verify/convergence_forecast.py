"""Replay convergence states through the actual native checkconvergence.c.

Builds that function with the source tree's own header and control defaults.
Only the rejected-increment output writer is stubbed; unexpected calls abort.
These are native convergence-decision tests, not finite-element solve acceptance.

python3 verify/convergence_forecast.py PATCHED/src --reference-source BEFORE/src
Use --include when the candidate directory contains only checkconvergence.c.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


SCENARIOS = (
    "recorded force criterion satisfied, small residual rise, correction pending",
    "unresolved force channel still predicts a cutback",
    "late relaxed force criterion already satisfied",
    "iteration budget still forces a cutback",
    "converged thermal residual with temperature correction pending",
    "coupled unresolved thermal channel still predicts a cutback",
    "zero residual does not enter logarithmic prediction",
)


def harness(source, includes):
    signature = re.search(r"void checkconvergence\((.*?)\) \{", source, re.S)
    if signature is None:
        raise ValueError("unsupported native function signature")
    declarations, arguments = [], []
    for item in signature.group(1).split(","):
        match = re.fullmatch(r"\s*(double|char|ITG)\s*\*\s*(\w+)\s*", item)
        if match is None:
            raise ValueError(f"unsupported native argument: {item}")
        kind, name = match.groups()
        declarations.append(f"  {kind} {name}[256]={{0}};")
        arguments.append(name)
    defaults = (includes/"controlss.f").read_text().split(
        "if(textpart(i)(1:5).eq.'RESET') then")[1].split("!")[0]
    assignments = re.findall(r"ctrl\((\d+)\)=([\d.]+d[+\-]?\d+)", defaults)
    if len(assignments) < 30:
        raise ValueError("missing native control defaults")
    declarations.extend(f"  ctrl[{int(i)-1}]={float(v.replace('d','e'))!r};" for i,v in assignments)
    # The force ratio/correction ratio in case 0 are from the first failed
    # W1000_D100_k033_eps5e-5_f1e-6 cohort attempt: iteration 11, attempt 6.
    initialize = """
  mi[1]=3;nmethod[0]=1;iit[0]=11;iinc[0]=1;istep[0]=2;
  qa[0]=qa[1]=qam[0]=qam[1]=1.;qa[2]=-1.;
  ram[0]=6.292e-5;ram1[0]=5.86e-5;ram2[0]=5.e-5;
  cam[0]=.06783;uam[0]=uam[1]=1.;deltmx[0]=1.e30;
  dtime[0]=dtheta[0]=dthetaref[0]=.0003125;tper[0]=1.;
  tmax[0]=.05;tmin[0]=1.e-6;ttime[0]=1.;sizemaxinc[0]=1.;
  int scenario=argc>1?atoi(argv[1]):0;
  if(scenario==1){ram[0]=.1;ram1[0]=.1001;ram2[0]=.1;}
  if(scenario==2){ram[0]=.01;ram1[0]=.01001;ram2[0]=.01;}
  if(scenario==3){iit[0]=16;}
  if(scenario==4){ithermal[0]=2;ram[1]=ram[0];ram1[1]=ram1[0];ram2[1]=ram2[0];cam[1]=cam[0];ntg[0]=1;}
  if(scenario==5){ithermal[0]=3;ram[1]=.1;ram1[1]=.1001;ram2[1]=.1;cam[1]=.1;}
  if(scenario==6){ram[0]=0.;ram1[0]=0.;ram2[0]=0.;ntg[0]=1;}
"""
    return ("#include <stdio.h>\n#include <stdlib.h>\n#include \"CalculiX.h\"\n"
            "extern int rejected_writes;\nint main(int argc,char **argv){\n"+
            "\n".join(declarations)+initialize+"\n  checkconvergence("+
            ",".join(arguments)+");\n  printf(\"RESULT %d %d %d %.17g %d\\n\","
            "(int)iit[0],(int)icutb[0],(int)icntrl[0],dtheta[0],rejected_writes);\n"
            "  return 0;\n}\n")


STUBS = """#include <stdlib.h>
int rejected_writes=0;
/* Globals of 0031/0033 (results.c, nonlingeo.c); -1 is their inactive value, so the stock force criterion is replayed. */
double mc_local_ratio=-1.,mc_overstress=-1.;
void writestadiv_(){++rejected_writes;}
void checkimpacts_(){abort();} void frd(){abort();}
void identamta_(){abort();} void storeresidual_(){abort();}
void writesta_(){abort();} void stop_(){abort();}
void materialramping_(){abort();} void strcpy1(){abort();}
void *u_calloc(size_t n,size_t s,const char *f,const int l,const char *v){abort();}
"""


def run(source_directory, includes=None, sanitize=False):
    directory = Path(source_directory).resolve()
    includes = Path(includes).resolve() if includes else directory
    source = directory/"checkconvergence.c"
    with tempfile.TemporaryDirectory(prefix="ccx-forecast-") as temporary:
        work = Path(temporary)
        (work/"harness.c").write_text(harness(source.read_text(), includes))
        (work/"stubs.c").write_text(STUBS)
        command = [os.environ.get("CC", "cc"), "-std=gnu99", "-O2", "-DARCH=Linux",
                   "-I", str(includes), str(source), str(work/"harness.c"),
                   str(work/"stubs.c"), "-lm", "-o", str(work/"replay")]
        if sanitize:
            command.extend(["-fsanitize=address,undefined,float-cast-overflow",
                            "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"])
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
        results = []
        for case, description in enumerate(SCENARIOS):
            result = subprocess.run([str(work/"replay"), str(case)], check=True,
                                    capture_output=True, text=True, timeout=10)
            lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
            if len(lines) != 1:
                raise ValueError("missing native replay result")
            values = list(map(float, lines[0].split()[1:]))
            results.append(dict(scenario=description, values=values, native_log=result.stdout))
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                sanitized=sanitize, scenarios=results)


def verify(candidate, reference=None):
    for case, item in enumerate(candidate["scenarios"]):
        values = item["values"]
        if case in (0, 2, 4, 6):
            expected = [12., 0., 0., .0003125, 0.]
        else:
            expected = [16. if case == 3 else 11., 1., 1., .00015625, 1.]
        if values != expected:
            raise ValueError(f"native decision failed for {item['scenario']}: {values}")
        if reference:
            old = reference["scenarios"][case]["values"]
            if case in (0, 2, 4) and old != [11., 1., 1., .00015625, 1.]:
                raise ValueError("reference did not reproduce the premature cutback")
            if case in (1, 3, 5) and old != values:
                raise ValueError("unresolved-channel or iteration-limit control changed")
    return dict(passed=True, native_decisions=7, failing_reference_controls=3 if reference else 0,
                candidate=candidate, reference=reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--include", type=Path)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    candidate = run(args.source, args.include, args.sanitize)
    # The old zero-residual prediction can cast a nonfinite logarithm to ITG.
    # Sanitize the fixed candidate; keep the reproducing reference unsanitized.
    reference = run(args.reference_source) if args.reference_source else None
    result = verify(candidate, reference)
    text = json.dumps(result, indent=2)+"\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
