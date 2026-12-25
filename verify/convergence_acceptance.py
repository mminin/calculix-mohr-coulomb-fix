"""Replay case A's last accepted Riks convergence decision through native C.

Uses the recorded scalar history of increment 14, iteration 10. The first
control retains defaults; the second changes only the correction tolerance
from .01 to .0001; the third has a correction within that stricter tolerance.
This checks a convergence decision, not equilibrium or continuation of a mesh.

python3 verify/convergence_acceptance.py PATCHED/src --output REPORT.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from convergence_forecast import harness, STUBS


def run(source):
    source = Path(source).resolve()
    native = source/'checkconvergence.c'
    code = harness(native.read_text(), source)
    code = code.replace('extern int rejected_writes;', 'extern int rejected_writes,accepted_writes;')
    initialize = '''
  iit[0]=10;iinc[0]=14;istep[0]=3;ithermal[0]=1;
  qam[0]=24057076146.906616;qa[0]=24052514669.198238;qa[2]=-1.;
  ram[0]=217287.532118;ram1[0]=739727.080004;ram2[0]=42253994.643563;
  cam[0]=3.504402e-5;uam[0]=.001263149;
  tper[0]=353.285;ttime[0]=2.;theta[0]=3.6609158125/353.285;
  dtime[0]=.0220803125;dtheta[0]=dthetaref[0]=.0000625;
  tmin[0]=1e-6;tmax[0]=.001;sizemaxinc[0]=.001;
  if(scenario==1)ctrl[19]=.0001;
  if(scenario==2){ctrl[19]=.0001;cam[0]=.5*ctrl[19]*uam[0];}
'''
    code = code.replace('\n  checkconvergence(', initialize+'\n  checkconvergence(')
    code = code.replace('  return 0;', '  printf("ACCEPTED %d\\n",accepted_writes);\n  return 0;')
    stubs = STUBS.replace('int rejected_writes=0;', 'int rejected_writes=0,accepted_writes=0;')
    stubs = stubs.replace('void writesta_(){abort();}', 'void writesta_(){++accepted_writes;}')
    descriptions = ('recorded state, default tolerances',
                    'same state, correction tolerance 1e-4',
                    'correction within the stricter tolerance')
    with tempfile.TemporaryDirectory(prefix='ccx-acceptance-') as temporary:
        work = Path(temporary)
        (work/'harness.c').write_text(code); (work/'stubs.c').write_text(stubs)
        subprocess.run([os.environ.get('CC', 'cc'), '-O2', '-DARCH=Linux', '-I', str(source),
                        str(native), str(work/'harness.c'), str(work/'stubs.c'), '-lm',
                        '-o', str(work/'replay')], check=True, capture_output=True)
        results = []
        for scenario, description in enumerate(descriptions):
            result = subprocess.run([str(work/'replay'), str(scenario)], check=True,
                                    text=True, capture_output=True)
            accepted = [line for line in result.stdout.splitlines() if line.startswith('ACCEPTED ')]
            if accepted != ['ACCEPTED '+str(int(scenario != 1))]:
                raise ValueError(f'unexpected native acceptance: {result.stdout}')
            results.append(dict(scenario=description, accepted=scenario != 1, native_log=result.stdout))
    return dict(passed=True, scope=__doc__.split('\n\n')[1],
                source_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                raw_correction_ratio=3.504402e-5/.001263149,
                residual_ratio_estimated_correction=3.504402e-5/.001263149*217287.532118/739727.080004,
                scenarios=results,
                interpretation='Defaults accept this state via the residual-ratio correction estimate. '
                               'A stricter correction tolerance rejects it. This does not establish that '
                               'stricter tolerances solve the excavation or that the existing tolerance is a code defect.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
