#!/usr/bin/env python3
"""Replay the recorded load-control increment 33 decision with diagnostic force scales.

Uses native checkconvergence.c. Changing the supplied fixed scale represents the
existing FIELD qau control, not a production-code change. Regional forces come
from the nearby captured failed increment 34/iteration 4, not increment 33.
The comparison is a sensitivity control, not a proposed tolerance or mesh solve.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from convergence_forecast import harness, STUBS


def run(source, force_audit):
    native = source/'checkconvergence.c'
    scales = json.loads(force_audit.read_text())
    global_xy = scales['regions']['all']['mean_absolute_xy_component']
    regional_xy = scales['regions']['region']['mean_absolute_xy_component']
    code = harness(native.read_text(), source)
    code = code.replace('extern int rejected_writes;', 'extern int rejected_writes,accepted_writes;')
    initialization = f'''
  iit[0]=6;iinc[0]=33;istep[0]=2;ithermal[0]=1;
  qa[0]=24050534164.823090;qam[0]=24053408233.678387;qa[2]=-1.;
  ram[0]=331284.185376;ram1[0]=36373418.196550;ram2[0]=21308702.696525;
  cam[0]=5.105185e-4;uam[0]=8.644393e-3;
  tper[0]=1.;ttime[0]=1.;theta[0]=.5663424;
  dtime[0]=dtheta[0]=dthetaref[0]=.0063352704;
  tmin[0]=1.e-6;tmax[0]=sizemaxinc[0]=.05;
  if(scenario==1) qam[0]=qa[0];
  if(scenario==2) qam[0]={global_xy!r};
  if(scenario>=3) qam[0]={regional_xy!r};
  if(scenario==4){{cam[0]=.005*uam[0];ram[0]=.001*qam[0];}}
'''
    code = code.replace('\n  checkconvergence(', initialization+'\n  checkconvergence(')
    code = code.replace('  return 0;', '  printf("ACCEPTED %d\\n",accepted_writes);\n  return 0;')
    stubs = STUBS.replace('int rejected_writes=0;', 'int rejected_writes=0,accepted_writes=0;')
    stubs = stubs.replace('void writesta_(){abort();}', 'void writesta_(){++accepted_writes;}')
    scenarios = [('recorded native history scale', True),
                 ('instantaneous native average, removing time-history difference', True),
                 ('diagnostic global XY element-force average', True),
                 ('diagnostic regional XY element-force average', False),
                 ('regional scale with small actual correction and force residual', True)]
    results = []
    with tempfile.TemporaryDirectory(prefix='ccx-force-scale-') as temporary:
        work=Path(temporary);(work/'harness.c').write_text(code);(work/'stubs.c').write_text(stubs)
        subprocess.run([os.environ.get('CC','cc'),'-O2','-DARCH=Linux','-I',str(source),
                        str(native),str(work/'harness.c'),str(work/'stubs.c'),'-lm','-o',str(work/'replay')],
                       check=True,capture_output=True)
        for number,(label,expected) in enumerate(scenarios):
            result=subprocess.run([str(work/'replay'),str(number)],check=True,text=True,capture_output=True)
            accepted=[line for line in result.stdout.splitlines() if line.startswith('ACCEPTED ')]
            if accepted!=['ACCEPTED '+str(int(expected))]:
                raise ValueError(f'unexpected native decision: {result.stdout}')
            results.append(dict(scenario=label,accepted=expected,native_log=result.stdout))
    return dict(scope=__doc__,source_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                force_audit_sha256=hashlib.sha256(force_audit.read_bytes()).hexdigest(),
                actual_correction_ratio=5.105185e-4/8.644393e-3,
                estimated_correction_ratio=5.105185e-4/8.644393e-3*331284.185376/21308702.696525,
                scales=dict(recorded_history=24053408233.678387,instantaneous=24050534164.823090,
                            global_xy=global_xy,region_xy=regional_xy),scenarios=results,passed=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('force_audit',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    result=run(args.source.resolve(),args.force_audit.resolve())
    with args.output.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
    print('Five native force-scale decisions passed')
