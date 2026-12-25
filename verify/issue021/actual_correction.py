#!/usr/bin/env python3
"""Generate and replay a private, opt-in actual-correction acceptance candidate.

Does not edit distributed patches or installed solvers. With the candidate in
a private build, CCX_REQUIRE_ACTUAL_CORRECTION=1 adds a mechanical correction
gate to static convergence. The existing force scale/tolerances are unchanged.
Thermal-only and dynamic analyses retain their native policy. This is a policy
experiment, not a qualified default or a claim to cure excavation convergence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convergence_forecast import harness, STUBS

ANCHOR = '/* reset kscale */'
GUARD = r'''    /* Issue 021 private opt-in actual-correction candidate. */
    {
        const char *actual=getenv("CCX_REQUIRE_ACTUAL_CORRECTION");
        if(actual&&actual[0]=='1'&&actual[1]=='\0'&&
           iconvergence==1&&*nmethod==1&&*ithermal!=2){
            double limit=c2[0]*uam[0];
            if(!(isfinite(cam[0])&&cam[0]>=0.&&
                 isfinite(uam[0])&&uam[0]>=0.&&
                 isfinite(c2[0])&&c2[0]>=0.&&isfinite(limit)&&
                 cam[0]<=limit)){
                iconvergence=0;
                printf(" actual-correction guard: rejected static acceptance; "
                       "correction %.17g limit %.17g\n",cam[0],limit);
            }
        }
    }

'''


def instrument(source):
    if source.count(ANCHOR) != 1 or 'CCX_REQUIRE_ACTUAL_CORRECTION' in source:
        raise ValueError('unsupported or already instrumented convergence source')
    position = source.rfind('\n', 0, source.index(ANCHOR))+1
    return source[:position]+GUARD+source[position:]


MC_SCOPE = r'''        /* Use the active native material code, never names or state counts.
           Ignore inactive/non-continuum elements and unused material cards. */
        ITG actual_mc=0,actual_element,actual_layer,actual_material;
        ITG actual_nodes,actual_corner,actual_node,actual_axis,actual_seen=0;
        ITG actual_geometry_supported=1;
        double actual_lo[3]={DBL_MAX,DBL_MAX,DBL_MAX};
        double actual_hi[3]={-DBL_MAX,-DBL_MAX,-DBL_MAX};
        double actual_scale=0.;
        if(actual&&actual[0]=='1'&&actual[1]=='\0'&&
           iconvergence==1&&*nmethod==1&&*ithermal!=2){
            if(mi[2]<=0||*ne<0||*nmat<0) actual_mc=-1;
            for(actual_element=0;actual_element<*ne&&actual_mc>=0;actual_element++){
                if(ipkon[actual_element]<0||lakon[8*actual_element]!='C') continue;
                ITG actual_element_mc=0;
                for(actual_layer=0;actual_layer<mi[2];actual_layer++){
                    actual_material=ielmat[mi[2]*actual_element+actual_layer];
                    if(actual_material==0) continue;
                    if(actual_material<0||actual_material>*nmat){actual_mc=-1;break;}
                    if(nelcon[2*(actual_material-1)]==-53) actual_mc=actual_element_mc=1;
                }
                if(!actual_element_mc||actual_mc<0) continue;
                /* Physical corner extent, excluding unused sparse node slots.
                   Unsupported element layouts retain the purely relative gate. */
                actual_nodes=0;
                if(lakon[8*actual_element+1]=='3'&&lakon[8*actual_element+2]=='D'){
                    char actual_kind=lakon[8*actual_element+3];
                    if(actual_kind=='2'&&lakon[8*actual_element+4]=='0') actual_nodes=8;
                    else if(actual_kind=='1'&&lakon[8*actual_element+4]=='5') actual_nodes=6;
                    else if(actual_kind=='1'&&lakon[8*actual_element+4]=='0') actual_nodes=4;
                    else if(actual_kind=='8') actual_nodes=8;
                    else if(actual_kind=='6') actual_nodes=6;
                    else if(actual_kind=='4') actual_nodes=4;
                }
                if(!actual_nodes) actual_geometry_supported=0;
                for(actual_corner=0;actual_corner<actual_nodes;actual_corner++){
                    actual_node=kon[ipkon[actual_element]+actual_corner]-1;
                    if(actual_node<0||actual_node>=*nk||mi[1]<3){actual_mc=-1;break;}
                    for(actual_axis=0;actual_axis<3;actual_axis++){
                        double actual_x=co[3*actual_node+actual_axis];
                        double actual_u=vold[(mi[1]+1)*actual_node+actual_axis+1];
                        if(!isfinite(actual_x)||!isfinite(actual_u)){actual_mc=-1;break;}
                        if(actual_x<actual_lo[actual_axis]) actual_lo[actual_axis]=actual_x;
                        if(actual_x>actual_hi[actual_axis]) actual_hi[actual_axis]=actual_x;
                        if(fabs(actual_u)>actual_scale) actual_scale=fabs(actual_u);
                    }
                    actual_seen=1;
                    if(actual_mc<0) break;
                }
            }
            if(actual_seen&&actual_mc>0){
                for(actual_axis=0;actual_axis<3;actual_axis++){
                    double actual_span=actual_hi[actual_axis]-actual_lo[actual_axis];
                    if(!isfinite(actual_span)){actual_mc=-1;break;}
                    if(actual_span>actual_scale) actual_scale=actual_span;
                }
            }
        }
'''


def instrument_scoped(source):
    """The strict policy is meaningful only in the requested MC model scope."""
    candidate = instrument(source)
    declaration = '        const char *actual=getenv("CCX_REQUIRE_ACTUAL_CORRECTION");\n'
    condition = '           iconvergence==1&&*nmethod==1&&*ithermal!=2){'
    if candidate.count(declaration) != 1 or candidate.count(condition) != 1:
        raise ValueError('unexpected actual-correction instrumentation')
    candidate = candidate.replace(condition, '           actual_mc!=0&&iconvergence==1&&*nmethod==1&&*ithermal!=2){', 1)
    candidate = candidate.replace(declaration, declaration+MC_SCOPE)
    candidate = '#include <float.h>\n'+candidate
    candidate = candidate.replace('            double limit=c2[0]*uam[0];', r'''            double limit=c2[0]*uam[0],actual_relative=limit;
            double actual_floor=0.,actual_force_floor=0.;
            /* A zero-increment hold must not chase arithmetic noise. Both
               correction and instantaneous force residual must be at round-off
               scale; no dimensioned absolute tolerance or history force scale. */
            if(actual_mc>0&&actual_seen&&actual_geometry_supported&&
               isfinite(qa[0])&&qa[0]>=0.&&
               isfinite(ram[0])&&ram[0]>=0.&&
               ram[0]<=64.*DBL_EPSILON*qa[0]){
                actual_floor=64.*DBL_EPSILON*actual_scale;
                actual_force_floor=64.*DBL_EPSILON*qa[0];
                if(isfinite(actual_floor)&&actual_floor>limit) limit=actual_floor;
            }''', 1)
    # Invalid active material identities cannot bypass a requested safeguard.
    candidate = candidate.replace('            if(!(isfinite(cam[0])',
                                  '            if(actual_mc<0||!(isfinite(cam[0])', 1)
    end = '                       "correction %.17g limit %.17g\\n",cam[0],limit);\n            }'
    if candidate.count(end) != 1:
        raise ValueError('unexpected correction diagnostic')
    return candidate.replace(end, end+r'''else if(cam[0]>actual_relative){
                printf(" actual-correction roundoff floor: step %ld inc %ld attempt %ld it %ld "
                       "correction %.17g relative_limit %.17g displacement_limit %.17g "
                       "force_residual %.17g instantaneous_force %.17g force_limit %.17g reference_length %.17g\n",
                       (long)*istep,(long)*iinc,(long)*icutb+1,(long)*iit,
                       cam[0],actual_relative,actual_floor,ram[0],qa[0],actual_force_floor,actual_scale);
            }''', 1)


def append_native_argument(text, argument):
    pattern = r'\bcheckconvergence\((.*?)\)'
    matches = list(re.finditer(pattern, text, re.S))
    if len(matches) != 1:
        raise ValueError('expected exactly one native convergence declaration/call')
    match = matches[0]
    return text[:match.end()-1]+','+argument+text[match.end()-1:]


def generate_scoped(source, output):
    """Generate a private source overlay, preserving the original tree.

    Master already passes nelcon. 2.21 needs it in the declaration and both
    callers, including electromagnetics, even though its non-MC policy stays
    unchanged. Recompile all overlay C files against the overlay header.
    """
    source, output = Path(source), Path(output)
    text = (source/'checkconvergence.c').read_text()
    signature = re.search(r'void checkconvergence\((.*?)\)\s*\{', text, re.S)
    if signature is None:
        raise ValueError('unsupported convergence signature')
    has_materials = bool(re.search(r'\bnelcon\b', signature[1]))
    files = {'checkconvergence.c': instrument_scoped(text)}
    if not has_materials:
        files['checkconvergence.c'] = append_native_argument(files['checkconvergence.c'], 'ITG *nelcon')
        for name, argument in (('CalculiX.h', 'ITG *nelcon'), ('nonlingeo.c', 'nelcon'),
                               ('electromagnetics.c', 'nelcon')):
            files[name] = append_native_argument((source/name).read_text(), argument)
    output.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        (output/name).write_text(contents)
    return dict(scope='Private active-MC-only static actual-correction overlay; not a distributed patch.',
                added_material_argument=not has_materials,
                files={name: hashlib.sha256(contents.encode()).hexdigest() for name, contents in files.items()})


SCENARIOS = (
    ('recorded case-A actual correction 5.91%, estimated .0918%', True, False, ''),
    ('small actual correction', True, True, 'cam[0]=.005*uam[0];'),
    ('tiny residual cannot bypass large actual correction', True, False, 'ram[0]=0.;'),
    ('small absolute correction cannot bypass relative criterion', True, False,
     'cam[0]=1e-10;uam[0]=1e-9;'),
    ('insignificant force cannot bypass large actual correction', True, False,
     'qa[0]=0.;ram[0]=.5*ctrl[23]*qam[0];'),
    ('thermal-only policy unchanged', True, True,
     'ithermal[0]=2;cam[1]=0.;ram[1]=0.;'),
    ('implicit dynamics policy unchanged', True, True, 'nmethod[0]=4;enetoll[0]=1.;'),
    ('force equilibrium still required', False, False,
     'cam[0]=.005*uam[0];ram[0]=.1*qam[0];ram1[0]=ram2[0]=.2*qam[0];'),
    ('coupled thermal/mechanical actual correction rejected', True, False,
     'ithermal[0]=3;ram[1]=cam[1]=0.;'),
    ('coupled small mechanical correction accepted', True, True,
     'ithermal[0]=3;ram[1]=cam[1]=0.;cam[0]=.005*uam[0];'),
    ('zero increment and correction accepted', True, True, 'cam[0]=uam[0]=0.;'),
)


def replay(source, output, sanitize=False):
    source = source.resolve(); original = source/'checkconvergence.c'
    candidate = instrument(original.read_text())
    code = harness(original.read_text(), source)
    code = code.replace('extern int rejected_writes;', 'extern int rejected_writes,accepted_writes;')
    initialize = '''
  iit[0]=6;iinc[0]=33;istep[0]=2;ithermal[0]=1;
  qa[0]=24050534164.823090;qam[0]=24053408233.678387;qa[2]=-1.;
  ram[0]=331284.185376;ram1[0]=36373418.196550;ram2[0]=21308702.696525;
  cam[0]=5.105185e-4;uam[0]=8.644393e-3;
  tper[0]=1.;ttime[0]=1.;theta[0]=.5663424;
  dtime[0]=dtheta[0]=dthetaref[0]=.0063352704;
  tmin[0]=1.e-6;tmax[0]=sizemaxinc[0]=.05;
'''
    for index, (_, _, _, setup) in enumerate(SCENARIOS):
        initialize += f'  if(scenario=={index}){{{setup}}}\n'
    before, call = code.split('\n  checkconvergence(', 1)
    before = before.split('  int scenario=')[0]+'  int scenario=argc>1?atoi(argv[1]):0;\n'
    code = before+initialize+'\n  checkconvergence('+call
    code = code.replace('  return 0;', '  printf("ACCEPTED %d\\n",accepted_writes);\n  return 0;')
    stubs = STUBS.replace('int rejected_writes=0;', 'int rejected_writes=0,accepted_writes=0;')
    stubs = stubs.replace('void writesta_(){abort();}', 'void writesta_(){++accepted_writes;}')
    report = dict(scope=__doc__, source_sha256=sha(original), candidate_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                  sanitized=sanitize, scenarios=[], passed=False)
    with tempfile.TemporaryDirectory(prefix='ccx-actual-correction-') as temporary:
        work = Path(temporary)
        (work/'candidate.c').write_text(candidate); (work/'harness.c').write_text(code); (work/'stubs.c').write_text(stubs)
        for name, native in (('original', original), ('candidate', work/'candidate.c')):
            cmd = [os.environ.get('CC', 'cc'), '-O2', '-DARCH=Linux', '-I', str(source),
                   str(native), str(work/'harness.c'), str(work/'stubs.c'), '-lm', '-o', str(work/name)]
            if sanitize:
                cmd += ['-fsanitize=address,undefined,float-cast-overflow', '-fno-sanitize-recover=all']
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
        for index, (label, expected_default, expected_strict, _) in enumerate(SCENARIOS):
            item = dict(scenario=label, decisions={}); report['scenarios'].append(item)
            for name, enabled, expected in (('original', False, expected_default),
                                             ('candidate', False, expected_default),
                                             ('candidate', True, expected_strict)):
                env = {k: v for k, v in os.environ.items() if k != 'CCX_REQUIRE_ACTUAL_CORRECTION'}
                if enabled: env['CCX_REQUIRE_ACTUAL_CORRECTION'] = '1'
                result = subprocess.run([str(work/name), str(index)], env=env, check=True, capture_output=True, text=True, timeout=10)
                accepted = [s for s in result.stdout.splitlines() if s.startswith('ACCEPTED ')]
                if accepted != [f'ACCEPTED {int(expected)}']:
                    raise ValueError(f'{label}, {name}, strict={enabled}: {result.stdout}')
                item['decisions'][name+('-enabled' if enabled else '-disabled')] = dict(accepted=expected, log=result.stdout)
            if item['decisions']['original-disabled']['log'] != item['decisions']['candidate-disabled']['log']:
                raise ValueError('disabled candidate changed native decisions or diagnostics')
    report['passed'] = True
    with output.open('x') as stream: stream.write(json.dumps(report, indent=2)+'\n')
    return report


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    generate = sub.add_parser('generate'); generate.add_argument('source', type=Path); generate.add_argument('output', type=Path)
    check = sub.add_parser('replay'); check.add_argument('source', type=Path); check.add_argument('output', type=Path)
    check.add_argument('--sanitize', action='store_true')
    scoped = sub.add_parser('generate-scoped')
    scoped.add_argument('source', type=Path); scoped.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.command == 'generate':
        with args.output.open('x') as stream: stream.write(instrument(args.source.read_text()))
    elif args.command == 'generate-scoped':
        print(json.dumps(generate_scoped(args.source, args.output), indent=2))
    else:
        replay(args.source, args.output, args.sanitize)
        print('11 native decisions pass for original, disabled and enabled candidates')
