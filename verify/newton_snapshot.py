"""Build a separate CalculiX 2.21 binary that records a Newton stall.

Requires a built, patched source tree. Replaces only nonlingeo.o in a COPY
of its archive; neither the source tree nor the installed solver is modified.
Set CCX_DIAG_DIR to an existing, empty directory when running the result.
The chosen iterations export raw native arrays and stop with
exit 86 after the last capture. This is a diagnostic, never solve acceptance.
Load-control captures also save vini.bin (displacement accepted at the start of the increment;
vold holds the predicted iterate). Use --mode riks for the bordered continuation solve. Thermal solves are outside
these hooks. Riks captures also save the reference load and factor changes.
--continue-after-capture retains the original solver termination; Riks failures
print their actual arc-rejection branch while CCX_DIAG_DIR is set.

python3 verify/newton_snapshot.py SOURCE OUTPUT --spooles SPOOLES \
    --step 2 --increment 34 --attempt 1 --first 3 --last 5
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


def instrument(text, mode='load'):
    old = """            }else{
\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);
            }"""
    new = """            }else{
              MDDim md={*istep,iinc,iit,icutb,*nk,*ne,*nkon,mt,mi[0],*nstate_,
                *nmat,*ncmat_,*ntmat_,*npmat_,mi[2],neq[0],nzs[0],nzs[1],nzs[2],*iprestr,nasym,time,theta,dtheta};
              md_before(&md,ad,au,jq,irow,b,co,kon,ipkon,lakon,nactdof,
                ielmat,elcon,nelcon,plicon,nplicon,prestr,xstateini,xstate,sti,xstiff,vold);
              if(md_active) md_write("vini.bin",vini,mt**nk,sizeof(double));
\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);
              md_after(b);
            }"""
    if mode == 'riks':
        old = """              riks_displacement(&riks,vold,vini,nactdofinv,mt);
              {
                double rhs_factor,direction_factor;
                if(riks_bordered_solve(&riks,ad,au,icol,irow,nzs[0],nzs[2],nasym,
                                       b,&rhs_factor,&direction_factor))
                  riks_dlambda=riks_correct_factors(&riks,b,rhs_factor,direction_factor);
                else riks_dlambda=0.;
              }"""
        new = """              riks_displacement(&riks,vold,vini,nactdofinv,mt);
              {
                MDDim md={*istep,iinc,iit,icutb,*nk,*ne,*nkon,mt,mi[0],*nstate_,
                  *nmat,*ncmat_,*ntmat_,*npmat_,mi[2],neq[0],nzs[0],nzs[1],nzs[2],*iprestr,nasym,time,theta,dtheta};
                double md_factors[3]={riks.factor,0.,0.};
                md_before(&md,ad,au,jq,irow,b,co,kon,ipkon,lakon,nactdof,
                  ielmat,elcon,nelcon,plicon,nplicon,prestr,xstateini,xstate,sti,xstiff,vold);
                if(md_active){
                  md_write("riks_reference.bin",riks.reference,riks.n,sizeof(double));
                  md_write("riks_increment.bin",riks.increment,riks.n,sizeof(double));
                  md_write("riks_previous.bin",riks.previous,riks.n,sizeof(double));
                  md_write("riks_weight.bin",riks.weight,riks.n,sizeof(double));
                }
                double rhs_factor,direction_factor;
                if(riks_bordered_solve(&riks,ad,au,icol,irow,nzs[0],nzs[2],nasym,
                                       b,&rhs_factor,&direction_factor))
                  riks_dlambda=riks_correct_factors(&riks,b,rhs_factor,direction_factor);
                else riks_dlambda=0.;
                if(md_active){
                  md_factors[1]=riks.factor;md_factors[2]=riks_dlambda;
                  md_write("riks_factors.bin",md_factors,3,sizeof(double));
                  md_write("riks_failed.bin",&riks.failed,1,sizeof(ITG));
                }
                md_after(b);
              }"""
    elif mode != 'load':
        raise ValueError('unsupported capture mode')
    include = '#include "CalculiX.h"'
    if text.count(old) != 1 or text.count(include) != 1:
        raise ValueError(f"expected exactly one supported 2.21 {mode} hook")
    return text.replace(include, include+'\n#include "newton_snapshot.h"').replace(old, new)


def instrument_riks_header(text):
    """Report the original failure branch, without changing its decision."""
    conditions = [
        ('!isfinite(rhs_factor)||!isfinite(direction_factor)', 'nonfinite bordered factors'),
        ('!isfinite(norm2)||norm2<=0.', 'zero or nonfinite reference direction'),
        ('!isfinite(disc)||disc< -roundoff', 'no real arc intersection'),
        ('!isfinite(angle1)||!isfinite(angle2)||fmaxl(angle1,angle2)<=0.', 'no forward arc intersection'),
        ('!isfinite(dlambda)||!isfinite((double)updated_factor)||!isfinite(stiffness)', 'nonfinite corrected factor or stiffness'),
    ]
    for condition, reason in conditions:
        old = f'if({condition}) goto failed;'
        if text.count(old) != 1:
            raise ValueError(f'unsupported Riks failure branch: {reason}')
        details = '"'+reason+'\\n"'
        arguments = ''
        if reason == 'no real arc intersection':
            details = '"no real arc intersection: arc_squared %.21Lg transverse_squared %.21Lg discriminant %.21Lg roundoff %.21Lg\\n"'
            arguments = ',(long double)r->arc*r->arc,transverse2,disc,roundoff'
        new = f'''if({condition}){{
    if(getenv("CCX_DIAG_DIR")){{
      char message[512];snprintf(message,sizeof(message),{details}{arguments});
      if(md_active)md_write("riks_failure.txt",message,strlen(message),1);
      printf(" RIKS diagnostic: %s",message);fflush(stdout);
    }}
    goto failed;
  }}'''
        text = text.replace(old, new)
    return text


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_riks_geometry(output, selectors):
    """Exercise the diagnostic header against the six existing native arc tests."""
    original = Path(__file__).with_name('riks_roots.c')
    probe = original.read_text()
    old = '''  r.factor=0.;r.failed=0.;r.predictor_set=0;
  correction[0]=1.e8;correction[1]=.0006;'''
    new = '''  r.factor=0.;r.failed=0.;r.predictor_set=0;
  md_active=1;snprintf(md_directory,sizeof(md_directory),"%s",getenv("CCX_DIAG_DIR"));
  correction[0]=1.e8;correction[1]=.0006;'''
    if probe.count(old) != 1:
        raise ValueError('unexpected arc geometry fixture')
    probe = probe.replace(old, new).replace('  /* Rotate the near-parallel geometry',
                                            '  md_active=0;\n  /* Rotate the near-parallel geometry')
    (output/'roots-diagnostic.c').write_text(probe)
    shim = output/'roots-shim.h'
    shim.write_text('#include <stdio.h>\n#include <stdlib.h>\n#define ITG int\n#include "newton_snapshot.h"\n')
    command = shlex.split(os.environ.get('CC', 'cc'))+[
        '-O2', '-I', str(output), '-include', str(shim),
        *[f'-DMD_{key}={value}' for key, value in selectors.items()],
        str(output/'roots-diagnostic.c'), '-lm', '-o', str(output/'roots-diagnostic')]
    subprocess.run(command, check=True)
    directory = output/'geometry-control'; directory.mkdir()
    env = dict(os.environ, CCX_DIAG_DIR=str(directory))
    result = subprocess.run([str(output/'roots-diagnostic')], env=env, check=True,
                            text=True, capture_output=True)
    message = (directory/'riks_failure.txt').read_text()
    if not message.startswith('no real arc intersection:'):
        raise ValueError('wrong diagnostic rejection for the known negative discriminant')
    floor = Path(__file__).with_name('riks_residual_floor.c')
    floor_command = command[:-4]+[str(floor), '-lm', '-o', str(output/'residual-floor')]
    # Keep compiler/include/selector flags, replacing only the final source/link arguments.
    subprocess.run(floor_command, check=True)
    floor_result = subprocess.run([str(output/'residual-floor')], env=env, check=True,
                                  text=True, capture_output=True)
    return dict(native_arc_geometry_checks=6, exit=result.returncode,
                stdout=result.stdout, diagnostic_message=message,
                fixture_sha256=digest(original), probe_sha256=digest(output/'roots-diagnostic.c'),
                residual_floor_controls=4, residual_floor_stdout=floor_result.stdout,
                residual_floor_source_sha256=digest(floor))


def build(args):
    if min(args.step, args.increment, args.attempt, args.first) < 1 or args.last < args.first:
        raise ValueError("positive step/increment/attempt/iteration range required")
    source, output, spooles = (p.resolve() for p in (args.source, args.output, args.spooles))
    archive, main = source/'ccx_2.21.a', source/'ccx_2.21.o'
    header = Path(__file__).with_suffix('.h')
    generated = instrument((source/'nonlingeo.c').read_text(), args.mode)
    for p in (archive, main, header, spooles/'spooles.a'):
        if not p.is_file():
            raise ValueError(f"missing build prerequisite: {p}")
    # Keep experiments separate and refuse to overwrite previous captures/builds.
    output.mkdir(parents=True, exist_ok=False)
    (output/'nonlingeo.c').write_text(generated)
    shutil.copyfile(header, output/header.name)
    riks_header = None
    if args.mode == 'riks':
        riks_header = instrument_riks_header((source/'riks.h').read_text())
        (output/'riks.h').write_text(riks_header)
    selectors = dict(STEP=args.step, INCREMENT=args.increment, ATTEMPT=args.attempt,
                     FIRST=args.first, LAST=args.last)
    command = shlex.split(os.environ.get('CC', 'cc'))+[
        '-O2', '-DARCH=Linux', '-DSPOOLES', '-DARPACK', '-DMATRIXSTORAGE', '-DNETWORKOUT',
        '-DMD_STOP='+str(int(not args.continue_after_capture)),
        *[f'-DMD_{key}={value}' for key, value in selectors.items()],
        '-I', str(source), '-I', str(spooles), '-c', str(output/'nonlingeo.c'),
        '-o', str(output/'nonlingeo.o')]
    subprocess.run(command, check=True)
    shutil.copyfile(archive, output/archive.name)
    subprocess.run(['ar', 'r', str(output/archive.name), str(output/'nonlingeo.o')], check=True)
    link = shlex.split(os.environ.get('FC', 'gfortran'))+[
        '-O2', '-o', str(output/'ccx-snapshot'), str(main), str(output/archive.name),
        str(spooles/'spooles.a'), *shlex.split(args.libraries),
        '-lpthread', '-lm', '-lc', '-fopenmp']
    subprocess.run(link, check=True)
    report = dict(mode=args.mode, selectors=selectors, stop_after_capture=not args.continue_after_capture,
                  binary_sha256=digest(output/'ccx-snapshot'),
                  original_driver_sha256=digest(source/'nonlingeo.c'),
                  original_archive_sha256=digest(archive), main_sha256=digest(main),
                  driver_sha256=digest(output/'nonlingeo.c'), header_sha256=digest(header),
                  compile_command=command, link_command=link,
                  scope=('Read-only snapshots; original solver termination retained.' if args.continue_after_capture
                         else 'Read-only snapshots; intentional exit 86 is not acceptance.'))
    if riks_header is not None:
        report['original_riks_header_sha256'] = digest(source/'riks.h')
        report['diagnostic_riks_header_sha256'] = digest(output/'riks.h')
        report['native_geometry_control'] = check_riks_geometry(output, selectors)
    (output/'build.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--spooles', type=Path, required=True)
    parser.add_argument('--mode', choices=('load', 'riks'), default='load')
    parser.add_argument('--continue-after-capture', action='store_true',
                        help='keep the original solver running after exporting selected states')
    for name in ('step', 'increment', 'attempt', 'first', 'last'):
        parser.add_argument('--'+name, type=int, required=True)
    parser.add_argument('--libraries', default='-larpack -llapack -lblas')
    print(json.dumps(build(parser.parse_args()), indent=2))
