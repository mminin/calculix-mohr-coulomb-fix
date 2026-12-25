"""Generate an opt-in native residual-arc overlay from a hardened private source.

The runtime controller uses native material, force, assembly and SPOOLES calls.
Only supported small static perfect-plastic MC cases may activate it. This is
an experimental candidate also selected by scripts/build.sh --residual-arc.
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

SCOPE = r'''
    if(narc_requested()){
      ITG mf_any=0,mf_e,mf_j,mf_m,mf_rows,mf_np,mf_node,mf_axis,mf_nope;
      double mf_lo[3]={DBL_MAX,DBL_MAX,DBL_MAX},mf_hi[3]={-DBL_MAX,-DBL_MAX,-DBL_MAX};
      double mf_length=0.;
      for(mf_e=0;mf_e<*ne;mf_e++){
        if(ipkon[mf_e]<0||lakon[8*mf_e]!='C')continue;
        mf_m=ielmat[mi[2]*mf_e];
        if(mf_m>0&&mf_m<=*nmat&&nelcon[2*(mf_m-1)]==-53)mf_any=1;
      }
      if(mf_any){
        if(*nmethod!=1||iperturb[1]!=0||*ithermal>1||*ntie||*mortar>0||*mortar==-1||
           riks.active||relax.active||stab.active||erosion.enabled||*nener||
           *nmat!=1||mi[2]!=1||*nstate_!=7||*ncmat_<4||*nload){
          fprintf(stderr," Residual arc domain: method %ld nlgeom %ld thermal %ld ties %ld mortar %ld energy %ld materials %ld layers %ld states %ld constants %ld surface_loads %ld procedures %d/%d/%d/%d\n",(long)*nmethod,(long)iperturb[1],(long)*ithermal,(long)*ntie,(long)*mortar,(long)*nener,(long)*nmat,(long)mi[2],(long)*nstate_,(long)*ncmat_,(long)*nload,riks.active,relax.active,stab.active,erosion.enabled);
          narc_error("unsupported model: requires static small-strain sharp MC without contact, surface loads, energy or other procedures");
        }
        mf_rows=nelcon[1];
        if(nelcon[0]!=-53||mf_rows<1||mf_rows>*ntmat_)
          narc_error("unsupported material layout");
        for(mf_j=0;mf_j<*nbody;mf_j++)if(ibody[3*mf_j]!=2)
          narc_error("only dead gravity body loads are supported");
        for(mf_j=0;mf_j<mf_rows;mf_j++){
          double *row=&elcon[(*ncmat_+1)*mf_j];
          if(!isfinite(row[1])||row[1]<=0.||!isfinite(row[2])||row[2]<=-1.||row[2]>=.5||
             !isfinite(row[3])||!isfinite(row[4])||row[3]<row[4]||row[4]<1.||
             row[3]!=elcon[3]||row[4]!=elcon[4])
            narc_error("unsupported elastic or temperature-varying angle data");
          for(mf_axis=5;mf_axis<=*ncmat_;mf_axis++)if(row[mf_axis]!=0.)
            narc_error("smooth/hyperbolic material options are outside residual arc scope");
        }
        if(!nplicon||!plicon||*npmat_<1||nplicon[0]<1||nplicon[0]>*ntmat_)
          narc_error("missing cohesion table");
        for(mf_j=0;mf_j<nplicon[0];mf_j++){
          double *row=&plicon[(2**npmat_+1)*mf_j];mf_np=nplicon[mf_j+1];
          if(mf_np<1||mf_np>*npmat_||!isfinite(row[1])||row[1]<=0.)
            narc_error("invalid cohesion table");
          for(mf_m=0;mf_m<mf_np;mf_m++)
            if(!isfinite(row[2*mf_m+1])||row[2*mf_m+1]!=row[1])
              narc_error("hardening/softening is outside residual arc scope");
        }
        for(mf_e=0;mf_e<*ne;mf_e++){
          if(ipkon[mf_e]<0)continue;
          if(ielmat[mf_e]!=1)narc_error("unexpected active material");
          if(!strncmp(&lakon[8*mf_e],"C3D8 ",5))mf_nope=8;
          else if(!strncmp(&lakon[8*mf_e],"C3D20",5)&&lakon[8*mf_e+6]=='E')mf_nope=8;
          else narc_error("unsupported element layout");
          if(ipkon[mf_e]+mf_nope>*nkon)narc_error("invalid connectivity");
          for(mf_j=0;mf_j<mf_nope;mf_j++){
            mf_node=kon[ipkon[mf_e]+mf_j]-1;
            if(mf_node<0||mf_node>=*nk)narc_error("invalid node");
            for(mf_axis=0;mf_axis<3;mf_axis++){
              double x=co[3*mf_node+mf_axis];if(!isfinite(x))narc_error("nonfinite geometry");
              mf_lo[mf_axis]=fmin(mf_lo[mf_axis],x);mf_hi[mf_axis]=fmax(mf_hi[mf_axis],x);
            }
          }
        }
        for(mf_axis=0;mf_axis<3;mf_axis++)mf_length=fmax(mf_length,mf_hi[mf_axis]-mf_lo[mf_axis]);
        if(!isfinite(mf_length)||mf_length<=0.)narc_error("invalid reference geometry");
        if(*isolver!=0||neq[0]<=0||neq[0]>2000)
          narc_error("private arc requires serial SPOOLES and at most 2000 free equations");
        {
          const char *guard=getenv("CCX_REQUIRE_ACTUAL_CORRECTION");
          if(!guard||strcmp(guard,"1")!=0)
            narc_error("private arc requires CCX_REQUIRE_ACTUAL_CORRECTION=1");
        }
        if(mc_ls)narc_error("disable the separate MC line-search flag for residual arc");
        narc_begin(&native_arc,*istep,iinc,neq[0],(size_t)mt**nk,
          xstateini,(size_t)*nstate_*mi[0]**ne,elcon,(size_t)(*ncmat_+1)**ntmat_**nmat);
        mc_ls=0;
      }
    }
'''

SPOOL = """            }else{
\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);
            }"""
REPLACEMENT = """            }else if(native_arc.active){
              double native_bound=(qa[0]>ctrl[23]*qam[0])?
                ((iit<=(ITG)ctrl[2])?ctrl[18]:ctrl[22]):ctrl[23];
              if(native_arc.n!=(size_t)neq[0])narc_error("equation topology changed");
              narc_check(&native_arc,xstateini,elcon);
              narc_solve(&native_arc,ad,au,icol,irow,nzs[0],nzs[2],nasym,b,
                         fext,f,vold,nactdofinv,native_bound*qam[0],qa[0]);
            }else{
\t    spooles(ad,au,adb,aub,&sigma,b,icol,irow,&neq[0],&nzs[0],
\t\t    &symmetryflag,&inputformat,&nzs[2]);
            }"""
DECISION = """
        if(native_arc.active){
          double true_increment=0.;
          for(i=0;i<*nk;i++)for(j=1;j<mt;j++)if(nactdof[mt*i+j]>0)
            true_increment=fmax(true_increment,fabs(vold[mt*i+j]-vini[mt*i+j]));
          uam[0]=true_increment;
          narc_check(&native_arc,xstateini,elcon);
          narc_after(&native_arc,fext,f,vold,nactdofinv,!isfinite(qa[2])||qa[2]>0.,qa[0]);
          if(native_arc.failed)qa[2]=.25;
        }
"""


def instrument(text):
    if 'native_arc.active' in text or '#include "mc_native_arc.h"' in text:
        raise ValueError('already instrumented residual-arc source')
    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError('unrecognized native anchor: '+old[:70])
        text = text.replace(old, new, 1)
    replace('#include "riksbordered.h"', '#include "riksbordered.h"\n#include "mc_native_arc.h"')
    replace('  Riks riks={0};', '  Riks riks={0};\n  NativeArc native_arc={0};')
    replace('    iit=1;', SCOPE+'\n    iit=1;')
    replace(SPOOL, REPLACEMENT)
    replace('        if(mc_ls_failed&&(qa[2]<=0.||qa[2]>0.5)) qa[2]=0.5;',
            DECISION+'\n        if(mc_ls_failed&&(qa[2]<=0.||qa[2]>0.5)) qa[2]=0.5;')
    start=text.index('\tcheckconvergence(');end=text.index(');',start)+2
    call=text[start:end]
    text=text[:start]+('        if(native_arc.active&&!native_arc.ready&&!native_arc.failed){iit++;}\n'
        '        else{\n'+call+'\n'
        '          if(native_arc.active&&(native_arc.failed||icntrl!=0))narc_release(&native_arc);\n'
        '        }')+text[end:]
    text,count=re.subn(r'(?m)^(\s*)results\(co,',
        r'\1narc_count(&native_arc,xstateini,elcon);\n\1results(co,',text)
    if count<5:
        raise ValueError('native material evaluation sites not recognized')
    end=text.rfind('}')
    return text[:end]+'  narc_release(&native_arc);\n'+text[end:]


def generate(source, output):
    if 'CCX_REQUIRE_ACTUAL_CORRECTION' not in (source/'checkconvergence.c').read_text():
        raise ValueError('hardened private actual-correction source required')
    original=(source/'nonlingeo.c').read_text();candidate=instrument(original)
    output.mkdir(parents=True,exist_ok=False)
    (output/'nonlingeo.c').write_text(candidate)
    shutil.copyfile(Path(__file__).with_name('native_arc.h'),output/'mc_native_arc.h')
    patch=''.join(difflib.unified_diff(original.splitlines(True),candidate.splitlines(True),
                                     fromfile='a/src/nonlingeo.c',tofile='b/src/nonlingeo.c'))
    patch+=''.join(difflib.unified_diff([], (output/'mc_native_arc.h').read_text().splitlines(True),
                                      fromfile='/dev/null',tofile='b/src/mc_native_arc.h'))
    (output/'native-arc.patch').write_text(patch)
    return dict(source=str(source),output=str(output),native_python_callbacks=False)


def build_candidate(source, output, spooles, target):
    """Replace only nonlingeo.o in a copied, hardened serial solver archive."""
    if target not in ('2.21', 'master'):
        raise ValueError('unsupported native target')
    exe = 'ccx_2.21' if target == '2.21' else 'CalculiX'
    inputs = {name: source/name for name in
              ('nonlingeo.c', 'checkconvergence.c', 'CalculiX.h', exe, exe+'.a', exe+'.o')}
    inputs['spooles.a'] = spooles/'spooles.a'
    if any(not path.is_file() for path in inputs.values()):
        raise ValueError('complete hardened source, binary, archive, main object and SPOOLES required')
    if b'CCX_REQUIRE_ACTUAL_CORRECTION' not in inputs[exe].read_bytes():
        raise ValueError('source binary lacks actual-correction safeguard')
    generate(source, output)
    build = output/'build'; build.mkdir()
    archive = build/(exe+'.a'); shutil.copyfile(inputs[exe+'.a'], archive)
    compile = shlex.split(os.environ.get('CC', 'cc'))+[
        '-Wall', '-O2', '-DARCH=Linux', '-DSPOOLES', '-DARPACK', '-DMATRIXSTORAGE',
        '-DNETWORKOUT', '-I', str(output), '-I', str(source), '-I', str(spooles),
        '-c', str(output/'nonlingeo.c'), '-o', str(build/'nonlingeo.o')]
    if target == 'master':
        compile.append('-fopenmp')
    update = ['ar', 'r', str(archive), str(build/'nonlingeo.o')]
    link = shlex.split(os.environ.get('FC', 'gfortran'))+[
        '-O2', '-o', str(build/exe), str(inputs[exe+'.o']), str(archive),
        str(inputs['spooles.a']), '-larpack', '-llapack', '-lblas', '-lpthread',
        '-lm', '-lc', '-fopenmp']
    for name, command in [('compile', compile), ('archive', update), ('link', link)]:
        result = subprocess.run(command, capture_output=True, text=True)
        (build/(name+'.log')).write_text(result.stdout+result.stderr)
        result.check_returncode()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = dict(target=target, binary=str(build/exe), binary_sha256=digest(build/exe),
                    source_sha256=digest(output/'nonlingeo.c'),
                    header_sha256=digest(output/'mc_native_arc.h'),
                    generator_sha256=digest(Path(__file__)),
                    input_sha256={name: digest(path) for name, path in inputs.items()},
                    compile=compile, archive=update, link=link)
    (output/'build.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--build', choices=('2.21', 'master'))
    p.add_argument('--spooles', type=Path)
    a=p.parse_args()
    if bool(a.build) != bool(a.spooles):
        p.error('--build and --spooles must be supplied together')
    source, output = a.source.resolve(), a.output.resolve()
    result = (build_candidate(source, output, a.spooles.resolve(), a.build)
              if a.build else generate(source, output))
    print(json.dumps(result, indent=2))
