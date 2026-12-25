#!/usr/bin/env python3
"""Private candidate: exact von Mises directional derivative for MODALSTRESS dgdu.

Default behaviour is unchanged (original forward difference). The exact branch
runs only for the MODALSTRESS objective with explicit opt-in
MODALSTRESS_EXACT_DGDU=1 (and not MODALSTRESS_DIAG_FD). It then requires the
supported linear-elastic small-strain domain: no thermal analysis, no
prestress, no NLGEOM (iperturb[1]), no user elements, and every material
linear elastic (2/9/21 constants) without (kinematic) plasticity; otherwise it
stops with *ERROR (fail closed). In that domain the stress change per unit
displacement DOF is the stress of the unit-DOF field alone; the derivative
math lives in modalstress_exact.c. Invalid KS parameters or nonfinite values
also stop with *ERROR. Refuses unrecognized sources.
Usage: exact_vm_patch.py ORIGINAL_stress_sen_dv.c OUTPUT.c
"""
import sys

ANCHOR_RESULTS = '  /* calculating the perturbed stresses */'
ANCHOR_KS = '  /* Calculate KS-function and sensitivity */'
FINAL = '  dgdu[*idof]=dksper/(*dispmin**expks);'
NAMES = ('ITG *node', 'ITG *idir', 'double *stn', 'ITG *ialnneigh', 'ITG *naneigh',
         'double *expks', 'char *objectset', 'ITG *iobject', 'double *dgdu', 'ITG *ithermal',
         'ITG *iprestr', 'ITG *iperturb', 'ITG *nelcon', 'ITG *nplicon', 'ITG *nplkcon',
         'ITG *ntmat_', 'ITG *ielmat', 'ITG *ipkon', 'char *lakon', 'ITG *mi', 'ITG *ne')

HEADER = '''#include <math.h>
#include <stdio.h>
#include <stdlib.h>
int modalstress_vm_dir(const double *s,const double *ds,double *vm,double *dvm);
int modalstress_ks_valid(double rho,double xstress,double expks);
int modalstress_ks_derivative(double sum,double xstress,double expks,double *value);
'''
SETUP = r'''  /* PRIVATE CANDIDATE (issue 029): exact MODALSTRESS derivative, opt-in */
  ITG exactvm=0;
  if((strcmp1(&objectset[(*iobject-1)*405],"MODALSTRESS")==0)&&
     (getenv("MODALSTRESS_EXACT_DGDU")!=NULL)&&
     (strcmp(getenv("MODALSTRESS_EXACT_DGDU"),"1")==0)&&
     (getenv("MODALSTRESS_DIAG_FD")==NULL)){
    const char *why=NULL;ITG el,lay,imat;
    if(ithermal[0]!=0){why="thermal analysis";}
    else if(iprestr[0]!=0){why="prestress";}
    else if(iperturb[1]!=0){why="geometric nonlinearity";}
    for(el=0;(el<*ne)&&(why==NULL);el++){
      if(ipkon[el]<0) continue;
      if(strcmp1(&lakon[8*el],"U")==0){why="user element";break;}
      for(lay=0;lay<mi[2];lay++){
        imat=ielmat[el*mi[2]+lay];
        if(imat<=0) continue;
        if((nelcon[2*(imat-1)]!=2)&&(nelcon[2*(imat-1)]!=9)&&(nelcon[2*(imat-1)]!=21)){
          why="material that is not linear elastic";break;}
        /* nplicon/nplkcon are NULL unless some material is plastic (npmat_>0) */
        if(((nplicon!=NULL)&&(nplicon[(imat-1)*(*ntmat_+1)]!=0))||
           ((nplkcon!=NULL)&&(nplkcon[(imat-1)*(*ntmat_+1)]!=0))){
          why="plastic material";break;}
      }
    }
    if(why!=NULL){
      printf(" *ERROR in stress_sen_dv: MODALSTRESS_EXACT_DGDU requested, but %s\n is outside the supported linear-elastic small-strain modal domain\n",why);
      fflush(stdout);exit(201);
    }
    exactvm=1;
  }
  if(exactvm){
    memset(dv,0,sizeof(double)*mt**nk);
    dv[(*node-1)*mt+*idir]=1.;
    memset(dstx,0,sizeof(double)*6*mi[0]**ne);
  }
'''
EXACT = r'''  if(exactvm){
    char field[21];double rho,xstress,sum=0.,vm,dvm;ITG jn,kn;
    memcpy(field,&objectset[(*iobject-1)*405+81+40],20);field[20]='\0';
    rho=atof(field);
    memcpy(field,&objectset[(*iobject-1)*405+81+60],20);field[20]='\0';
    xstress=atof(field);
    if(!modalstress_ks_valid(rho,xstress,*expks)){
      printf(" *ERROR in stress_sen_dv: invalid MODALSTRESS KS parameters\n");
      fflush(stdout);exit(201);
    }
    for(jn=*naneigh;jn<=*nbneigh;jn++){
      kn=ialnneigh[jn-1];
      if(modalstress_vm_dir(&stn[6*(kn-1)],&dstn[6*(kn-1)],&vm,&dvm)<0){
        printf(" *ERROR in stress_sen_dv: nonfinite MODALSTRESS stress at node %d\n",(int)kn);
        fflush(stdout);exit(201);
      }
      sum+=exp(rho*vm/xstress)*dvm;
    }
    if(!modalstress_ks_derivative(sum,xstress,*expks,&dgdu[*idof])){
      printf(" *ERROR in stress_sen_dv: nonfinite MODALSTRESS KS derivative\n");
      fflush(stdout);exit(201);
    }
  }else{
'''


def patch(text):
    for anchor in (ANCHOR_RESULTS, ANCHOR_KS, FINAL):
        if text.count(anchor) != 1:
            raise ValueError(f'unrecognized source: anchor {anchor.strip()!r}')
    for name in NAMES:
        if name not in text:
            raise ValueError(f'unrecognized signature: {name}')
    text = text.replace(ANCHOR_RESULTS, SETUP+ANCHOR_RESULTS)
    ks = text.index(ANCHOR_KS)
    end = text.index(FINAL)+len(FINAL)
    text = text[:ks]+EXACT+text[ks:end]+'\n  }'+text[end:]
    return HEADER+text


if __name__ == '__main__':
    src = open(sys.argv[1]).read()
    open(sys.argv[2], 'w').write(patch(src))
