#!/usr/bin/env python3
"""Insert *STATIC,RELAXATION into a patched CalculiX source tree (through 0023).
usage: apply_relax.py SRC_DIR PATCHSRC_DIR"""
import re
import shutil
import sys
from pathlib import Path

src, here = Path(sys.argv[1]), Path(sys.argv[2])


def once(text, old, new, what):
    if text.count(old) != 1:
        raise SystemExit(f"{what}: anchor found {text.count(old)} times")
    return text.replace(old, new)


shutil.copy(here / "relaxation.c", src / "relaxation.c")
shutil.copy(here / "relaxation.h", src / "relaxation.h")

mk = (src / "Makefile.inc").read_text()
mk = once(mk, "riksstop.c \\\n", "riksstop.c \\\nrelaxation.c \\\n", "Makefile.inc")
(src / "Makefile.inc").write_text(mk)

s = (src / "nonlingeo.c").read_text()
# the target's own results and residual calls, taken from the line-search block of patch 0020
i = s.index("mc_ls_try=0;mc_ls_try<=50")
j = s.index("results(", i)
results_call = s[j:s.index(");", j) + 2]
k = s.index("calcresidual(nmethod,neq,b,fext,f,iexpl,nactdof,aux2,vold,vini,&dtime,")
residual_call = s[k:s.index(");", k) + 2]
# Reuse the target's native stiffness assembly, with private output/load arrays.
# rhsi=-1 requests stiffness only and the Mohr-Coulomb elastic tangent in e_c3d.
k = s.index("/* calculating the local stiffness matrix and external loading */")
k = s.index("mafillsmmain(", k)
elastic_call = s[k:s.index(");", k) + 2]
for old, new in (("cgr,ad,au,fext", "relax_cgr,relax_ad,relax_au,relax_fext"),
                 ("stx,adb,aub", "stx,relax_md,relax_mu"),
                 ("ncmat_,mass,&stiffness,&buckling,&rhsi", "ncmat_,relax_mass,&relax_stiffness,&relax_buckling,&relax_rhsi"),
                 ("&coriolis", "&relax_coriolis"), ("&nasym", "&relax_nasym"),
                 ("fnext", "relax_fnext")):
    elastic_call = once(elastic_call, old, new, "elastic assembly "+old)
mass_init = """              if(relax.mass==NULL||relax.mass_increment!=iinc||relax.mass_attempt!=icutb){
                double *relax_ad=NULL,*relax_au=NULL,*relax_fext=NULL,
                  *relax_md=NULL,*relax_mu=NULL,*relax_fnext=NULL,*relax_cgr=NULL;
                ITG relax_mass[2]={0,0},relax_stiffness=1,relax_buckling=0,
                  relax_rhsi=-1,relax_nasym=0,relax_coriolis=0;
                /* Rebuild for each attempt: prescribed temperature may change
                   elastic stiffness, and a cutback changes the trial state. */
                free(relax.mass);relax.mass=NULL;
                NNEW(relax_ad,double,neq[1]);NNEW(relax_au,double,nzs[1]);
                NNEW(relax_fext,double,neq[1]);NNEW(relax_md,double,neq[1]);
                NNEW(relax_mu,double,nzs[1]);NNEW(relax_fnext,double,mt**nk);
                NNEW(relax_cgr,double,4**ne);
                if(cgr) memcpy(relax_cgr,cgr,(size_t)4**ne*sizeof(double));
                @ELASTIC@
                if(*nmethod!=1) relax_error("elastic mass-bound assembly failed");
                relax_masses(&relax,relax_ad,relax_au,jq,irow,nzs[0],0);
                relax_enlarge_masses(&relax,ad,au,jq,irow,nzs[0],nasym);
                relax.mass_increment=iinc;relax.mass_attempt=icutb;
                SFREE(relax_ad);SFREE(relax_au);SFREE(relax_fext);
                SFREE(relax_md);SFREE(relax_mu);SFREE(relax_fnext);SFREE(relax_cgr);
              }""".replace("@ELASTIC@", elastic_call)

s = once(s, '#include "riks.h"\n', '#include "riks.h"\n#include "relaxation.h"\n', "include")
s = once(s, "  Riks riks={0};\n", "  Riks riks={0};\n  Relax relax={0};\n", "declaration")
init = """  relax_get_config(&relax.active,&relax.alpha,&relax.tol,&relax.maxsteps);
  if(*nmethod!=1) relax.active=0;
  if(relax.active){
    if(riks.active) relax_error("RELAXATION and RIKS are incompatible");
    if(*ithermal>1||*isolver!=0||*ntie!=0||erosion.enabled||*mortar>0||iperturb[1]!=0)
      relax_error("this RELAXATION path requires a small-strain mechanical static step with SPOOLES and no contact or erosion");
    relax_start(&relax,neq[0]);
  }

  if(!riks.active)
  FORTRAN(checktime"""
s = once(s, "  if(!riks.active)\n  FORTRAN(checktime", init, "activation")
block = """            if(relax.active){
              ITG relax_done=0;
              relax.failed=0;
              if(neq[0]!=relax.n) relax_error("the active equation topology changed");
@MASS_INIT@
              memset(relax.vel,0,(size_t)relax.n*sizeof(double));
              for(relax.steps=0;;relax.steps++){
                if(relax_ratio(&relax,b,f)<relax.tol){relax_done=1;break;}
                if(relax.steps>=relax.maxsteps) break;
                relax_velocity(&relax,b);
                MNEW(v,double,mt**nk);
                isiz=mt**nk;cpypardou(v,vold,&isiz,&num_cpus);
                NNEW(stx,double,6*mi[0]**ne);MNEW(fn,double,mt**nk);
                if(ne1d2d==1) NNEW(inum,ITG,*nk);
	@RESULTS@
                if(ne1d2d==1) SFREE(inum);
                isiz=mt**nk;cpypardou(vold,v,&isiz,&num_cpus);
                SFREE(v);SFREE(stx);SFREE(fn);
                if(qa[2]>0.) break;
	@RESIDUAL@
              }
              relax.total+=relax.steps;
              if(relax.steps>0||!relax_done)
                printf(" relaxation: step %" ITGFORMAT " increment %" ITGFORMAT " %" ITGFORMAT
                       " pseudo-steps, unbalanced ratio %e %s\\n\\n",*istep,iinc,relax.steps,relax.ratio,
                       relax_done?"(equilibrium)":(qa[2]>0.?"(material cutback)":"(NO EQUILIBRIUM; velocities in .relax)"));
              if(!relax_done&&qa[2]<=0.){
                relax_mechanism(&relax,jobnamec,nactdofinv,mt,co,*istep,iinc);
                qa[2]=0.25;
                relax.failed=1;
              }
              memset(b,0,(size_t)neq[1]*sizeof(double));
            }else if(riks.active){
              ITG rhs=1;"""
block = block.replace("@RESULTS@", results_call).replace("@RESIDUAL@", residual_call).replace("@MASS_INIT@", mass_init)
s = once(s, "            if(riks.active){\n              ITG rhs=1;", block, "solve slot")
# issue 027: the results call after the solve recomputes qa[2]; re-apply the cutback request where Riks does
s = once(s, "        if(riks.active&&riks.failed) qa[2]=0.25;\n",
         "        if(riks.active&&riks.failed) qa[2]=0.25;\n        if(relax.active&&relax.failed) qa[2]=0.25;\n",
         "cutback request")
s = once(s, "  (*ttime)+=riks.active?time:(*tper);", "  relax_free(&relax);\n  (*ttime)+=riks.active?time:(*tper);",
         "free")
(src / "nonlingeo.c").write_text(s)

f = (src / "e_c3d.f").read_text()
f = once(f, "        istiff=1\n        call materialdata_me",
         "        istiff=1\n"
         "!     rhsi=-1: private relaxation stiffness-only assembly.\n"
         "!     Interpolate elastic E/nu without changing xstiff or state.\n"
         "        if((rhsi.eq.-1).and.(kode.eq.-53)) istiff=0\n"
         "        call materialdata_me", "elastic tangent interpolation")
elastic_field = "stiff" if "ntmat_,stiff,rho," in f else "elas"
material_tail = ("     &       xstiff,ncmat_,iperturb)\n" if
                 "     &       xstiff,ncmat_,iperturb)\n" in f else "     &       xstiff,ncmat_)\n")
f = once(f, material_tail,
         material_tail+
         "        if((rhsi.eq.-1).and.(kode.eq.-53)) then\n"
         "          mattyp=1\n"
         f"          {elastic_field}(1)=elconloc(1)\n"
         f"          {elastic_field}(2)=elconloc(2)\n"
         "        endif\n", "elastic tangent use")
(src / "e_c3d.f").write_text(f)

f = (src / "statics.f").read_text()
f = once(f, "      logical timereset,riks\n", "      logical timereset,riks,relaxation,relaxparam\n", "statics logical")
f = once(f, "     &  stopvalue\n", "     &  stopvalue,relaxalpha,relaxratio\n", "statics real")
f = once(f, "     &  nef,iaxial,nelcon(2,*),nmat,ier,stopnode,stopdof\n",
         "     &  nef,iaxial,nelcon(2,*),nmat,ier,stopnode,stopdof,relaxsteps\n", "statics integer")
f = once(f, "      call riksstopconfig(0,0,0.d0)\n",
         "      call riksstopconfig(0,0,0.d0)\n      relaxation=.false.\n      relaxparam=.false.\n"
         "      relaxalpha=0.8d0\n      relaxratio=1.d-5\n      relaxsteps=200000\n"
         "      call relaxconfig(0,relaxalpha,relaxratio,relaxsteps)\n", "statics reset")
f = once(f, "         elseif(textpart(i).eq.'RIKS') then\n            riks=.true.\n",
         "         elseif(textpart(i).eq.'RIKS') then\n            riks=.true.\n"
         "         elseif(textpart(i).eq.'RELAXATION') then\n            relaxation=.true.\n"
         "         elseif(textpart(i)(1:6).eq.'ALPHA=') then\n"
         "            read(textpart(i)(7:26),'(f20.0)',iostat=istat) relaxalpha\n"
         "            if(istat.gt.0) goto 920\n            relaxparam=.true.\n"
         "         elseif(textpart(i)(1:6).eq.'RATIO=') then\n"
         "            read(textpart(i)(7:26),'(f20.0)',iostat=istat) relaxratio\n"
         "            if(istat.gt.0) goto 920\n            relaxparam=.true.\n"
         "         elseif(textpart(i)(1:6).eq.'STEPS=') then\n"
         "            read(textpart(i)(7:26),'(i20)',iostat=istat) relaxsteps\n"
         "            if(istat.gt.0) goto 920\n            relaxparam=.true.\n", "statics parse")
f = once(f, "      if(riks) then\n        if(idrct.eq.1) then\n",
         "      if(relaxparam.and..not.relaxation) goto 920\n"
         "      if(relaxation) then\n"
         "        if(riks) then\n"
         "          write(*,*) '*ERROR: RELAXATION and RIKS are incompatible'\n"
         "          ier=1\n          return\n        endif\n"
         "        if((relaxalpha.lt.0.d0).or.(relaxalpha.ge.1.d0).or.\n"
         "     &     (relaxratio.le.0.d0).or.(relaxsteps.le.0)) goto 920\n"
         "        iperturb(1)=max(2,iperturb(1))\n"
         "        call relaxconfig(1,relaxalpha,relaxratio,relaxsteps)\n"
         "      endif\n!\n"
         "      if(riks) then\n        if(idrct.eq.1) then\n", "statics apply")
f = once(f, " 910  write(*,*) '*ERROR: RIKS displacement stop requires',",
         " 920  write(*,*) '*ERROR: RELAXATION parameters: ALPHA in [0,1),',\n"
         "     &  ' RATIO > 0 and STEPS > 0, only with RELAXATION'\n"
         "      ier=1\n      return\n"
         " 910  write(*,*) '*ERROR: RIKS displacement stop requires',", "statics error")
(src / "statics.f").write_text(f)
print("applied to", src)
