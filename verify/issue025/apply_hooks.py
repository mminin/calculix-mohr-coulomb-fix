#!/usr/bin/env python3
"""Insert stabilization hooks after patches 0024 (relaxation) and 0025.
usage: apply_hooks.py SRC_DIR   (each anchor must occur exactly once)"""
import re, sys, os

src = sys.argv[1]


def edit(name, fn):
    p = os.path.join(src, name)
    t = open(p).read()
    n = fn(t)
    open(p, "w").write(n)


def once(t, anchor, new, before=False):
    c = t.count(anchor)
    if c != 1:
        raise SystemExit(f"anchor occurs {c} times: {anchor[:70]!r}")
    return t.replace(anchor, (new + anchor) if before else (anchor + new))


def nonlingeo(t):
    t = once(t, '#include "riks.h"\n', '#include "stabilize.h"\n')
    t = once(t, "  Riks riks={0};\n", "  Stabilize stab={0};\n")
    t = once(t, "  if(*idrct==2){\n    if((*nmethod!=1)",
             "  stabilize_begin(&stab,*istep,*nmethod,*idrct,*iexpl,*ithermal,*ntie,*mortar,\n"
             "                  *tper,neq[0],nzs[0],jobnamec);\n", before=True)
    t = once(t, "    if(riks.active) riks_begin(&riks,icutb,dtheta**tper);\n",
             "    if(stab.active) stabilize_attempt(&stab,icutb);\n")
    t = once(t, "        mc_ls_failed=0;mc_merit0=0.;mc_noise=0.;mc_alpha=1.;\n",
             "        if(stab.active) stabilize_rhs(&stab,b,vold,vini,nactdof,mt,*nk,dtime,jq,irow,0);\n",
             before=True)
    t = once(t, "      /* fix residuals for mortar contact, add contact forces */\n",
             "      if(stab.active) stabilize_rhs(&stab,b,v,vini,nactdof,mt,*nk,dtime,jq,irow,1);\n\n",
             before=True)
    # the mass-matrix assembly copies this target's own Riks reference call
    m = re.search(r"\tmafillsmmain\(co,nk,kon,ipkon,lakon,ne,nodeboun,ndirboun,xbounact,nboun,\n"
                  r"\t\t     ipompc,nodempc,coefmpc,nmpc,nodeforc,ndirforc,riks\.force,.*?\);\n",
                  t, re.S)
    if not m:
        raise SystemExit("Riks reference mafillsmmain call not found")
    call = m.group(0)
    for a, b in (("riks.force", "xforcact"), ("riks.load", "xloadact"), ("riks.body", "xbodyact"),
                 ("reference_ad", "stab_ad"), ("reference_au", "stab_au"),
                 ("riks.reference", "stab_fext"), ("reference_mass", "stab_mass"),
                 ("elcon,nelcon,rhcon,nrhcon,", "elcon,nelcon,stab_rhcon,stab_nrhcon,"),
                 ("nzs,stx,adb,aub,", "nzs,stx,stab_md,stab_mu,")):
        if a not in call:
            raise SystemExit(f"call text lacks {a}")
        call = call.replace(a, b)
    block = ("\tif(stab.active){\n"
             "\t  if(!stab.mass_ready){\n"
             "\t    /* unit-density consistent mass matrix M*, assembled once per step;\n"
             "\t       the stiffness computed alongside is discarded */\n"
             "\t    double *stab_ad=NULL,*stab_au=NULL,*stab_fext=NULL,*stab_md=NULL,\n"
             "\t      *stab_mu=NULL,*stab_rhcon=NULL;\n"
             "\t    ITG *stab_nrhcon=NULL,stab_mass[2]={1,0};\n"
             "\t    NNEW(stab_ad,double,neq[1]);NNEW(stab_au,double,nzs[1]);\n"
             "\t    NNEW(stab_fext,double,neq[1]);NNEW(stab_md,double,neq[1]);\n"
             "\t    NNEW(stab_mu,double,nzs[1]);\n"
             "\t    stabilize_unit_density(*nmat,*ntmat_,&stab_rhcon,&stab_nrhcon);\n"
             + call +
             "\t    if(*nmethod!=1){\n"
             "\t      printf(\" *ERROR in automatic stabilization: mass matrix assembly failed\\n\");\n"
             "\t      FORTRAN(stop,());\n"
             "\t    }\n"
             "\t    stabilize_set_mass(&stab,stab_md,stab_mu,ad);\n"
             "\t    SFREE(stab_ad);SFREE(stab_au);SFREE(stab_fext);\n"
             "\t    SFREE(stab_rhcon);SFREE(stab_nrhcon);\n"
             "\t  }\n"
             "\t  stabilize_lhs(&stab,ad,au,nzs[2],nasym,dtime);\n"
             "\t}\n\n")
    t = once(t, "\tif(*isolver==0){\n#ifdef SPOOLES\n\t  if(*ithermal<2){\n            if(relax.active){\n",
             block, before=True)
    t = once(t, "    if(riks.active&&(icutb==0)){\n",
             "    if(stab.active&&(icutb==0))\n"
             "      stabilize_accept(&stab,*istep,iinc,theta**tper,dtime,vold,vini,nactdof,mt,\n"
             "                       *nk,f,fini,fext,jq,irow,iit);\n", before=True)
    t = once(t, "  riks_cleanup(&riks);\n", "  stabilize_end(&stab,*istep);\n", before=True)
    return t


def statics(t):
    t = once(t, "      logical timereset,riks,relaxation,relaxparam\n", "      logical stabdefault\n")
    t = once(t, "     &  stopvalue,relaxalpha,relaxratio\n", "", )
    t = t.replace("     &  stopvalue,relaxalpha,relaxratio\n",
                  "     &  stopvalue,relaxalpha,relaxratio,stabfrac,stabfac,stabtol,\n"
                  "     &  stabzero\n", 1)
    t = once(t, "     &  nef,iaxial,nelcon(2,*),nmat,ier,stopnode,stopdof,relaxsteps\n",
             "", )
    t = t.replace("     &  nef,iaxial,nelcon(2,*),nmat,ier,stopnode,stopdof,relaxsteps\n",
                  "     &  nef,iaxial,nelcon(2,*),nmat,ier,stopnode,stopdof,relaxsteps,\n"
                  "     &  stabon,stabcont,ios\n", 1)
    t = once(t, "      call riksstopconfig(0,0,0.d0)\n",
             "!\n!     automatic stabilization (Abaqus STABILIZE), off unless requested\n!\n"
             "      stabon=0\n      stabcont=0\n      stabfrac=2.d-4\n      stabfac=0.d0\n"
             "      stabtol=-1.d0\n      stabzero=0.d0\n      stabdefault=.true.\n"
             "      call stabilizeconfig(istep,stabon,stabfrac,stabfac,stabzero,\n"
             "     &     stabcont)\n")
    t = once(t, "         elseif(textpart(i).eq.'RIKS') then\n            riks=.true.\n",
             "         elseif(textpart(i)(1:9).eq.'STABILIZE') then\n"
             "            stabon=1\n"
             "            if(textpart(i)(10:10).eq.'=') then\n"
             "               read(textpart(i)(11:30),'(f20.0)',iostat=ios) stabfrac\n"
             "               if(ios.ne.0) goto 930\n"
             "               stabdefault=.false.\n"
             "            endif\n"
             "         elseif(textpart(i)(1:7).eq.'FACTOR=') then\n"
             "            read(textpart(i)(8:27),'(f20.0)',iostat=ios) stabfac\n"
             "            if(ios.ne.0) goto 930\n"
             "         elseif(textpart(i)(1:8).eq.'ALLSDTOL') then\n"
             "            stabtol=0.05d0\n"
             "            if(textpart(i)(9:9).eq.'=') then\n"
             "               read(textpart(i)(10:29),'(f20.0)',iostat=ios) stabtol\n"
             "               if((ios.ne.0).or.(stabtol.lt.0.d0)) goto 930\n"
             "            endif\n"
             "         elseif(textpart(i)(1:9).eq.'CONTINUE=') then\n"
             "            if(textpart(i)(10:12).eq.'YES') then\n"
             "               stabcont=1\n"
             "            elseif(textpart(i)(10:11).ne.'NO') then\n"
             "               goto 930\n"
             "            endif\n")
    t = once(t, "      if(relaxparam.and..not.relaxation) goto 920\n",
             "      if((stabon.eq.1).and.relaxation) then\n"
             "         write(*,*) '*ERROR: STABILIZE and RELAXATION',\n"
             "     &        ' are incompatible'\n"
             "         ier=1\n         return\n      endif\n", before=True)
    t = once(t, "      if(riks) then\n        if(idrct.eq.1) then\n",
             "      if((stabon.eq.0).and.((stabfac.ne.0.d0).or.\n"
             "     &   (stabtol.ge.0.d0).or.(stabcont.ne.0))) then\n"
             "         write(*,*) '*ERROR reading *STATIC: FACTOR, ALLSDTOL and'\n"
             "         write(*,*) '       CONTINUE require STABILIZE'\n"
             "         ier=1\n         return\n      endif\n"
             "      if(stabon.eq.1) then\n"
             "         if(riks) then\n"
             "            write(*,*) '*ERROR: STABILIZE and RIKS are incompatible'\n"
             "            ier=1\n            return\n         endif\n"
             "         if((stabfrac.le.0.d0).or.(stabfac.lt.0.d0)) goto 930\n"
             "         if(stabtol.lt.0.d0) then\n"
             "            if(stabdefault.and.(stabfac.eq.0.d0)) then\n"
             "               stabtol=0.05d0\n"
             "            else\n"
             "               stabtol=0.d0\n"
             "            endif\n"
             "         endif\n"
             "         call stabilizeconfig(istep,stabon,stabfrac,stabfac,stabtol,\n"
             "     &        stabcont)\n"
             "      endif\n!\n", before=True)
    t = once(t, " 910  write(*,*) '*ERROR: RIKS displacement stop requires',\n",
             " 930  write(*,*) '*ERROR reading *STATIC: invalid STABILIZE, FACTOR,'\n"
             "      write(*,*) '       ALLSDTOL or CONTINUE value'\n"
             "      call inputerror(inpc,ipoinpc,iline,\n"
             "     &\"*STATIC%\",ier)\n"
             "      return\n", before=True)
    return t


def makefile(t):
    return once(t, "relaxation.c \\\n", "stabilize.c \\\n")


edit("nonlingeo.c", nonlingeo)
edit("statics.f", statics)
edit("Makefile.inc", makefile)
print("hooks inserted in", src)
