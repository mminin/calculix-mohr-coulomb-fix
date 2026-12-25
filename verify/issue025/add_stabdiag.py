#!/usr/bin/env python3
"""Diagnostic-only edit (never distributed): log every Mohr-Coulomb call as
'iel iint state' (0 elastic, 1-4 Mohr-Coulomb return region, 5 tension-cutoff
return) to stabdiag.txt.  usage: add_stabdiag.py SRC_DIR   (run single-threaded)"""
import os, sys
src = sys.argv[1]
p = os.path.join(src, "mohrcoulomb.f")
s = open(p).read()


def once(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit(f"expected one match for {old[:60]!r}, found {s.count(old)}")
    s = s.replace(old, new)


once("     &     (dtime.lt.1.d-30)) then\n",
     "     &     (dtime.lt.1.d-30)) then\n        call stabdiag(iel,iint,0)\n")
once("          goto 790\n", "          call stabdiag(iel,iint,5)\n          goto 790\n")
once(" 790  continue\n", "      call stabdiag(iel,iint,iregion)\n 790  continue\n")
open(p, "w").write(s)
open(os.path.join(src, "stabdiag.c"), "w").write(
    '#include <stdio.h>\n#include "CalculiX.h"\n'
    'static FILE *diag=NULL;\n'
    'void FORTRAN(stabdiag,(ITG *iel,ITG *iint,ITG *state)){\n'
    '  if(!diag) diag=fopen("stabdiag.txt","w");\n'
    '  fprintf(diag,"%d %d %d\\n",(int)*iel,(int)*iint,(int)*state);\n}\n')
m = os.path.join(src, "Makefile.inc")
t = open(m).read()
if "stabdiag.c" not in t:
    t = t.replace("stabilize.c \\\n", "stabilize.c \\\nstabdiag.c \\\n", 1)
open(m, "w").write(t)
print("diagnostic edit applied to", src)
