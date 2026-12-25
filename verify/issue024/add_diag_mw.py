#!/usr/bin/env python3
"""Diagnostic-only edit (never distributed): log every material call of a material with the
Abaqus flow potential (issue 024) as 'iel iint time state' to mwdiag.txt, state 0 elastic,
1 Mohr-Coulomb face, 2 cap, 3 Mohr-Coulomb and cap. usage: add_diag_mw.py SRC/mohrcoulomb.f
(run the instrumented binary single-threaded)"""
import sys

p = sys.argv[1]
s = open(p).read()


def once(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit(f"expected one match for {old[:60]!r}, found {s.count(old)}")
    s = s.replace(old, new)


once("""     &     (dtime.lt.1.d-30)) then
""", """     &     (dtime.lt.1.d-30)) then
        if(imw.eq.1) call llt_mwdiag(iel,iint,time,sb,xk,fiso,stcur,
     &       0)
""")
once("""        if(iok.eq.1) then
          do i=4,6
            sc(i)=0.d0
          enddo
""", """        if(iok.eq.1) then
          if(imw.eq.1) call llt_mwdiag(iel,iint,time,sc,xk,fiso,
     &         stcur,1)
          do i=4,6
            sc(i)=0.d0
          enddo
""")
s = s.rstrip("\n") + """
!
      subroutine llt_mwdiag(iel,iint,time,s,xk,coh,st,iplas)
      implicit none
      integer iel,iint,iplas,istate
      logical opened
      real*8 time,s(3),xk,coh,st,sp,cp,f,ft,smax,smin
      inquire(unit=78,opened=opened)
      if(.not.opened) open(78,file='mwdiag.txt',status='unknown')
      istate=0
      if(iplas.eq.1) then
        sp=(xk-1.d0)/(xk+1.d0)
        cp=dsqrt(1.d0-sp*sp)
        smax=max(s(1),s(2),s(3))
        smin=min(s(1),s(2),s(3))
        f=((smax-smin)+(smax+smin)*sp)/(2.d0*cp)-coh
        ft=smax-st
        if(dabs(f).le.1.d-7*coh) istate=istate+1
        if(dabs(ft).le.1.d-7*coh) istate=istate+2
      endif
      write(78,'(i8,1x,i3,1x,es24.16,1x,i2)') iel,iint,time,istate
      return
      end
"""
open(p, "w").write(s)
print("diagnostic added")
