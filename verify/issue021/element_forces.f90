subroutine captured_forces(ne,nk,kon,co,stress,force,info)
 implicit none
 integer,intent(in)::ne,nk,kon(20,ne)
 integer,intent(out)::info
 real(8),intent(in)::co(3,nk),stress(6,27,ne)
 real(8),intent(out)::force(3,20,ne)
 real(8)::xl(3,20),shp(4,20),xsj,p(3),w(3),s(6),weight
 integer::el,ix,iy,iz,gp,node,i,flag
 p=[-sqrt(3.d0/5.d0),0.d0,sqrt(3.d0/5.d0)];w=[5.d0/9.d0,8.d0/9.d0,5.d0/9.d0]
 flag=3;force=0.d0;info=0
 do el=1,ne
  do node=1,20
   xl(:,node)=co(:,kon(node,el))
  enddo
  do iz=1,3
   do iy=1,3
    do ix=1,3
     gp=ix+3*(iy-1)+9*(iz-1)
     call shape20h_pl(p(ix),p(iy),p(iz),xl,xsj,shp,flag)
     if(xsj.le.0.d0)then
      info=1
      return
     endif
     weight=xsj*w(ix)*w(iy)*w(iz);s=stress(:,gp,el)
     do node=1,20
      force(1,node,el)=force(1,node,el)+weight*(shp(1,node)*s(1)+shp(2,node)*s(4)+shp(3,node)*s(5))
      force(2,node,el)=force(2,node,el)+weight*(shp(1,node)*s(4)+shp(2,node)*s(2)+shp(3,node)*s(6))
      force(3,node,el)=force(3,node,el)+weight*(shp(1,node)*s(5)+shp(2,node)*s(6)+shp(3,node)*s(3))
     enddo
    enddo
   enddo
  enddo
 enddo
end subroutine
