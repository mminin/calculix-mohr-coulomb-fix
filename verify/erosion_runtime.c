#include <stdio.h>
#include <string.h>
#include <math.h>
#include "CalculiX.h"
#include "erosion.h"
int main(void){
  double co[24]={0,0,0,1,0,0,1,1,0,0,1,0,0,0,1,1,0,1,1,1,1,0,1,1};
  ITG kon[8]={1,2,3,4,5,6,7,8},ipkon[1]={0},ielmat[1]={1},ielprop[1]={0};
  ITG nact[32]={0},nrho[1]={1},nelcon[2]={2,1};
  double prop[16]={-9008,2,.001,1,0},rho[2]={0,1};
  double u[32]={0},v[32]={0},acc[32]={0},diagonal[24],f[24]={0};
  Erosion e={0};ErosionMesh m={0};ITG a,d,index=0;char job[132];
  for(a=0;a<8;a++) for(d=1;d<=3;d++){
    nact[4*a+d]=++index;diagonal[index-1]=.125;v[4*a+d]=d;
  }
  m.ne=1;m.nk=8;m.mt=4;m.mint=8;m.matstride=1;m.ntmat=1;
  m.nmethod=4;m.iexpl=2;m.nstate=1;m.kon=kon;m.ipkon=ipkon;m.ielmat=ielmat;
  m.ielprop=ielprop;m.nactdof=nact;m.nrhcon=nrho;m.nelcon=nelcon;
  m.lakon="C3D8    ";m.co=co;m.prop=prop;m.rhcon=rho;
  memset(job,' ',132);memcpy(job,"unit",4);
  erosion_prepare(&e,&m,job);erosion_check_mass(&e,diagonal);
  for(a=0;a<8;a++) if(fabs(e.nodal_mass[a]-.125)>1.e-14) return 1;
  /* Any positive integration-point fraction still requires a failed point. */
  prop[3]=1.e-15;
  if(erosion_accept(&e,diagonal,u,NULL,v)!=0||ipkon[0]!=0) return 6;
  prop[3]=1.;
  for(a=0;a<8;a++) u[4*a+1]=.002*co[3*a];
  erosion_arm(&e,0,1,1,.1);
  if(erosion_accept(&e,diagonal,u,NULL,v)!=1||ipkon[0]!=-2) return 2;
  if(fabs(prop[9]-1.)>1.e-14||fabs(prop[10]-1.)>1.e-14||fabs(prop[11]-2.)>1.e-14||
     fabs(prop[12]-3.)>1.e-14||fabs(prop[13]-7.)>1.e-14) return 3;
  erosion_acceleration(&e,diagonal,f,f,v,acc);
  for(a=0;a<8;a++) for(d=1;d<=3;d++) if(e.nodal_mass[a]!=0.||v[4*a+d]!=0.||acc[4*a+d]!=0.) return 4;
  if(erosion_accept(&e,diagonal,u,NULL,v)!=0) return 5;
  erosion_cleanup(&e);
  puts("actual runtime: exact mass/momentum/kinetic ledger, retirement and irreversibility pass");
  return 0;
}
