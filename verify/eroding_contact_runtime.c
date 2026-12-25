/* Exercise actual C3D8 mass, topology rebuild and contact forces.
   Link erosion.c, erodingcontact.c, frdheader.c, strcmp1.c, strcpy1.c -lm. */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "CalculiX.h"
#include "erosion.h"
int main(void){
  double co[48],prop[72]={0},rho[2]={0,1},u[64]={0},v[64]={0};
  double diagonal[48],state[24]={0},external[48],total[3],torque[3];
  ITG kon[24],ipkon[3]={0,8,16},ielmat[3]={1,1,1},ielprop[3]={0,24,48};
  ITG nact[64]={0},nrho[1]={1},nelcon[2]={-53,1};
  Erosion e={0};ErosionMesh m={0};ITG z,a,k,index=0,frame;char job[132];
  const ITG corner[4][2]={{0,0},{1,0},{1,1},{0,1}};
  for(z=0;z<4;z++) for(a=0;a<4;a++){
    ITG node=4*z+a;co[3*node]=corner[a][0];co[3*node+1]=corner[a][1];co[3*node+2]=z;
    for(k=1;k<=3;k++) nact[4*node+k]=++index;
  }
  for(z=0;z<3;z++){
    for(a=0;a<8;a++) kon[8*z+a]=4*z+a+1;
    prop[24*z]=-9009.;prop[24*z+16]=1.;prop[24*z+17]=1000.;
    prop[24*z+18]=0.;prop[24*z+19]=.2;
  }
  prop[25]=1.;prop[26]=.001;prop[27]=1.;
  for(a=0;a<8;a++) state[8+a]=.002;
  m.ne=3;m.nk=16;m.mt=4;m.mint=8;m.matstride=1;m.ntmat=1;
  m.nmethod=4;m.iexpl=2;m.nstate=1;m.kon=kon;m.ipkon=ipkon;m.ielmat=ielmat;
  m.ielprop=ielprop;m.nactdof=nact;m.nrhcon=nrho;m.nelcon=nelcon;
  m.lakon="C3D8    C3D8    C3D8    ";m.co=co;m.prop=prop;m.rhcon=rho;
  memset(job,' ',132);memcpy(job,"contact-unit",12);
  erosion_prepare(&e,&m,job);erodingcontact_prepare(&e);
  for(a=0;a<16;a++) for(k=0;k<3;k++) diagonal[3*a+k]=e.nodal_mass[a];
  memset(external,0,sizeof(external));
  erodingcontact_force(&e,u,v,external,.00001,.02,1,0,0.);
  for(a=0;a<48;a++) if(external[a]!=0.) return 1;
  erosion_arm(&e,0,1,1,.00001);
  if(erosion_accept(&e,diagonal,u,state,v)!=1||ipkon[1]>=0) return 2;
  for(frame=0;frame<=51;frame++){
    for(a=8;a<16;a++) u[4*a+3]=-fmin(.02*frame,1.01);
    memset(external,0,sizeof(external));
    erodingcontact_force(&e,u,v,external,.00001,.02,1,frame,.00001*frame);
    if(frame==0){
      char line[1024];int count=0,value;FILE *history=fopen("contact-unit.eroding-contact","r");
      if(!history) return 7;
      while(fgets(line,sizeof(line),history))
        if(sscanf(line,"C %*d %*d %*f %d",&value)==1) count=value;
      fclose(history);if(count!=12) return 7;
    }
    e.changed=0;
  }
  memset(total,0,sizeof(total));memset(torque,0,sizeof(torque));
  for(a=0;a<16;a++) for(k=0;k<3;k++){
    double x=co[3*a+(k+1)%3]+u[4*a+(k+1)%3+1];
    double y=co[3*a+(k+2)%3]+u[4*a+(k+2)%3+1];
    total[k]+=external[3*a+k];
    torque[k]+=x*external[3*a+(k+2)%3]-y*external[3*a+(k+1)%3];
  }
  for(k=0;k<3;k++) if(fabs(total[k])>1.e-10||fabs(torque[k])>1.e-10) return 3;
  total[2]=0.;for(a=8;a<16;a++) total[2]+=external[3*a+2];
  if(fabs(total[2]-40.)>1.e-9){fprintf(stderr,"upper force %.17g, expected 40\n",total[2]);return 4;}
  /* Reconstruct during penetration, with no cached entry face. A tangent
     side plane at a corner must not hide the opposing supporting face. */
  erodingcontact_cleanup(&e);erodingcontact_prepare(&e);
  memset(external,0,sizeof(external));
  erodingcontact_force(&e,u,v,external,.00001,.02,1,51,.00051);
  total[2]=0.;for(a=8;a<16;a++) total[2]+=external[3*a+2];
  if(fabs(total[2]-40.)>1.e-9) return 6;
  /* Deleting the contacted body retires its cached faces and all its force. */
  ipkon[2]=-18;erosion_accept(&e,diagonal,u,state,v);
  memset(external,0,sizeof(external));
  erodingcontact_force(&e,u,v,external,.00001,.02,1,52,.00052);
  for(a=0;a<48;a++) if(external[a]!=0.) return 5;
  erodingcontact_cleanup(&e);erosion_cleanup(&e);
  puts("actual contact: newly exposed face, exact penalty force, force/torque balance and face retirement pass");
  return 0;
}
