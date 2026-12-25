/* Check actual SPOOLES bordered solves against equilibrium and arc geometry.
   Build with -DARCH=Linux -DSPOOLES, the patched src and SPOOLES include paths,
   patched spooles.o, spooles.a, -lpthread -lm. USE_MT=1 additionally needs
   getSystemCPUs.o and spoolesMT.a. Run in a generated directory
   because SPOOLES writes spooles.out there. GPL-2.0-or-later. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "CalculiX.h"
#include "spooles.h"
#include "riks.h"
#include "riksbordered.h"

void writeriks_(ITG *s,ITG *i,double *a,double *f,double *k){}

static int check(const char *name,ITG n,const double *matrix,double *load,
                 double *previous,double *weight,const double *residual,
                 double arc,ITG asym,int expected){
  ITG counts[2]={n==2?1:0,0},rows[1]={2},i,j,upper=4,nz=n==2?1:0;
  double ad[2]={matrix[0],matrix[3]},off[8]={0.};
  double b[2]={residual[0],residual[1]},direction[2]={0.},increment[2]={0.},predictor[2]={0.};
  double particular_factor,direction_factor,delta=0.,norm=0.,alignment=0.,previous_norm=0.;
  Riks r={0};int ok;
  off[0]=matrix[2];off[upper]=matrix[1];
  r.n=n;r.arc=arc;r.factor=1.;r.reference=load;r.previous=previous;
  r.direction=direction;r.weight=weight;r.increment=increment;r.predictor=predictor;
  ok=riks_bordered_solve(&r,ad,off,counts,rows,nz,upper,asym,b,
                         &particular_factor,&direction_factor);
  if(ok) delta=riks_correct_factors(&r,b,particular_factor,direction_factor);
  if(expected!=!r.failed) return 1;
  if(!expected){
    if(r.factor!=1.||b[0]!=0.||b[1]!=0.) return 2;
    printf("pass %s: recoverable cutback\n",name);return 0;
  }
  if(!ok||!isfinite(delta)||!isfinite(r.stiffness)) return 3;
  for(i=0;i<n;i++){
    double force=-delta*load[i]-residual[i];
    for(j=0;j<n;j++) force+=matrix[2*i+j]*b[j];
    if(fabs(force)>1.e-12) return 4;
    norm+=weight[i]*b[i]*b[i];alignment+=weight[i]*previous[i]*b[i];
    previous_norm+=weight[i]*previous[i]*previous[i];
  }
  if(fabs(sqrt(norm)-arc)>1.e-12) return 5;
  if(previous_norm>0.&&alignment<=0.) return 6;
  if(previous_norm==0.&&delta<0.) return 7;
  printf("pass %s: arc %.12g, delta load %.12g\n",name,sqrt(norm),delta);
  return 0;
}

#if USE_MT
extern int num_cpus;
#endif

int main(void){
#if USE_MT
  /* The recoverable API factors serially even after an earlier MT solve. */
  num_cpus=2;
#endif
  double K[4]={0.},P[2]={1.,0.},previous[2]={1.,0.},weight[2]={1.,1.},residual[2]={.1,0.};
  if(check("zero mechanical tangent",1,K,P,previous,weight,residual,.01,0,1)) return 1;
  K[0]=1.e-12;K[3]=1.;residual[0]=1.e-4;residual[1]=.0003;
  if(check("near-zero tangent",2,K,P,previous,weight,residual,.0005,0,1)) return 2;
  K[0]=K[3]=2.;K[1]=1.;K[2]=4.;previous[0]=-.5;previous[1]=1.;
  residual[0]=-.1;residual[1]=0.;
  if(check("unsymmetric rank-one tangent and padded upper storage",2,K,P,previous,weight,residual,.1,1,1)) return 3;
  K[0]=K[3]=1.;K[1]=K[2]=0.;P[0]=0.;P[1]=1.;
  previous[0]=1.;previous[1]=.1;residual[0]=residual[1]=0.;
  if(check("singular sparse gauge with regular full gauge",2,K,P,previous,weight,residual,.2,1,1)) return 4;
  previous[1]=0.;
  if(check("both gauges transverse to the path",2,K,P,previous,weight,residual,.2,1,0)) return 5;
  K[0]=-2.;P[0]=1.;previous[0]=0.;
  if(check("first predictor preserves positive load orientation",1,K,P,previous,weight,residual,.01,0,1)) return 6;
  previous[0]=1.;
  if(check("negative tangent follows accepted displacement",1,K,P,previous,weight,residual,.01,0,1)) return 7;
  K[0]=K[3]=1.;P[1]=0.;previous[0]=0.;previous[1]=100.;weight[1]=0.;
  if(check("auxiliary component excluded from displacement gauge",2,K,P,previous,weight,residual,.01,0,1)) return 8;
  K[0]=1.e-12;previous[0]=1.;previous[1]=0.;weight[1]=1.;
  residual[0]=1.e-4;residual[1]=.0006;
  if(check("transverse correction exceeds prescribed arc",2,K,P,previous,weight,residual,.0005,0,0)) return 9;
  K[0]=1.;K[3]=-1.;P[0]=P[1]=1.;previous[0]=1.;previous[1]=.1;
  residual[0]=residual[1]=0.;
  if(check("singular symmetric load gauge with regular displacement gauge",2,K,P,previous,weight,residual,.2,0,1)) return 10;
  puts("Ten actual-SPOOLES bordered continuation checks pass.");
#if USE_MT
  {
    ITG n=2,nz=0,columns[2]={0,0},rows[1]={0},symmetry=0,format=0;
    double ad[2]={2.,3.},off[1]={0.},zero=0.,b[2]={2.,6.};
    spooles_factor(ad,off,ad,off,&zero,columns,rows,&n,&nz,&symmetry,&format,&nz);
    spooles_solve(b,&n);spooles_cleanup();
    if(fabs(b[0]-1.)>1.e-12||fabs(b[1]-2.)>1.e-12) return 11;
    K[0]=0.;P[0]=1.;previous[0]=1.;residual[0]=.1;
    if(check("serial recovery after an actual MT factorization",1,K,P,previous,weight,residual,.01,0,1)) return 12;
    puts("Two additional MT/serial transition checks pass.");
  }
#endif
  return 0;
}
