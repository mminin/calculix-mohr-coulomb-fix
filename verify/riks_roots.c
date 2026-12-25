/* Exercise the actual patched riks.h against line/circle geometry.
   gcc -O2 -I PATCHED/src verify/riks_roots.c -lm -o /tmp/riks-roots
   /tmp/riks-roots
   The second case must fail before patch 0010. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define ITG int
#define ITGFORMAT "d"
#define FORTRAN(A,B) A##_ B
#include "riks.h"
void writeriks_(ITG *step,ITG *inc,double *arc,double *factor,double *stiffness){}

int main(void){
  double force[2]={1.,0.},direction[2]={1.,0.},increment[2]={0.,0.};
  double predictor[2]={1.,0.},previous[2]={.1,1.},weight[2]={1.,1.};
  double correction[2]={0.,.3};
  Riks r={0};
  r.n=2;r.arc=1.;r.reference=force;r.direction=direction;r.increment=increment;
  r.predictor=predictor;r.previous=previous;r.weight=weight;
  riks_correct(&r,correction);
  if(r.failed||fabs(correction[0]-sqrt(.91))>1.e-12||fabs(correction[1]-.3)>1.e-12) return 1;

  /* Both circle intersections are behind the accepted direction. The
     local tangent's positive root would accept a reversed path. */
  previous[0]=0.;previous[1]=1.;r.factor=0.;r.failed=0.;r.predictor_set=0;
  correction[0]=0.;correction[1]=-.9;
  riks_correct(&r,correction);
  if(!r.failed||r.factor!=0.||correction[0]!=0.||correction[1]!=0.) return 2;

  /* A negative tangent advances displacement while reducing the load. */
  previous[0]=1.;previous[1]=0.;direction[0]=-1.;
  r.factor=0.;r.failed=0.;r.predictor_set=0;
  riks_correct(&r,correction);
  if(r.failed||fabs(correction[0]-1.)>1.e-12||fabs(correction[1])>1.e-12||fabs(r.factor+1.)>1.e-12) return 3;
  /* A large parallel correction must not destroy the small arc radius.
     K=diag(1e-12,1), Fref=(1,0), residual=(1e-4,.0003). */
  direction[0]=1.e12;direction[1]=0.;previous[0]=1.;previous[1]=0.;
  increment[0]=increment[1]=0.;r.arc=.0005;
  r.factor=0.;r.failed=0.;r.predictor_set=0;
  correction[0]=1.e8;correction[1]=.0003;
  riks_correct(&r,correction);
  if(r.failed||fabs(correction[0]-.0004)>1.e-14||fabs(correction[1]-.0003)>1.e-14||
     fabs(1.e-12*correction[0]-(1.e-4+r.factor))>1.e-18) return 4;

  /* The same ill-scaled projection has no intersection when the
     transverse correction already exceeds the arc radius. */
  r.factor=0.;r.failed=0.;r.predictor_set=0;
  correction[0]=1.e8;correction[1]=.0006;
  riks_correct(&r,correction);
  if(!r.failed||r.factor!=0.||correction[0]!=0.||correction[1]!=0.) return 5;

  /* Rotate the near-parallel geometry away from the coordinate axes. */
  direction[0]=6.e11;direction[1]=8.e11;previous[0]=.6;previous[1]=.8;
  r.factor=0.;r.failed=0.;r.predictor_set=0;
  correction[0]=6.e7-.00024;correction[1]=8.e7+.00018;
  riks_correct(&r,correction);
  if(r.failed||fabs(hypot(correction[0],correction[1])-r.arc)>1.e-14||
     .6*correction[0]+.8*correction[1]<=0.) return 6;
  puts("Six actual-header arc-root geometry checks pass.");
  return 0;
}
