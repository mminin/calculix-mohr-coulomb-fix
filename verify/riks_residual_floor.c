/* Positive-stiffness counterexample: an unequilibrated arc centre.
   K=I, P=(1,0), residual=(0,epsilon). The linearized equilibrium line
   has uy=epsilon. Its distance from the arc centre is epsilon, so a
   smaller displacement circle cannot intersect it. Shrinking worsens
   this obstruction; removing the old residual restores an intersection.
   This is an analytic control, not proof about an excavation equilibrium.

   cc -O2 -I PATCHED/src verify/riks_residual_floor.c -lm -o /tmp/arc-floor
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define ITG int
#define ITGFORMAT "d"
#define FORTRAN(A,B) A##_ B
#include "riks.h"
void writeriks_(ITG *step,ITG *inc,double *arc,double *factor,double *stiffness){}

static int check(double arc,double residual,int expect_failure){
  double load[2]={1.,0.},direction[2]={1.,0.},increment[2]={0.,0.};
  double predictor[2]={1.,0.},previous[2]={1.,0.},weight[2]={1.,1.};
  double correction[2]={0.,residual};
  Riks r={0};r.n=2;r.arc=arc;r.reference=load;r.direction=direction;
  r.increment=increment;r.predictor=predictor;r.previous=previous;r.weight=weight;
  riks_correct(&r,correction);
  if((r.failed!=0)!=expect_failure) return 1;
  if(expect_failure) return correction[0]!=0.||correction[1]!=0.;
  if(fabs(correction[1]-residual)>1e-14||
     fabs(hypot(correction[0],correction[1])-arc)>1e-14||
     fabs(r.stiffness-1.)>1e-14) return 2;
  return 0;
}

int main(void){
  if(check(.002,.001,0)) return 1;
  if(check(.0005,.001,1)) return 2;
  if(check(.00025,.001,1)) return 3;
  if(check(.00025,0.,0)) return 4;
  puts("Four positive-stiffness residual-floor controls pass.");
  return 0;
}
