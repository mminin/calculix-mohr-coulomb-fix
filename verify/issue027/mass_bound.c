/* Independent scalar unloading stability and native sparse-row controls. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int ITG;
#define ITGFORMAT "d"
#include "relaxation.h"

static double unload(Relax *r){
  double displacement=0.,force;
  for(int step=0;step<2000;step++){
    force=.5-1.2-400.*displacement;
    if(fabs(force)<5.e-9) break;
    relax_velocity(r,&force);
    displacement+=force;
    if(fabs(displacement)>1.e30) break;
  }
  return displacement;
}

int main(int argc,char **argv){
  const ITG jq[2]={1,1},irow[1]={1};
  double elastic[1]={400.},plastic[1]={10.},off[1]={0.};
  Relax r={0};r.n=1;r.alpha=.8;r.vel=calloc(1,sizeof(double));
  if(argc>1){
    if(!strcmp(argv[1],"zero-elastic"))elastic[0]=0.;
    relax_masses(&r,elastic,off,jq,irow,0,0);
    if(!strcmp(argv[1],"nan-current"))plastic[0]=NAN;
    relax_enlarge_masses(&r,plastic,off,jq,irow,0,0);
    return 0;
  }
  relax_masses(&r,plastic,off,jq,irow,0,0);
  assert(fabs(unload(&r))>1.e6); /* old mass is unstable for elastic unloading */
  free(r.mass);r.mass=NULL;r.vel[0]=0.;
  relax_masses(&r,elastic,off,jq,irow,0,0);
  relax_enlarge_masses(&r,plastic,off,jq,irow,0,0);
  assert(fabs(unload(&r)+.00175)<1.e-10);
  plastic[0]=0.;r.vel[0]=0.;
  relax_enlarge_masses(&r,plastic,off,jq,irow,0,0);
  assert(r.mass[0]>0. && fabs(unload(&r)+.00175)<1.e-10);
  relax_free(&r);

  /* Actual nonsymmetric matrix [[400,-20],[60,300]], packed by lower column. */
  Relax a={0};a.n=2;a.alpha=.8;
  const ITG ajq[3]={1,2,2},arow[1]={2};
  const double diagonal[2]={400.,300.},entries[2]={60.,-20.};
  relax_masses(&a,diagonal,entries,ajq,arow,1,1);
  assert(fabs(a.mass[0]-.495*420.)<1.e-12);
  assert(fabs(a.mass[1]-.495*360.)<1.e-12);
  relax_free(&a);
  puts("PASS: unstable old scalar mass, stable elastic bound, zero plastic row, asymmetric row bounds");
  return 0;
}
