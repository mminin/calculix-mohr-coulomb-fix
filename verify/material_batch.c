/* Batch the actual 32-bit Fortran material entry point; GPL-2.0-or-later.
   Identical input/state/packing conventions to material_point.py. */
#include <math.h>
#include <string.h>
void mohrcoulomb_full_(double*,double*,double*,double*,double*,double*,int*,double*,double*,int*,double*,double*,double*,int*,int*,int*,int*,double*,double*);
void mc_batch(int n,double *constants,double cohesion,double *strain,double *initial,
              double *stress,double *state,double *tangent,double *cutback){
  double table[802]={0};table[1]=cohesion;table[800]=1.;
  for(int p=0;p<n;p++){
    double packed[21]={0},skew[15]={0},beta[6]={0};
    double dt=1.,time=1.,total=0.,cut=1.;
    int command=1,elastic=0,element=1,point=1,nstate=7,mi[3]={1,3,1};
    mohrcoulomb_full_(constants,table,state+7*p,initial+7*p,packed,strain+6*p,&command,
      beta,stress+6*p,&elastic,&dt,&time,&total,&element,&point,&nstate,mi,&cut,skew);
    cutback[p]=cut;
    double *T=tangent+36*p;int k=0;
    for(int j=0;j<6;j++)for(int i=0;i<=j;i++)T[6*i+j]=T[6*j+i]=packed[k++];
    k=0;for(int j=1;j<6;j++)for(int i=0;i<j;i++){T[6*i+j]+=skew[k];T[6*j+i]-=skew[k++];}
  }
}
