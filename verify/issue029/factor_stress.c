/* Repeat the production factorization itself, not only solves with one factor.
   Usage: factor_stress MATRIX REPEATS. MATRIX: "n nz format", n diagonal values,
   then nz "row column value" entries holding both triangles (hex floats).
   Prints the number of factorizations whose solution violates the original
   equations: componentwise max|Ax-b| / max(|A||x|+|b|) > 1e-12. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
typedef int ITG;
#define USE_MT 1
#include "spooles.h"
int getSystemCPUs(void){long n=sysconf(_SC_NPROCESSORS_ONLN);return n>0?(int)n:1;}
int main(int argc,char **argv){
 int n,fmt,k,c,i,r,bad=0;long nz;double worst=0.,good=0.;
 if(argc!=3)return 2;
 FILE *f=fopen(argv[1],"r");int repeats=atoi(argv[2]);
 if(!f||repeats<1||fscanf(f,"%d %ld %d",&n,&nz,&fmt)!=3||n<1||nz<0||fmt!=0)return 2;
 double *d=malloc(n*sizeof(double)),*v=malloc((nz+1)*sizeof(double)),*au=malloc((nz+1)*sizeof(double));
 int *row=malloc((nz+1)*sizeof(int)),*col=malloc((nz+1)*sizeof(int));
 ITG *icol=calloc(n,sizeof(ITG)),*irow=malloc((nz+1)*sizeof(ITG));
 double *b=malloc(n*sizeof(double)),*x=malloc(n*sizeof(double)),*y=malloc(n*sizeof(double)),*z=malloc(n*sizeof(double));
 for(i=0;i<n;i++)if(fscanf(f,"%la",d+i)!=1)return 2;
 for(k=0;k<nz;k++)if(fscanf(f,"%d %d %la",row+k,col+k,v+k)!=3)return 2;
 fclose(f);
 ITG m=0;for(c=0;c<n;c++)for(k=0;k<nz;k++)if(col[k]==c&&row[k]>c){irow[m]=row[k]+1;au[m++]=v[k];icol[c]++;}
 ITG size=n,sym=0,in=0,nzs3=m;double sigma=0.;
 for(i=0;i<n;i++)b[i]=1.+(i*7919%101)/101.;
 for(r=0;r<repeats;r++){
  for(i=0;i<n;i++)x[i]=b[i];
  spooles_factor(d,au,NULL,NULL,&sigma,icol,irow,&size,&m,&sym,&in,&nzs3);
  spooles_solve(x,&size);spooles_cleanup();
  for(i=0;i<n;i++){y[i]=d[i]*x[i]-b[i];z[i]=fabs(d[i]*x[i])+fabs(b[i]);}
  for(k=0;k<nz;k++){y[row[k]]+=v[k]*x[col[k]];z[row[k]]+=fabs(v[k]*x[col[k]]);}
  double e=0.,s=0.;for(i=0;i<n;i++){if(!(fabs(y[i])<=e))e=fabs(y[i]);if(z[i]>s)s=z[i];}
  e/=s;if(!(e<=1e-12)){bad++;if(!(e<=worst))worst=e;}else if(e>good)good=e;
 }
 fprintf(stderr,"factorizations %d bad %d worst_bad %.3e worst_good %.3e\n",repeats,bad,worst,good);
 return bad?1:0;
}
