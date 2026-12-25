/* Native SPOOLES entry-point regression, using captured sparse matrix/RHS data. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef int ITG;
#define USE_MT 1
#include "spooles.h"
int getSystemCPUs(void){long n=sysconf(_SC_NPROCESSORS_ONLN);return n>0?(int)n:1;}
static void read_exact(FILE *f,void *p,size_t n){if(fread(p,1,n,f)!=n){fputs("short fixture\n",stderr);exit(2);}}
typedef struct {int row;double value;} Entry;
static int order(const void *a,const void *b){return ((const Entry*)a)->row-((const Entry*)b)->row;}
int main(int argc,char **argv){
 if(argc!=5)return 2;
 int repeats=atoi(argv[3]);if(repeats<1)return 2;
 FILE *f=fopen(argv[1],"rb");if(!f)return 2;int h[4];read_exact(f,h,sizeof(h));
 int n=h[0],nz=h[1];if(n<1||nz<n||(h[2]!=0&&h[2]!=2)||h[3]!=1)return 2;
 int *row=malloc(nz*sizeof(int)),*column=malloc(nz*sizeof(int));
 double *values=malloc(nz*sizeof(double)),*rhs=malloc(n*sizeof(double)),*b=malloc(n*sizeof(double));
 read_exact(f,row,nz*sizeof(int));read_exact(f,column,nz*sizeof(int));read_exact(f,values,nz*sizeof(double));fclose(f);
 f=fopen(argv[2],"rb");if(!f)return 2;read_exact(f,rhs,n*sizeof(double));fclose(f);
 ITG *counts=calloc(n,sizeof(ITG)),*indices=malloc(nz*sizeof(ITG));
 double *diagonal=calloc(n,sizeof(double)),*off=malloc(2*nz*sizeof(double));
 for(int k=0;k<nz;k++){
  if(row[k]<0||column[k]<0||row[k]>=n||column[k]>=n)return 2;
  if(row[k]<column[k]){int swap=row[k];row[k]=column[k];column[k]=swap;}
  if(row[k]==column[k])diagonal[row[k]]=values[k];else counts[column[k]]++;
 }
 int *start=calloc(n+1,sizeof(int)),*next=calloc(n,sizeof(int));
 for(int i=0;i<n;i++){start[i+1]=start[i]+counts[i];next[i]=start[i];}
 Entry *entries=malloc(nz*sizeof(Entry));
 for(int k=0;k<nz;k++)if(row[k]!=column[k]){int j=next[column[k]]++;entries[j].row=row[k]+1;entries[j].value=values[k];}
 for(int c=0;c<n;c++)qsort(entries+start[c],counts[c],sizeof(Entry),order);
 for(int k=0;k<start[n];k++){indices[k]=entries[k].row;off[k]=entries[k].value;}
 ITG size=n,nnz=start[n],symmetry=h[2],inputformat=h[2]==2?1:0,nzs3=nnz;
 /* A positive row scaling preserves nonsingularity while exercising the full
    lower/upper storage and nonsymmetric production factorization path. */
 if(symmetry==2){
  for(int i=0;i<n;i++)diagonal[i]*=1.+.25*(i%7);
  for(int c=0;c<n;c++)for(int k=start[c];k<start[c+1];k++){
   double value=off[k];off[k]=value*(1.+.25*((indices[k]-1)%7));
   off[k+nnz]=value*(1.+.25*(c%7));
  }
 }double sigma=0.;
 f=fopen(argv[4],"wb");if(!f)return 2;int header[4]={n,repeats,2,0};fwrite(header,sizeof(int),4,f);
 for(int system=0;system<2;system++){
  ITG explicit=0;
  if(system)spooles_factor_rad(diagonal,off,NULL,NULL,&sigma,counts,indices,&size,&nnz,&symmetry,&inputformat,&explicit);
  else spooles_factor(diagonal,off,NULL,NULL,&sigma,counts,indices,&size,&nnz,&symmetry,&inputformat,&nzs3);
  for(int repeat=0;repeat<repeats;repeat++){
   memcpy(b,rhs,n*sizeof(double));
   if(system)spooles_solve_rad(b,&size);else spooles_solve(b,&size);
   fwrite(b,sizeof(double),n,f);
  }
  if(system)spooles_cleanup_rad();else spooles_cleanup();
 }
 fclose(f);free(row);free(column);free(values);free(rhs);free(b);free(counts);free(indices);free(diagonal);free(off);free(start);free(next);free(entries);
 return 0;
}
