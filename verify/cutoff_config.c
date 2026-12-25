/* Check actual process configuration under concurrent first material calls.
   gcc -DARCH=Linux -I PATCHED/src verify/cutoff_config.c PATCHED/src/mccutoff.c -lpthread -lm -o check
   CCX_MC_TCUT_RATIO=2.808D-1 ./check 2 0 .2808 1 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include "CalculiX.h"
void FORTRAN(mccutoffconfig,(double *,double *,ITG *,ITG *));
static double expected_absolute,expected_ratio;
static ITG expected_mode,expected_tangent;
static void *check(void *unused){
  int i;
  for(i=0;i<10000;i++){
    double absolute,ratio;ITG mode,tangent;
    FORTRAN(mccutoffconfig,(&absolute,&ratio,&mode,&tangent));
    if(mode!=expected_mode||tangent!=expected_tangent||
       fabs(absolute-expected_absolute)>1.e-14||fabs(ratio-expected_ratio)>1.e-14)
      return (void *)1;
  }
  return NULL;
}
int main(int argc,char **argv){
  int i;pthread_t threads[8];void *result;
  if(argc!=5) return 2;
  expected_mode=atoi(argv[1]);expected_absolute=atof(argv[2]);
  expected_ratio=atof(argv[3]);expected_tangent=atoi(argv[4]);
  for(i=0;i<8;i++) if(pthread_create(threads+i,NULL,check,NULL)) return 3;
  for(i=0;i<8;i++) if(pthread_join(threads[i],&result)||result) return 4;
  puts("80,000 actual configuration reads agree across concurrent first calls");
  return 0;
}
