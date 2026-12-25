/* Private diagnostic helpers: a seed must bind to an identical native capture.
   No installed solver includes this header. Fail before touching the live
   correction if a capture differs, a file is truncated or a seed is nonfinite. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static int bound_seed_enabled(const char *name){
  const char *value=getenv(name);
  return value&&strcmp(value,"1")==0;
}

static int bound_seed_equal(const char *a,const char *b){
  FILE *fa=fopen(a,"rb"),*fb=fopen(b,"rb");
  unsigned char x[8192],y[8192];size_t na,nb;int same=1;
  if(!fa||!fb){if(fa)fclose(fa);if(fb)fclose(fb);return 0;}
  do{
    na=fread(x,1,sizeof(x),fa);nb=fread(y,1,sizeof(y),fb);
    if(na!=nb||memcmp(x,y,na)){same=0;break;}
  }while(na==sizeof(x));
  if(ferror(fa)||ferror(fb))same=0;
  if(fclose(fa))same=0;
  if(fclose(fb))same=0;
  return same;
}

static int bound_seed_read(const char *path,size_t count,double *correction){
  FILE *f;double *temporary;size_t i;int valid=1;
  if(!count||count>SIZE_MAX/sizeof(double))return 0;
  temporary=malloc(count*sizeof(double));if(!temporary)return 0;
  f=fopen(path,"rb");if(!f){free(temporary);return 0;}
  if(fread(temporary,sizeof(double),count,f)!=count||fgetc(f)!=EOF||ferror(f))valid=0;
  if(fclose(f))valid=0;
  if(valid)for(i=0;i<count;i++)if(!isfinite(temporary[i])){valid=0;break;}
  if(valid)memcpy(correction,temporary,count*sizeof(double));
  free(temporary);return valid;
}
