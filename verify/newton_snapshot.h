/* Read-only small-strain Newton snapshots; GPL-2.0-or-later.
   Included only in a separate diagnostic binary by newton_snapshot.py. */
#include <sys/stat.h>
#include <errno.h>
#include <string.h>
#ifndef MD_STOP
#define MD_STOP 1
#endif
typedef struct {
  ITG step,inc,it,attempt,nk,ne,nkon,mt,mint,nstate,nmat,ncmat,ntmat,npmat;
  ITG matstride,n,nnz,nstorage,upper,iprestr,nasym;
  double time,theta,dtheta;
} MDDim;
static char md_directory[1024];
static ITG md_active=0,md_n=0,md_iteration=0;
static void md_write(const char *name,const void *data,size_t count,size_t size){
  char path[1200];FILE *file;
  snprintf(path,sizeof(path),"%s/%s",md_directory,name);
  file=fopen(path,"wb");
  if(!file||fwrite(data,size,count,file)!=count||fclose(file)){
    fprintf(stderr,"diagnostic write failed: %s\n",path);exit(201);
  }
}
static void md_before(const MDDim *d,const double *ad,const double *au,
  const ITG *jq,const ITG *irow,const double *rhs,const double *co,
  const ITG *kon,const ITG *ipkon,const char *lakon,const ITG *nactdof,
  const ITG *ielmat,const double *elcon,const ITG *nelcon,
  const double *plicon,const ITG *nplicon,const double *prestr,
  const double *xstateini,const double *xstate,const double *sti,
  const double *xstiff,const double *vold){
  const char *root=getenv("CCX_DIAG_DIR");char path[1200];FILE *meta;
  md_active=0;
  if(!root||d->step!=MD_STEP||d->inc!=MD_INCREMENT||d->attempt!=MD_ATTEMPT-1||d->it<MD_FIRST||d->it>MD_LAST) return;
  if(snprintf(md_directory,sizeof(md_directory),"%s/s%ld-i%ld-a%ld-n%ld",root,
      (long)d->step,(long)d->inc,(long)d->attempt+1,(long)d->it)>=(int)sizeof(md_directory)) exit(201);
  if(mkdir(md_directory,0755)){
    fprintf(stderr,"cannot create fresh snapshot directory: %s\n",md_directory);
    exit(201);
  }
  md_write("ad.bin",ad,d->n,sizeof(double));
  md_write("au.bin",au,(d->nasym?2:1)*(size_t)d->nstorage,sizeof(double));
  md_write("jq.bin",jq,(size_t)d->n+1,sizeof(ITG));
  md_write("irow.bin",irow,d->nnz,sizeof(ITG));
  md_write("rhs.bin",rhs,d->n,sizeof(double));
  md_write("co.bin",co,(size_t)3*d->nk,sizeof(double));
  md_write("kon.bin",kon,d->nkon,sizeof(ITG));
  md_write("ipkon.bin",ipkon,d->ne,sizeof(ITG));
  md_write("lakon.bin",lakon,(size_t)8*d->ne,sizeof(char));
  md_write("nactdof.bin",nactdof,(size_t)d->mt*d->nk,sizeof(ITG));
  md_write("ielmat.bin",ielmat,(size_t)d->matstride*d->ne,sizeof(ITG));
  md_write("elcon.bin",elcon,(size_t)(d->ncmat+1)*d->ntmat*d->nmat,sizeof(double));
  md_write("nelcon.bin",nelcon,(size_t)2*d->nmat,sizeof(ITG));
  md_write("plicon.bin",plicon,(size_t)(2*d->npmat+1)*d->ntmat*d->nmat,sizeof(double));
  md_write("nplicon.bin",nplicon,(size_t)(d->ntmat+1)*d->nmat,sizeof(ITG));
  if(d->iprestr) md_write("prestr.bin",prestr,(size_t)6*d->mint*d->ne,sizeof(double));
  md_write("xstateini.bin",xstateini,(size_t)d->nstate*d->mint*d->ne,sizeof(double));
  md_write("xstate.bin",xstate,(size_t)d->nstate*d->mint*d->ne,sizeof(double));
  md_write("sti.bin",sti,(size_t)6*d->mint*d->ne,sizeof(double));
  md_write("xstiff.bin",xstiff,(size_t)42*d->mint*d->ne,sizeof(double));
  md_write("vold.bin",vold,(size_t)d->mt*d->nk,sizeof(double));
  snprintf(path,sizeof(path),"%s/meta.json",md_directory);meta=fopen(path,"w");if(!meta) exit(201);
  fprintf(meta,"{\n\"schema\":1,\"itg_bytes\":%zu,\"step\":%ld,\"inc\":%ld,\"iteration\":%ld,\"attempt\":%ld,\n",
          sizeof(ITG),(long)d->step,(long)d->inc,(long)d->it,(long)d->attempt+1);
  fprintf(meta,"\"nk\":%ld,\"ne\":%ld,\"nkon\":%ld,\"mt\":%ld,\"mint\":%ld,\"nstate\":%ld,\n",
          (long)d->nk,(long)d->ne,(long)d->nkon,(long)d->mt,(long)d->mint,(long)d->nstate);
  fprintf(meta,"\"nmat\":%ld,\"ncmat\":%ld,\"ntmat\":%ld,\"npmat\":%ld,\"matstride\":%ld,\n",
          (long)d->nmat,(long)d->ncmat,(long)d->ntmat,(long)d->npmat,(long)d->matstride);
  fprintf(meta,"\"n\":%ld,\"nnz\":%ld,\"nstorage\":%ld,\"upper\":%ld,\"nasym\":%ld,\"iprestr\":%ld,\"time\":%.17g\n}\n",
          (long)d->n,(long)d->nnz,(long)d->nstorage,(long)d->upper,(long)d->nasym,(long)d->iprestr,d->time);
  if(fclose(meta)) exit(201);
  double loads[3]={d->theta,d->dtheta,d->theta+d->dtheta};
  md_write("load_fraction.bin",loads,3,sizeof(double));
  md_active=1;md_n=d->n;md_iteration=d->it;
  printf("Saved actual pre-solve Newton snapshot %s\n",md_directory);fflush(stdout);
}
static void md_after(const double *correction){
  if(md_active){ md_write("correction.bin",correction,md_n,sizeof(double));
    if(MD_STOP&&md_iteration==MD_LAST){
      printf("Intentional diagnostic stop after complete Newton snapshot; not solve acceptance.\n");fflush(stdout);exit(86);
    } }
}
