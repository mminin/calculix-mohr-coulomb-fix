/* Private, bounded original-law residual continuation. GPL-2.0-or-later.
   Requires CalculiX's ITG and recoverable SPOOLES interface declarations.
   External forces, material constants and accepted history are never changed. */
#ifndef CCX_NATIVE_RESIDUAL_ARC_H
#define CCX_NATIVE_RESIDUAL_ARC_H
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>

enum { NARC_WARM, NARC_ARC, NARC_FINAL };
enum { NARC_NO_TRIAL, NARC_CORRECTOR, NARC_POSITION };
typedef struct {
  int active, initialized, phase, pending, retry, iterations, backs, arcs;
  int ready, failed, evaluations, limit, schur_solves, bordered_solves;
  long step, increment;
  size_t n, nu, nh, nc;
  double load, curve_load, predicted_load, tangent_load, direction_load;
  double base_load, alpha, ds, scale2, force_tolerance, fixed_force_tolerance, started;
  long double base_merit;
  double *origin, *reference, *weight, *curve, *tangent, *predictor;
  double *base, *direction, *current, *work, *history, *constants;
} NativeArc;

static inline int narc_requested(void){
  const char *v=getenv("CCX_MC_RESIDUAL_ARC");return v&&strcmp(v,"1")==0;
}
static inline void narc_error(const char *message){
  fprintf(stderr," *ERROR in native residual arc: %s\n",message);fflush(stderr);exit(201);
}
static inline double narc_now(void){
  struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))narc_error("monotonic clock failed");
  return (double)t.tv_sec+1.e-9*t.tv_nsec;
}
static inline double *narc_array(size_t n){
  double *p;if(!n||n>SIZE_MAX/sizeof(double))narc_error("invalid allocation size");
  p=calloc(n,sizeof(double));if(!p)narc_error("allocation failed");return p;
}
static inline void narc_release(NativeArc *s){
  free(s->origin);free(s->reference);free(s->weight);free(s->curve);
  free(s->tangent);free(s->predictor);free(s->base);free(s->direction);
  free(s->current);free(s->work);free(s->history);free(s->constants);
  s->origin=s->reference=s->weight=s->curve=s->tangent=s->predictor=NULL;
  s->base=s->direction=s->current=s->work=s->history=s->constants=NULL;
  s->active=0;s->initialized=0;
}
static inline void narc_begin(NativeArc *s,long step,long increment,size_t n,
  size_t nu,const double *history,size_t nh,const double *constants,size_t nc){
  int used=(s->step==step&&s->increment==increment)?s->evaluations:0;
  double start=(s->step==step&&s->increment==increment)?s->started:narc_now();
  const char *option=getenv("CCX_MC_ARC_MAX_EVALUATIONS");char *end;long limit=4000;
  if(s->active)narc_error("previous attempt still active");
  if(!n||n>2000||!nu||!nh||!nc)narc_error("requires a small supported model");
  if(option){errno=0;limit=strtol(option,&end,10);
    if(errno||!*option||*end||limit<1||limit>100000)narc_error("invalid evaluation budget");}
  narc_release(s);memset(s,0,sizeof(*s));
  s->step=step;s->increment=increment;s->evaluations=used;s->started=start;
  s->limit=(int)limit;s->n=n;s->nu=nu;s->nh=nh;s->nc=nc;
  s->origin=narc_array(n);s->reference=narc_array(n);s->weight=narc_array(n);
  s->curve=narc_array(n);s->tangent=narc_array(n);s->predictor=narc_array(n);
  s->base=narc_array(n);s->direction=narc_array(n);s->current=narc_array(n);
  s->work=narc_array(n);s->history=narc_array(nh);s->constants=narc_array(nc);
  memcpy(s->history,history,nh*sizeof(double));memcpy(s->constants,constants,nc*sizeof(double));
  s->phase=NARC_WARM;s->load=.1;s->active=1;
}
static inline void narc_check(const NativeArc *s,const double *history,const double *constants){
  if(s->active&&(memcmp(s->history,history,s->nh*sizeof(double))||
                memcmp(s->constants,constants,s->nc*sizeof(double))))
    narc_error("accepted history or material constants changed");
}
static inline void narc_count(NativeArc *s,const double *history,const double *constants){
  if(!s->active)return;
  narc_check(s,history,constants);
  if(++s->evaluations>s->limit)narc_error("evaluation budget exhausted");
  if(narc_now()-s->started>180.)narc_error("180-second increment bound exhausted");
}
static inline long double narc_norm2(const NativeArc *s,const double *u){
  size_t j;long double value=0.;
  for(j=0;j<s->n;j++)value+=(long double)s->weight[j]*u[j]*u[j];
  return value;
}
static inline long double narc_dot(const NativeArc *s,const double *u,double l,
                                  const double *v,double k){
  size_t j;long double value=(long double)s->scale2*l*k;
  for(j=0;j<s->n;j++)value+=(long double)s->weight[j]*u[j]*v[j];
  return value;
}
static inline void narc_current(NativeArc *s,const double *u,const ITG *inverse){
  size_t j;for(j=0;j<s->n;j++){
    if(inverse[j]<0||(size_t)inverse[j]>=s->nu)narc_error("invalid free-equation map");
    s->current[j]=u[inverse[j]];
    if(!isfinite(s->current[j]))narc_error("nonfinite displacement");
  }
}
static inline double narc_residual(const NativeArc *s,const double *fext,
                                  const double *f,int virtual_force,double *out){
  size_t j;double maximum=0.;
  for(j=0;j<s->n;j++){
    double r=fext[j]-f[j]-(virtual_force?(1.-s->load)*s->reference[j]:0.);
    if(!isfinite(r))return INFINITY;
    if(out)out[j]=r;
    maximum=fmax(maximum,fabs(r));
  }
  return maximum;
}
static inline long double narc_gauge(const NativeArc *s){
  size_t j;long double g=(long double)s->scale2*s->tangent_load*(s->load-s->predicted_load);
  for(j=0;j<s->n;j++)g+=(long double)s->weight[j]*s->tangent[j]*(s->current[j]-s->predictor[j]);
  return g;
}
static inline long double narc_merit(NativeArc *s,const double *fext,const double *f){
  size_t j;long double value=0.;
  if(!isfinite(narc_residual(s,fext,f,1,s->work)))return INFINITY;
  for(j=0;j<s->n;j++)value+=(long double)s->work[j]*s->work[j]/
                                  (s->phase==NARC_ARC?s->weight[j]:1.);
  if(s->phase==NARC_ARC){long double g=narc_gauge(s);value+=g*g;}
  return value;
}

/* Fast bordered solve using one K factorization and two right hand sides.
   Verify the complete bordered equations; singular/poor Schur solves fall
   back to the explicit border below. All algebra uses dimensionless coordinates. */
static int narc_schur(NativeArc *s,const double *ad,const double *au,
  const ITG *icol,const ITG *irow,ITG nz,ITG upper,ITG nasym,
  const double *rhs,double bottom,double *out,double *load_out){
  ITG j,k,old=0,n=(ITG)s->n,symmetry=nasym?2:0,format=nasym?1:0;
  ITG *columns=calloc(s->n,sizeof(ITG)),*rows=calloc((size_t)(nz?nz:1),sizeof(ITG));
  double *diagonal=narc_array(s->n),*off=narc_array((size_t)2*(nz?nz:1));
  double *part=narc_array(s->n),*direction=narc_array(s->n),zero=0.,root_scale=sqrt(s->scale2);
  long double *error=calloc(s->n,sizeof(long double)),denominator,numerator,denom_size;
  long double maximum=0.,right_scale=fabsl((long double)bottom/root_scale),lambda=0.;int ok;
  if(!columns||!rows||!error)narc_error("Schur allocation failed");
  for(j=0;j<n;j++){
    double weight=sqrt(s->weight[j]);
    if(icol[j]<0||icol[j]>nz-old)narc_error("invalid native sparse column");
    diagonal[j]=ad[j]/s->weight[j];columns[j]=icol[j];
    part[j]=rhs[j]/weight/root_scale;direction[j]=s->reference[j]/weight/root_scale;
    right_scale=fmaxl(right_scale,fabsl(part[j]));
    for(k=0;k<icol[j];k++,old++){
      double row_weight;
      if(irow[old]<=j+1||irow[old]>n)narc_error("invalid native sparse row");
      row_weight=sqrt(s->weight[irow[old]-1]);rows[old]=irow[old];
      off[old]=au[old]/weight/row_weight;
      off[nz+old]=(nasym?au[upper+old]:au[old])/weight/row_weight;
    }
  }
  if(old!=nz)narc_error("native Schur sparse extent mismatch");
  ok=spooles_factor_try(diagonal,off,diagonal,off,&zero,columns,rows,&n,&nz,&symmetry,&format,&nz);
  if(ok){
    spooles_solve(part,&n);spooles_solve(direction,&n);spooles_cleanup();
    denominator=(long double)root_scale*s->tangent_load;denom_size=fabsl(denominator);
    numerator=(long double)bottom/root_scale;
    for(j=0;j<n;j++){
      long double gauge=(long double)sqrt(s->weight[j])*s->tangent[j];
      if(!isfinite(part[j])||!isfinite(direction[j]))ok=0;
      denominator+=gauge*direction[j];denom_size+=fabsl(gauge*direction[j]);
      numerator-=gauge*part[j];
    }
    if(fabsl(denominator)<=128.*DBL_EPSILON*denom_size)ok=0;
    if(ok){lambda=numerator/denominator;if(!isfinite(lambda))ok=0;}
    if(ok){
      long double gauge_error=(long double)root_scale*s->tangent_load*lambda-bottom/root_scale;
      for(j=0;j<n;j++){
        double weight=sqrt(s->weight[j]);
        part[j]=(double)((long double)part[j]+lambda*direction[j]);
        gauge_error+=(long double)weight*s->tangent[j]*part[j];
        error[j]=(long double)diagonal[j]*part[j]-
          (long double)s->reference[j]/weight/root_scale*lambda-rhs[j]/weight/root_scale;
      }
      old=0;
      for(j=0;j<n;j++)for(k=0;k<icol[j];k++,old++){
        ITG row=rows[old]-1;
        error[row]+=(long double)off[old]*part[j];
        error[j]+=(long double)off[nz+old]*part[row];
      }
      maximum=fabsl(gauge_error);
      for(j=0;j<n;j++)maximum=fmaxl(maximum,fabsl(error[j]));
      if(!isfinite(maximum)||maximum>1.e-9L*fmaxl(right_scale,1.e-100L))ok=0;
      if(ok){
        for(j=0;j<n;j++){
          out[j]=part[j]*root_scale/sqrt(s->weight[j]);
          if(!isfinite(out[j]))ok=0;
        }
        *load_out=(double)lambda;
      }
    }
  }
  free(columns);free(rows);free(diagonal);free(off);free(part);free(direction);free(error);
  return ok;
}

/* Native sparse storage: lower triangle at au[0:nz], upper at au[upper:].
   Add a full last row/column for [K -R0; D*t scale2*tl]. Work on copies. */
static int narc_linear(NativeArc *s,const double *ad,const double *au,
  const ITG *icol,const ITG *irow,ITG nz,ITG upper,ITG nasym,int bordered,
  const double *rhs,double bottom,double *out,double *load_out){
  ITG j,k,old=0,next=0,n=(ITG)s->n+bordered,nnz=nz+(bordered?(ITG)s->n:0);
  ITG symmetry=bordered||nasym?2:0,format=bordered||nasym?1:0,*columns,*rows;
  double *diagonal,*off,*part,zero=0.,root_scale;int ok;
  if(nz<0||upper<nz||s->n>INT_MAX-1||nz>(INT_MAX-n)/2-(ITG)s->n)
    narc_error("sparse extent exceeds SPOOLES capacity");
  if(!isfinite(s->scale2)||s->scale2<=0.)narc_error("invalid continuation force scale");
  for(j=0;j<(ITG)s->n;j++)if(!isfinite(ad[j])||!isfinite(rhs[j])||
      !isfinite(s->weight[j])||s->weight[j]<=0.)narc_error("invalid tangent or continuation metric");
  if(bordered&&narc_schur(s,ad,au,icol,irow,nz,upper,nasym,rhs,bottom,out,load_out)){
    s->schur_solves++;return 1;
  }
  if(bordered)s->bordered_solves++;
  columns=calloc((size_t)n,sizeof(ITG));rows=calloc((size_t)(nnz?nnz:1),sizeof(ITG));
  diagonal=narc_array(n);off=narc_array((size_t)2*(nnz?nnz:1));part=narc_array(n);
  if(!columns||!rows)narc_error("sparse allocation failed");
  if(!isfinite(s->scale2)||s->scale2<=0.)narc_error("invalid continuation force scale");
  root_scale=sqrt(s->scale2);
  for(j=0;j<(ITG)s->n;j++){
    if(!isfinite(ad[j])||!isfinite(rhs[j]))narc_error("nonfinite tangent or right hand side");
    if(!isfinite(s->weight[j])||s->weight[j]<=0.)narc_error("invalid continuation metric");
  }
  for(j=0;j<(ITG)s->n;j++){
    double root_weight=sqrt(s->weight[j]);
    if(icol[j]<0||icol[j]>nz-old)narc_error("invalid native sparse column");
    /* Congruent coordinate/force scaling keeps the bordered solve well
       conditioned under changes of force and displacement units. */
    diagonal[j]=ad[j]/s->weight[j];columns[j]=icol[j];part[j]=rhs[j]/root_weight/root_scale;
    for(k=0;k<icol[j];k++,old++,next++){
      double row_weight;
      if(irow[old]<=j+1||irow[old]>(ITG)s->n)narc_error("invalid native sparse row");
      row_weight=sqrt(s->weight[irow[old]-1]);
      rows[next]=irow[old];off[next]=au[old]/root_weight/row_weight;
      off[nnz+next]=(nasym?au[upper+old]:au[old])/root_weight/row_weight;
      if(!isfinite(off[next])||!isfinite(off[nnz+next]))narc_error("nonfinite native tangent");
    }
    if(bordered){
      columns[j]++;rows[next]=n;off[next]=root_weight*s->tangent[j];
      off[nnz+next]=-s->reference[j]/root_weight/root_scale;next++;
    }
  }
  if(old!=nz||next!=nnz)narc_error("native sparse count mismatch");
  if(bordered){diagonal[n-1]=root_scale*s->tangent_load;part[n-1]=bottom/root_scale;}
  ok=spooles_factor_try(diagonal,off,diagonal,off,&zero,columns,rows,&n,&nnz,&symmetry,&format,&nnz);
  if(ok){
    spooles_solve(part,&n);spooles_cleanup();
    for(j=0;j<n;j++)if(!isfinite(part[j]))ok=0;
    if(ok){
      for(j=0;j<(ITG)s->n;j++){
        out[j]=part[j]*root_scale/sqrt(s->weight[j]);
        if(!isfinite(out[j]))ok=0;
      }
      *load_out=bordered?part[n-1]:0.;
    }
  }
  free(columns);free(rows);free(diagonal);free(off);free(part);return ok;
}
static inline void narc_position(NativeArc *s,const double *target,double load,
                                 double *rhs){
  size_t j;for(j=0;j<s->n;j++)rhs[j]=target[j]-s->current[j];
  s->load=load;s->pending=NARC_POSITION;
}
static inline void narc_predict(NativeArc *s,double *rhs){
  size_t j;for(j=0;j<s->n;j++)s->predictor[j]=s->curve[j]+s->ds*s->tangent[j];
  s->predicted_load=s->curve_load+s->ds*s->tangent_load;
  narc_position(s,s->predictor,s->predicted_load,rhs);s->iterations=0;s->retry=0;
}
static inline void narc_stage_failure(NativeArc *s,double *rhs){
  if(s->phase==NARC_WARM){
    s->load*=.5;s->iterations=0;
    if(s->load>=1.e-6){narc_position(s,s->origin,s->load,rhs);return;}
  }else if(s->phase==NARC_ARC){
    s->ds*=.5;
    if(s->ds>=1.e-6*sqrt(s->scale2)){
      printf(" native residual arc: retrying virtual arc with length %.12g; no increment accepted\n",s->ds);
      narc_predict(s,rhs);return;
    }
  }
  s->failed=1;s->ready=0;memset(rhs,0,s->n*sizeof(double));
  printf(" native residual arc: trial failed; original forces retained for native cutback\n");
}

static int narc_solve(NativeArc *s,const double *ad,const double *au,
  const ITG *icol,const ITG *irow,ITG nz,ITG upper,ITG nasym,double *rhs,
  const double *fext,const double *f,const double *u,const ITG *inverse,double native_bound,double qa){
  size_t j;double residual,extra=0.;long double length;int converged;
  narc_current(s,u,inverse);s->ready=0;
  if(!s->initialized){
    double largest=0.,force=0.;long double scale=0.;
    for(j=0;j<s->n;j++)largest=fmax(largest,fabs(ad[j]));
    if(!(largest>0.)||!isfinite(largest))narc_error("zero or invalid initial stiffness metric");
    for(j=0;j<s->n;j++){
      s->origin[j]=s->curve[j]=s->current[j];s->reference[j]=rhs[j];
      s->weight[j]=fmax(fabs(ad[j]),64.*DBL_EPSILON*largest);
      force=fmax(force,fmax(fabs(fext[j]),fabs(f[j])));
      scale+=(long double)rhs[j]*rhs[j]/s->weight[j];
    }
    s->scale2=(double)scale;s->fixed_force_tolerance=1.e-10*force;s->initialized=1;
  }
  if(!isfinite(qa)||qa<0.){s->failed=1;memset(rhs,0,s->n*sizeof(double));return 0;}
  s->force_tolerance=fmax(s->fixed_force_tolerance,64.*DBL_EPSILON*qa);
  if(s->retry){
    s->alpha*=.5;
    /* A stalled corrector cuts the arc instead of spending many native
       assemblies on vanishing line-search steps. */
    if(++s->backs>=(s->phase==NARC_ARC?8:24)){s->retry=0;narc_stage_failure(s,rhs);return 0;}
    for(j=0;j<s->n;j++)s->work[j]=s->base[j]+s->alpha*s->direction[j];
    narc_position(s,s->work,s->base_load+s->alpha*s->direction_load,rhs);
    s->pending=NARC_CORRECTOR;s->retry=0;return 0;
  }
  residual=narc_residual(s,fext,f,1,s->work);
  converged=isfinite(residual)&&residual<=s->force_tolerance;
  if(s->phase==NARC_ARC)converged=converged&&fabsl(narc_gauge(s))<=1.e-8*s->ds;
  if(s->phase==NARC_FINAL&&converged&&residual<=native_bound){
    printf(" native residual arc: original-force root eligible; evaluations %d arcs %d Schur %d bordered %d\n",
           s->evaluations,s->arcs,s->schur_solves,s->bordered_solves);
    s->ready=1;memset(rhs,0,s->n*sizeof(double));s->pending=NARC_POSITION;return 1;
  }
  /* An already equilibrated original state needs no virtual-force path. */
  if(s->phase==NARC_WARM&&narc_residual(s,fext,f,0,NULL)<=s->force_tolerance){
    s->phase=NARC_FINAL;s->load=1.;memset(rhs,0,s->n*sizeof(double));
    s->pending=NARC_POSITION;return 0;
  }
  if(converged&&s->phase==NARC_WARM){
    if(!narc_linear(s,ad,au,icol,irow,nz,upper,nasym,0,s->reference,0.,s->tangent,&extra)){
      narc_stage_failure(s,rhs);return 0;}
    s->tangent_load=1.;length=sqrtl(narc_dot(s,s->tangent,1.,s->tangent,1.));
    if(!(length>0.)||!isfinite(length))narc_error("invalid initial arc direction");
    for(j=0;j<s->n;j++)s->tangent[j]/=(double)length;
    s->tangent_load/=(double)length;
    memcpy(s->curve,s->current,s->n*sizeof(double));s->curve_load=s->load;
    s->ds=.05*sqrt(s->scale2);s->phase=NARC_ARC;
    printf(" native residual arc: virtual warm root %.12g; original material law retained\n",s->load);
    narc_predict(s,rhs);return 0;
  }
  if(converged&&s->phase==NARC_ARC){
    if(++s->arcs>1200){narc_stage_failure(s,rhs);s->failed=1;return 0;}
    if((s->curve_load-1.)*(s->load-1.)<=0.){
      double fraction=(1.-s->curve_load)/(s->load-s->curve_load);
      for(j=0;j<s->n;j++)s->work[j]=s->curve[j]+fraction*(s->current[j]-s->curve[j]);
      s->phase=NARC_FINAL;s->iterations=0;narc_position(s,s->work,1.,rhs);
      printf(" native residual arc: removing balancing force; original-force correction required\n");return 0;
    }
    memset(s->work,0,s->n*sizeof(double));
    if(!narc_linear(s,ad,au,icol,irow,nz,upper,nasym,1,s->work,1.,s->direction,&extra)){
      narc_stage_failure(s,rhs);return 0;}
    length=sqrtl(narc_dot(s,s->direction,extra,s->direction,extra));
    if(!(length>0.)||!isfinite(length))narc_error("invalid arc tangent");
    for(j=0;j<s->n;j++)s->direction[j]/=(double)length;
    extra/=(double)length;
    if(narc_dot(s,s->direction,extra,s->tangent,s->tangent_load)<0.){
      for(j=0;j<s->n;j++)s->direction[j]=-s->direction[j];
      extra=-extra;}
    memcpy(s->tangent,s->direction,s->n*sizeof(double));s->tangent_load=extra;
    memcpy(s->curve,s->current,s->n*sizeof(double));s->curve_load=s->load;
    if(s->iterations<4)s->ds=fmin(.25*sqrt(s->scale2),1.5*s->ds);
    else if(s->iterations>10)s->ds*=.5;
    if(s->arcs%20==0)printf(" native residual arc: virtual arc %d fraction %.12g length %.12g evaluations %d Schur %d bordered %d; no increment accepted\n",s->arcs,s->load,s->ds,s->evaluations,s->schur_solves,s->bordered_solves);
    narc_predict(s,rhs);return 0;
  }
  if(s->iterations>=30){narc_stage_failure(s,rhs);return 0;}
  narc_residual(s,fext,f,1,s->work);
  if(!narc_linear(s,ad,au,icol,irow,nz,upper,nasym,s->phase==NARC_ARC,
      s->work,s->phase==NARC_ARC?-(double)narc_gauge(s):0.,s->direction,&extra)){
    narc_stage_failure(s,rhs);return 0;}
  /* Balance the load coordinate with the initial native Newton compliance.
     This keeps the diagonal metric invariant under consistent unit changes. */
  if(s->phase==NARC_WARM&&s->iterations==0&&s->curve_load==0.){
    length=narc_norm2(s,s->direction)/(s->load*s->load);
    printf(" native residual arc: initial metric residual %.12g compliance %.12Lg direction %.12g tolerance %.12g\n",s->scale2,length,narc_residual(s,fext,f,0,NULL),s->force_tolerance);
    s->scale2=fmax(s->scale2,(double)length);
  }
  s->base_merit=narc_merit(s,fext,f);s->base_load=s->load;s->direction_load=extra;
  memcpy(s->base,s->current,s->n*sizeof(double));s->alpha=1.;s->backs=0;
  for(j=0;j<s->n;j++)rhs[j]=s->direction[j];
  s->load+=extra;s->pending=NARC_CORRECTOR;return 0;
}
static inline void narc_after(NativeArc *s,const double *fext,const double *f,
                              const double *u,const ITG *inverse,int material_failed,double qa){
  long double merit;double residual;
  if(!s->active)return;
  if(material_failed||!isfinite(qa)||qa<0.){s->failed=1;s->ready=0;return;}
  s->force_tolerance=fmax(s->fixed_force_tolerance,64.*DBL_EPSILON*qa);
  narc_current(s,u,inverse);
  if(s->ready&&(s->load!=1.||narc_residual(s,fext,f,0,NULL)>s->force_tolerance))s->ready=0;
  if(s->pending==NARC_CORRECTOR){
    merit=narc_merit(s,fext,f);residual=narc_residual(s,fext,f,1,NULL);
    if(!isfinite(merit)||
       (merit>(1.-1.e-4*s->alpha)*s->base_merit&&
        !(residual<=s->force_tolerance&&
          (s->phase!=NARC_ARC||fabsl(narc_gauge(s))<=1.e-8*s->ds))))s->retry=1;
    else s->iterations++;
  }
  s->pending=NARC_NO_TRIAL;
}
#endif
