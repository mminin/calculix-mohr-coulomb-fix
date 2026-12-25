/* Explicit dynamic relaxation for nonlinear static steps (*STATIC,RELAXATION), GPL-2.0-or-later.

   Each increment is solved without a factorization: starting from the converged state of the previous
   increment, nodes move under their unbalanced force with stiffness-proportional fictitious masses
   (unit pseudo time step) and local non-viscous damping, F_d = -alpha |F| sign(v) (Cundall). Masses bound
   both the current tangent and the Mohr-Coulomb elastic unloading stiffness; a plastic tangent alone
   can be too small when an element unloads, especially after restarting a split step (issue 027). The material
   is evaluated from the increment-start state at every pseudo-step, so a converged increment satisfies
   the same discrete equations as a converged Newton increment. Equilibrium: largest unbalanced equation
   force over the mean absolute internal equation force below RATIO. If STEPS pseudo-steps do not reach
   it, the equation velocities (the mechanism) are written to jobname.relax and a cutback is requested. The
   request is re-applied just before checkconvergence (relax.failed), because the regular results call after the
   solve recomputes qa[2]: an increment without equilibrium is never accepted, and failed attempts end in
   CalculiX's cutback limits (issue 027). */
#ifndef CCX_RELAXATION_H
#define CCX_RELAXATION_H

typedef struct {
  ITG active,n,maxsteps,steps,total,increments,failed,mass_increment,mass_attempt;
  double alpha,tol,ratio,*mass,*vel;
} Relax;

void relax_get_config(ITG *active,double *alpha,double *ratio,ITG *steps);

static void relax_error(const char *message){
  fprintf(stderr,"\n *ERROR in STATIC,RELAXATION: %s\n",message);
  exit(201);
}

static void relax_start(Relax *r,ITG n){
  if(n<=0) relax_error("no free mechanical degree of freedom");
  r->n=n;
  r->vel=calloc((size_t)n,sizeof(double));
  if(r->vel==NULL) relax_error("cannot allocate the velocity vector");
  printf(" Explicit dynamic relaxation: damping %g, equilibrium ratio %g, at most %" ITGFORMAT
         " pseudo-steps per increment\n\n",r->alpha,r->tol,r->maxsteps);
}

static void relax_free(Relax *r){
  free(r->mass);free(r->vel);r->mass=NULL;r->vel=NULL;r->active=0;
}

/* Gershgorin masses from the assembled stiffness: rows i of K have |K_ii| + sum_j |K_ij| <= s_i. Local
   damping can add alpha |F| along F, so the stable unit-step mass is 1.1 (1+alpha)/4 s_i. au holds the
   off-diagonal terms column by column (rows irow, column pointers jq, both 1-based); with nasym the
   transposed terms follow at au[nzs]. */
static double *relax_mass_rows(const Relax *r,const double *ad,const double *au,const ITG *jq,
                               const ITG *irow,ITG nzs,ITG nasym){
  ITG i,j,k;
  double *rows=calloc((size_t)r->n,sizeof(double));
  if(rows==NULL) relax_error("cannot allocate the nodal masses");
  for(i=0;i<r->n;i++) rows[i]=fabs(ad[i]);
  for(j=0;j<r->n;j++)
    for(k=jq[j]-1;k<jq[j+1]-1;k++){
      i=irow[k]-1;
      if(i<0||i>=r->n) continue;
      rows[i]+=fabs(au[k]);
      rows[j]+=fabs(nasym?au[nzs+k]:au[k]);
    }
  for(i=0;i<r->n;i++){
    rows[i]*=1.1*(1.+r->alpha)/4.;
    if(!isfinite(rows[i])) relax_error("nonfinite stiffness cannot be relaxed");
  }
  return rows;
}

static void relax_masses(Relax *r,const double *ad,const double *au,const ITG *jq,const ITG *irow,
                         ITG nzs,ITG nasym){
  ITG i;
  r->mass=relax_mass_rows(r,ad,au,jq,irow,nzs,nasym);
  for(i=0;i<r->n;i++)
    if(!(r->mass[i]>0.)) relax_error("an equation without positive stiffness cannot be relaxed");
}

/* Start with the positive elastic unloading bound, then include the actual
   tangent. Perfect plasticity may give zero current rows; those are valid here. */
static void relax_enlarge_masses(Relax *r,const double *ad,const double *au,const ITG *jq,
                                  const ITG *irow,ITG nzs,ITG nasym){
  ITG i;
  double *rows=relax_mass_rows(r,ad,au,jq,irow,nzs,nasym);
  for(i=0;i<r->n;i++) if(rows[i]>r->mass[i]) r->mass[i]=rows[i];
  free(rows);
}

static double relax_ratio(Relax *r,const double *residual,const double *f){
  ITG i;
  double big=0.,mean=0.;
  for(i=0;i<r->n;i++){
    if(fabs(residual[i])>big) big=fabs(residual[i]);
    mean+=fabs(f[i]);
  }
  mean/=r->n;
  r->ratio=mean>0.?big/mean:big;
  return r->ratio;
}

/* residual -> displacement change of this pseudo-step (in place) */
static void relax_velocity(Relax *r,double *b){
  ITG i;
  for(i=0;i<r->n;i++){
    double F=b[i],damp=r->vel[i]>0.?-r->alpha*fabs(F):(r->vel[i]<0.?r->alpha*fabs(F):0.);
    r->vel[i]+=(F+damp)/r->mass[i];
    b[i]=r->vel[i];
  }
}

static void relax_mechanism(Relax *r,const char *job,const ITG *inverse,ITG mt,const double *co,
                            ITG step,ITG inc){
  char name[160];
  ITG i,id,node,dof;
  double big=0.;
  FILE *f;
  memcpy(name,job,132);name[132]='\0';
  for(i=0;i<132&&name[i]!=' '&&name[i]!='\0';i++);
  name[i]='\0';strcat(name,".relax");
  f=fopen(name,"a");
  if(f==NULL) return;
  for(i=0;i<r->n;i++) if(fabs(r->vel[i])>big) big=fabs(r->vel[i]);
  fprintf(f,"# step %" ITGFORMAT " increment %" ITGFORMAT ": no equilibrium after %" ITGFORMAT
          " pseudo-steps, ratio %.6e; equation velocities above 1e-3 of the largest %.6e\n"
          "# node, dof, x, y, z, velocity\n",step,inc,r->steps,r->ratio,big);
  for(i=0;i<r->n;i++){
    if(fabs(r->vel[i])<1.e-3*big) continue;
    id=inverse[i];node=id/mt;dof=id%mt;
    fprintf(f,"%" ITGFORMAT ", %" ITGFORMAT ", %.9e, %.9e, %.9e, %.9e\n",node+1,dof,co[3*node],
            co[3*node+1],co[3*node+2],r->vel[i]);
  }
  fclose(f);
}

#endif
