/* Private candidate helper (issue 029): exact von Mises directional
   derivative for MODALSTRESS dgdu. Compiled into the private relink and,
   unchanged, into the ctypes tests (tests/test_mt_modalstress_exact_helper.py).
   Stress order: xx yy zz xy yz zx (CalculiX stn), shear stored as tensor
   components, so shear terms carry factor 2 in the double contraction. */
#include <math.h>

static double vm_of(const double *s){
  double q=-(s[0]+s[1]+s[2])/3.,d0=s[0]+q,d1=s[1]+q,d2=s[2]+q;
  return sqrt(1.5*(d0*d0+d1*d1+d2*d2+2.*(s[3]*s[3]+s[4]*s[4]+s[5]*s[5])));
}

/* Returns 0: differentiable; 1: sigma_vm==0, one-sided forward derivative
   vm(ds) returned (the limit the original forward difference approximates);
   -1: nonfinite input or result. */
int modalstress_vm_dir(const double *s,const double *ds,double *vm,double *dvm){
  int i;double q,d0,d1,d2;
  for(i=0;i<6;i++){if(!isfinite(s[i])||!isfinite(ds[i])) return -1;}
  *vm=vm_of(s);
  if(!isfinite(*vm)) return -1;
  if(*vm>0.){
    q=-(s[0]+s[1]+s[2])/3.;d0=s[0]+q;d1=s[1]+q;d2=s[2]+q;
    *dvm=1.5*(d0*ds[0]+d1*ds[1]+d2*ds[2]+2.*(s[3]*ds[3]+s[4]*ds[4]+s[5]*ds[5]))/(*vm);
    return isfinite(*dvm)?0:-1;
  }
  *dvm=vm_of(ds);
  return isfinite(*dvm)?1:-1;
}

/* KS parameters must be finite and positive. */
int modalstress_ks_valid(double rho,double xstress,double expks){
  return isfinite(rho)&&rho>0.&&isfinite(xstress)&&xstress>0.&&isfinite(expks)&&expks>0.;
}

/* Normalization can overflow even when the accumulated sum is finite. */
int modalstress_ks_derivative(double sum,double xstress,double expks,double *value){
  if(!isfinite(sum)||!modalstress_ks_valid(1.,xstress,expks)) return 0;
  *value=sum/xstress/expks;
  return isfinite(*value);
}
