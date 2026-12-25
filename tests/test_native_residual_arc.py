"""Compiled native arc controller: folds, sparse storage, units and rejection."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = r'''
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef int ITG;
int spooles_factor_try(double*,double*,double*,double*,double*,ITG*,ITG*,ITG*,ITG*,ITG*,ITG*,ITG*);
void spooles_solve(double*,ITG*);
void spooles_cleanup(void);
#include "native_arc.h"

static long double inverse_matrix[4][4];
int spooles_factor_try(double *ad,double *au,double *adb,double *aub,double *sigma,
 ITG *columns,ITG *rows,ITG *n,ITG *nz,ITG *symmetry,ITG *format,ITG *upper){
 long double a[4][8]={{0}},tmp,pivot;int i,j,k,p,index=0;
 (void)adb;(void)aub;(void)sigma;(void)nz;(void)format;
 assert(*n<=4);
 for(i=0;i<*n;i++){a[i][i]=ad[i];a[i][*n+i]=1.;}
 for(j=0;j<*n;j++)for(k=0;k<columns[j];k++,index++){
  i=rows[index]-1;a[i][j]=au[index];a[j][i]=*symmetry==0?au[index]:au[*upper+index];
 }
 for(k=0;k<*n;k++){
  p=k;for(i=k+1;i<*n;i++)if(fabsl(a[i][k])>fabsl(a[p][k]))p=i;
  if(fabsl(a[p][k])<1.e-24L)return 0;
  for(j=0;j<2**n;j++){tmp=a[k][j];a[k][j]=a[p][j];a[p][j]=tmp;}
  pivot=a[k][k];for(j=0;j<2**n;j++)a[k][j]/=pivot;
  for(i=0;i<*n;i++)if(i!=k){tmp=a[i][k];for(j=0;j<2**n;j++)a[i][j]-=tmp*a[k][j];}
 }
 for(i=0;i<*n;i++)for(j=0;j<*n;j++)inverse_matrix[i][j]=a[i][*n+j];
 return 1;
}
void spooles_solve(double *b,ITG *n){
 double old[4];int i,j;memcpy(old,b,*n*sizeof(double));
 for(i=0;i<*n;i++){long double value=0.;for(j=0;j<*n;j++)value+=inverse_matrix[i][j]*old[j];b[i]=(double)value;}
}
void spooles_cleanup(void){}

int main(int argc,char **argv){
 NativeArc s={0};int mode=atoi(argv[1]),it;double h[7]={0},c[5]={0,1000,.25,3,1};
 double u[2]={0},ad[2]={2,3},au[2]={0},rhs[2]={1},fext[2]={1},f[2]={0};
 ITG map[2]={0,1},col[2]={0,0},row[1]={1};
 if(mode==8){assert(argc==3&&narc_requested()==atoi(argv[2]));return 0;}
 narc_begin(&s,1,1,mode==3?2:1,2,h,7,c,5);
 if(mode==14){
  s.initialized=1;s.scale2=1.;s.weight[0]=1.;s.reference[0]=1.;s.load=.1;
  s.base_load=.1;s.retry=1;s.backs=7;s.alpha=1.;s.direction[0]=1.;s.ds=.1;
  narc_solve(&s,ad,au,col,row,0,0,0,rhs,fext,f,u,map,1.,1.);
  assert(s.phase==NARC_WARM&&s.backs==8&&s.load==.1&&!s.failed);
  s.phase=NARC_ARC;s.retry=1;s.backs=7;s.curve_load=.1;s.tangent_load=1.;
  narc_solve(&s,ad,au,col,row,0,0,0,rhs,fext,f,u,map,1.,1.);
  assert(s.ds==.05&&!s.ready&&!s.failed&&s.pending==NARC_POSITION);
  narc_release(&s);return 0;
 }
 if(mode==13){s.started=narc_now()-181.;narc_count(&s,h,c);return 99;}
 if(mode==0||mode==1||mode==2){
  int folded=mode==1;double force=mode==2?1.e-18:1.;
  double displacement=mode==2?1.e9:1.;double previous=0.;int reversed=0;
  fext[0]=force;
  for(it=0;it<5000;it++){
   double x=u[0]/displacement;
   f[0]=force*(folded?x*(x*x-1)*(x*x-1):2*x);
   ad[0]=force/displacement*(folded?5*x*x*x*x-6*x*x+1:2);
   rhs[0]=fext[0]-f[0];narc_count(&s,h,c);
   narc_solve(&s,ad,au,col,row,0,0,0,rhs,fext,f,u,map,1.e100,force);
   if(s.failed)return 10;
   if(s.load<previous-.001)reversed=1;previous=s.load;
   if(s.load!=1.)assert(!s.ready);
   u[0]+=rhs[0];x=u[0]/displacement;
   f[0]=force*(folded?x*(x*x-1)*(x*x-1):2*x);
   narc_after(&s,fext,f,u,map,0,force);
   assert(!memcmp(s.history,h,sizeof(h))&&!memcmp(s.constants,c,sizeof(c)));
   if(s.ready){
    assert(s.load==1.&&fabs(fext[0]-f[0])<1.e-9*force);
    if(folded)assert(reversed&&x>1.);else assert(fabs(x-.5)<1.e-10);
    break;
   }
  }
  assert(it<5000);
 }else if(mode==3){
  double result[2],lambda,save[2],input[2]={5,5};ITG columns[2]={1,0},rows[1]={2};
  ad[0]=4;ad[1]=3;au[0]=2;au[1]=1;memcpy(save,au,sizeof(au));
  s.weight[0]=4;s.weight[1]=3;s.scale2=1.;s.reference[0]=1;s.reference[1]=-1;
  assert(narc_linear(&s,ad,au,columns,rows,1,1,1,0,input,0,result,&lambda));
  assert(fabs(result[0]-1)<1.e-12&&fabs(result[1]-1)<1.e-12);
  s.tangent[0]=.1;s.tangent[1]=.2;s.tangent_load=.3;input[0]=input[1]=-.25;
  assert(narc_linear(&s,ad,au,columns,rows,1,1,1,1,input,.025,result,&lambda));
  assert(fabs(result[0]-.25)<1.e-12&&fabs(result[1]+.5)<1.e-12&&fabs(lambda-.75)<1.e-12);
  assert(!memcmp(save,au,sizeof(au))&&ad[0]==4&&ad[1]==3);
 }else if(mode==4){h[0]=1.;narc_check(&s,h,c);return 99;
 }else if(mode==5){narc_count(&s,h,c);narc_release(&s);narc_begin(&s,1,1,1,2,h,7,c,5);narc_count(&s,h,c);return 99;
 }else if(mode==6){narc_count(&s,h,c);narc_release(&s);narc_begin(&s,1,2,1,2,h,7,c,5);narc_count(&s,h,c);assert(s.evaluations==1);
 }else if(mode==7){
  narc_solve(&s,ad,au,col,row,0,0,0,rhs,fext,f,u,map,1.e100,1.);
  s.phase=NARC_FINAL;s.load=1.;s.retry=0;s.iterations=0;u[0]=.25;f[0]=.5;rhs[0]=.5;
  narc_solve(&s,ad,au,col,row,0,0,0,rhs,fext,f,u,map,1.e100,1.);assert(!s.ready);
  s.ready=1;s.pending=NARC_POSITION;narc_after(&s,fext,f,u,map,0,1.);assert(!s.ready);
 }else if(mode==9){c[4]=2.;narc_check(&s,h,c);return 99;
 }else if(mode==10){
  s.initialized=1;s.phase=NARC_FINAL;s.load=1.;s.scale2=1.;s.weight[0]=1.;
  s.fixed_force_tolerance=1.e-10;s.force_tolerance=1.e-10;s.ready=1;
  narc_after(&s,fext,f,u,map,1,1.);assert(s.failed&&!s.ready);
 }else if(mode==12){
  double out[1],lambda;ad[0]=0.;rhs[0]=-2.;
  s.weight[0]=1.;s.scale2=1.;s.reference[0]=1.;s.tangent[0]=1.;s.tangent_load=0.;
  assert(narc_linear(&s,ad,au,col,row,0,0,0,1,rhs,3.,out,&lambda));
  assert(fabs(out[0]-3.)<1.e-12&&fabs(lambda-2.)<1.e-12&&s.bordered_solves==1);
 }
 narc_release(&s);return 0;
}
'''


class NativeResidualArcTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        directory = Path(cls.temporary.name)
        (directory/'probe.c').write_text(SOURCE)
        cls.exe = directory/'probe'
        result = subprocess.run(['cc', '-std=c99', '-D_POSIX_C_SOURCE=200809L',
            '-Wall', '-I', str(ROOT/'verify/issue020'), str(directory/'probe.c'),
            '-lm', '-o', str(cls.exe)], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def probe(self, mode, expected=0, args=(), **settings):
        env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_MC_ARC')}
        env.pop('CCX_MC_RESIDUAL_ARC', None); env.update(settings)
        result = subprocess.run([str(self.exe), str(mode), *args], env=env,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, expected, result.stdout+result.stderr)

    def test_native_linear_controller_reaches_original_force_root(self): self.probe(0)
    def test_native_bordered_controller_traverses_both_turning_points(self): self.probe(1)
    def test_force_and_displacement_units_preserve_the_root(self): self.probe(2)
    def test_native_asymmetric_storage_and_bordered_equations(self): self.probe(3)
    def test_mutated_history_is_fatal(self): self.probe(4, 201)
    def test_material_constants_cannot_change(self): self.probe(9, 201)
    def test_budget_carries_across_native_cutbacks(self): self.probe(5, 201, CCX_MC_ARC_MAX_EVALUATIONS='1')
    def test_stalled_arc_cuts_length_without_shortening_warm_up(self): self.probe(14)
    def test_elapsed_bound_cannot_be_waived_by_work_remaining(self): self.probe(13, 201)
    def test_budget_resets_for_the_next_increment(self): self.probe(6, CCX_MC_ARC_MAX_EVALUATIONS='1')
    def test_huge_history_scale_cannot_waive_true_force_balance(self): self.probe(7)
    def test_material_cutback_cannot_accept(self): self.probe(10)
    def test_singular_stiffness_uses_the_full_border(self): self.probe(12)
    def test_only_exact_flag_enables_candidate(self):
        self.probe(8, args=('0',))
        self.probe(8, args=('1',), CCX_MC_RESIDUAL_ARC='1')
        for value in ('0', '01', 'true', ''):
            self.probe(8, args=('0',), CCX_MC_RESIDUAL_ARC=value)
    def test_invalid_work_limits_are_rejected(self):
        for value in ('0', '-1', '2.5', '100001', 'nan', ''):
            with self.subTest(value=value):
                self.probe(0, 201, CCX_MC_ARC_MAX_EVALUATIONS=value)


if __name__ == '__main__':
    unittest.main()
