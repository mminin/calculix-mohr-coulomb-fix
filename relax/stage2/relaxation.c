/* Per-step *STATIC,RELAXATION settings, GPL-2.0-or-later.
   Set while reading the input on the main thread, read by nonlingeo. */
#include <stdio.h>
#include "CalculiX.h"
static ITG relax_active=0,relax_steps=200000;
static double relax_alpha=0.8,relax_ratio=1.e-5;
void FORTRAN(relaxconfig,(ITG *active,double *alpha,double *ratio,ITG *steps)){
  relax_active=*active;relax_alpha=*alpha;relax_ratio=*ratio;relax_steps=*steps;
}
void relax_get_config(ITG *active,double *alpha,double *ratio,ITG *steps){
  *active=relax_active;*alpha=relax_alpha;*ratio=relax_ratio;*steps=relax_steps;
}
