/* Explicit dynamic relaxation (Cundall/FLAC) for 2D plane-strain elements, GPL-2.0-or-later.
 *
 * Per pseudo-time step (unit time step, fictitious stiffness-proportional masses):
 *   strain = B u at every integration point; stress from the material (native CalculiX mohrcoulomb_
 *   with the point's committed state, or linear elasticity); the returned state is committed;
 *   f_int = sum B^T s vol; F = f_ext - f_int on free DOFs; local non-viscous damping
 *   F_d = -alpha |F| sign(v); v += (F + F_d)/m; u += v.
 * Equilibrium when max nodal |F| / mean nodal |f_int| < tol (FLAC-style ratio).
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

void mohrcoulomb_(double *elcon, double *plcon, double *xstate, double *xstateini, double *stiff,
                  double *emec, int *icmd, double *beta, double *stre, int *ielas, double *dtime,
                  double *time, double *ttime, int *iel, int *iint, int *nstate, int *mi, double *pnewdt);

typedef struct {
  int ne, npe, nq, nn;
  const int *conn;          /* ne*npe node indices (0-based) */
  const double *B;          /* ne*nq*3*(2npe), engineering shear */
  const double *vol;        /* ne*nq */
  const int *emat;          /* ne material index */
  const int *mtype;         /* per material: 0 elastic, 1 Mohr-Coulomb */
  const double *elcon;      /* per material: 5 constants (E, nu, k, m, hyperbolic) */
  const double *plcon;      /* per material: 802 hardening entries */
  const double *sig0;       /* ne*nq*6 initial stress */
  const double *stateini;   /* ne*nq*7 state the return starts from (== state when committing every step) */
  double *state;            /* ne*nq*7 returned state (PEEQ, plastic strain) */
  double *stress;           /* ne*nq*6 current stress */
  double *u, *v;            /* 2nn */
  const double *mass;       /* 2nn */
  const int *fixed;         /* 2nn: 1 prescribed */
  const double *fext;       /* 2nn */
  double *fint;             /* 2nn work/output */
  double *felem;            /* ne*2npe work */
} Model;

static void element_forces(Model *m, int e, long *failures) {
  int npe = m->npe, nq = m->nq, nd = 2 * npe;
  double ue[16], fe[16];
  for (int a = 0; a < npe; a++) {
    int n = m->conn[e * npe + a];
    ue[2 * a] = m->u[2 * n];
    ue[2 * a + 1] = m->u[2 * n + 1];
  }
  memset(fe, 0, sizeof(fe));
  int mat = m->emat[e];
  for (int q = 0; q < nq; q++) {
    const double *Bq = m->B + ((size_t)e * nq + q) * 3 * nd;
    double eps[3] = {0, 0, 0};
    for (int r = 0; r < 3; r++)
      for (int j = 0; j < nd; j++) eps[r] += Bq[r * nd + j] * ue[j];
    double *s = m->stress + ((size_t)e * nq + q) * 6;
    const double *s0 = m->sig0 + ((size_t)e * nq + q) * 6;
    if (m->mtype[mat] == 0) {
      double E = m->elcon[mat * 5], nu = m->elcon[mat * 5 + 1];
      double lam = E * nu / ((1 + nu) * (1 - 2 * nu)), mu = E / (2 * (1 + nu));
      double tr = eps[0] + eps[1];
      s[0] = s0[0] + lam * tr + 2 * mu * eps[0];
      s[1] = s0[1] + lam * tr + 2 * mu * eps[1];
      s[2] = s0[2] + lam * tr;
      s[3] = s0[3] + mu * eps[2];
      s[4] = s0[4];
      s[5] = s0[5];
    } else {
      double emec[6] = {eps[0], eps[1], 0.0, 0.5 * eps[2], 0.0, 0.0}, beta[6], out[6], stiff[21];
      double xs[7], xin[7], *xo = m->state + ((size_t)e * nq + q) * 7;
      memcpy(xin, m->stateini + ((size_t)e * nq + q) * 7, sizeof(xin));
      double elcon[5], plcon[802];
      memcpy(elcon, m->elcon + mat * 5, sizeof(elcon));
      memcpy(plcon, m->plcon + (size_t)mat * 802, sizeof(plcon));
      for (int k = 0; k < 6; k++) beta[k] = -s0[k];
      int icmd = 3, ielas = 0, iel = 1, iint = 1, nstate = 7, mi[3] = {1, 3, 1};
      double dtime = 1, time = 1, ttime = 0, pnewdt = 1;
      memcpy(xs, xin, sizeof(xs));
      mohrcoulomb_(elcon, plcon, xs, xin, stiff, emec, &icmd, beta, out, &ielas, &dtime, &time, &ttime,
                   &iel, &iint, &nstate, mi, &pnewdt);
      int ok = pnewdt >= 1.0;
      for (int k = 0; k < 6; k++) ok = ok && isfinite(out[k]);
      if (ok) {
        memcpy(s, out, sizeof(out));
        memcpy(xo, xs, sizeof(xs));   /* committed every step when stateini == state */
      } else {
        (*failures)++;                /* keep the previous stress and state */
      }
    }
    double vq = m->vol[(size_t)e * nq + q], sv[3] = {s[0], s[1], s[3]};
    for (int j = 0; j < nd; j++)
      fe[j] += (Bq[j] * sv[0] + Bq[nd + j] * sv[1] + Bq[2 * nd + j] * sv[2]) * vq;
  }
  memcpy(m->felem + (size_t)e * nd, fe, nd * sizeof(double));
}

static void internal_forces(Model *m, long *failures) {
  long fail = 0;
#pragma omp parallel for schedule(static) reduction(+:fail)
  for (int e = 0; e < m->ne; e++) element_forces(m, e, &fail);
  *failures += fail;
  memset(m->fint, 0, 2 * (size_t)m->nn * sizeof(double));
  int nd = 2 * m->npe;
  for (int e = 0; e < m->ne; e++)
    for (int a = 0; a < m->npe; a++) {
      int n = m->conn[e * m->npe + a];
      m->fint[2 * n] += m->felem[(size_t)e * nd + 2 * a];
      m->fint[2 * n + 1] += m->felem[(size_t)e * nd + 2 * a + 1];
    }
}

static double ratio_of(Model *m, double *maxunb) {
  double mx = 0, sum = 0;
  long cnt = 0;
  for (int n = 0; n < m->nn; n++) {
    if (m->fixed[2 * n] && m->fixed[2 * n + 1]) continue;
    double fx = m->fixed[2 * n] ? 0 : m->fext[2 * n] - m->fint[2 * n];
    double fy = m->fixed[2 * n + 1] ? 0 : m->fext[2 * n + 1] - m->fint[2 * n + 1];
    double f = sqrt(fx * fx + fy * fy);
    if (f > mx) mx = f;
    sum += sqrt(m->fint[2 * n] * m->fint[2 * n] + m->fint[2 * n + 1] * m->fint[2 * n + 1]);
    cnt++;
  }
  *maxunb = mx;
  double mean = cnt ? sum / cnt : 0;
  return mean > 0 ? mx / mean : mx;
}

/* Relax to equilibrium under constant f_ext. Returns steps taken; stats[0..5] = ratio, max unbalanced
 * force, kinetic energy, failed returns, converged flag, mean |f_int|. history (every `every` steps):
 * step, ratio, max unbalanced, kinetic energy (4 doubles each, up to maxhist rows). */
int relax(int ne, int npe, int nq, int nn, const int *conn, const double *B, const double *vol,
          const int *emat, const int *mtype, const double *elcon, const double *plcon, const double *sig0,
          const double *stateini, double *state, double *stress, double *u, double *v, const double *mass,
          const int *fixed,
          const double *fext, double alpha, double tol, int minsteps, int maxsteps, int every,
          double *history, int maxhist, double *stats, int nthreads) {
#ifdef _OPENMP
  if (nthreads > 0) omp_set_num_threads(nthreads);
#endif
  Model m = {ne, npe, nq, nn, conn, B, vol, emat, mtype, elcon, plcon, sig0, stateini, state, stress, u, v, mass,
             fixed, fext, NULL, NULL};
  m.fint = calloc(2 * (size_t)nn, sizeof(double));
  m.felem = calloc((size_t)ne * 2 * npe, sizeof(double));
  long failures = 0;
  int step, nh = 0, converged = 0;
  double ratio = 0, maxunb = 0, ke = 0;
  for (step = 0; step < maxsteps; step++) {
    internal_forces(&m, &failures);
    ratio = ratio_of(&m, &maxunb);
    if (step >= minsteps && ratio < tol) { converged = 1; break; }
    ke = 0;
    for (int i = 0; i < 2 * nn; i++) {
      if (fixed[i]) { v[i] = 0; continue; }
      double F = fext[i] - m.fint[i];
      double damp = v[i] > 0 ? -alpha * fabs(F) : (v[i] < 0 ? alpha * fabs(F) : 0.0);
      v[i] += (F + damp) / mass[i];
      u[i] += v[i];
      ke += 0.5 * mass[i] * v[i] * v[i];
    }
    if (every > 0 && step % every == 0 && nh < maxhist) {
      history[4 * nh] = step; history[4 * nh + 1] = ratio;
      history[4 * nh + 2] = maxunb; history[4 * nh + 3] = ke; nh++;
    }
  }
  if (!converged) { internal_forces(&m, &failures); ratio = ratio_of(&m, &maxunb); }
  double sum = 0; long cnt = 0;
  for (int n = 0; n < nn; n++) { sum += hypot(m.fint[2 * n], m.fint[2 * n + 1]); cnt++; }
  stats[0] = ratio; stats[1] = maxunb; stats[2] = ke; stats[3] = (double)failures;
  stats[4] = converged; stats[5] = cnt ? sum / cnt : 0; stats[6] = nh;
  free(m.fint); free(m.felem);
  return step;
}

/* Internal forces of the current state without updating it (stress evaluation only; state is restored). */
void evaluate(int ne, int npe, int nq, int nn, const int *conn, const double *B, const double *vol,
              const int *emat, const int *mtype, const double *elcon, const double *plcon, const double *sig0,
              double *state, double *stress, double *u, double *fint, int nthreads) {
#ifdef _OPENMP
  if (nthreads > 0) omp_set_num_threads(nthreads);
#endif
  double *saved = malloc((size_t)ne * nq * 7 * sizeof(double));
  memcpy(saved, state, (size_t)ne * nq * 7 * sizeof(double));
  Model m = {ne, npe, nq, nn, conn, B, vol, emat, mtype, elcon, plcon, sig0, state, state, stress, u, NULL, NULL,
             NULL, NULL, fint, NULL};
  m.felem = calloc((size_t)ne * 2 * npe, sizeof(double));
  long failures = 0;
  internal_forces(&m, &failures);
  memcpy(state, saved, (size_t)ne * nq * 7 * sizeof(double));
  free(saved); free(m.felem);
}
