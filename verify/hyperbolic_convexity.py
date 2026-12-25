#!/usr/bin/env python3
"""Issue 022: convexity and tensile strengths of candidate hyperbolic Mohr-Coulomb surfaces.

Tension positive.  f(x, y) = (x+y)/2 sin(phi) + sqrt(((x-y)/2)^2 + alpha^2) - c cos(phi).
  A  (as specified):  F = f(sigma_max, sigma_min)
  A' (convex):        F = max over the three principal pairs of f
alpha is matched to the uniaxial (A, A'-uni) or biaxial (A'-bi) tensile strength sigma_t.
Prints the number of random admissible pairs whose midpoint is inadmissible (non-convexity),
the worst violation, and the uniaxial / biaxial / hydrostatic tensile strengths.
usage: hyperbolic_convexity.py [PHI_DEG C SIGMA_T]   (default: issue 020 case A, MPa)
"""
import sys
import numpy as np
from scipy.optimize import brentq

if len(sys.argv) > 3:
    phi, c, st = np.radians(float(sys.argv[1])), float(sys.argv[2]), float(sys.argv[3])
else:
    phi, c, st = np.radians(68.7171), 1.833498, 0.2840254 * 1.833498
s, co = np.sin(phi), np.cos(phi)


def f(x, y, al2):
    return (x + y) / 2 * s + np.sqrt(((x - y) / 2) ** 2 + al2) - c * co


def pairs(v, al2):
    return max(f(v[0], v[1], al2), f(v[0], v[2], al2), f(v[1], v[2], al2))


al_uni = (c * co - st * s / 2) ** 2 - st ** 2 / 4          # f(st, 0) = 0
al_bi = (c * co - st * s) ** 2                              # f(st, st) = 0
candidates = [
    ("A  sigma_max/min, alpha from uniaxial", lambda v: f(v.max(), v.min(), al_uni), al_uni),
    ("A' max over pairs, alpha from uniaxial", lambda v: pairs(v, al_uni), al_uni),
    ("A' max over pairs, alpha from biaxial", lambda v: pairs(v, al_bi), al_bi),
]

rng = np.random.default_rng(1)
pts = rng.uniform(-2 * st, 1.2 * st, (400000, 2, 3))
print(f"phi {np.degrees(phi):.4f} deg, c {c:.6g}, sigma_t {st:.6g}; "
      f"sharp uniaxial tensile strength {2 * c * co / (1 + s):.4f}")
for name, F, al2 in candidates:
    if al2 <= 0:
        print(f"{name}: no positive alpha")
        continue
    bad, worst = 0, 0.0
    for a, b in pts:
        if F(a) <= 0 and F(b) <= 0:
            v = F((a + b) / 2)
            if v > 1e-12:
                bad += 1
                worst = max(worst, v)
    T = [brentq(lambda t: F(t * np.array(d, float)), 1e-12, 10 * c) for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1])]
    print(f"{name}: a = {np.sqrt(al2) / s:.4f}; nonconvex midpoints {bad}, worst F {worst:.3g}; "
          f"tensile uni/bi/hydro {T[0]:.4f} / {T[1]:.4f} / {T[2]:.4f}")


# ---------------------------------------------------------------------------------------------
# Formulation (B): the hyperbolic Mohr envelope tau^2 = (c + sn tan phi)^2 - b^2, b = c - sigma_t tan phi
# (compression positive), tip at sn = -sigma_t.  A Mohr-type criterion with a concave envelope is convex
# (intersection over planes of {tau_n - env(sigma_n) <= 0}, tau_n convex, -env concave->convex).
# Exact closed form, tension positive: m = (smax+smin)/2, R = (smax-smin)/2, mc = -m:
#   F = R - d(mc),  d = distance from the circle centre to the envelope:
#     mc >= m0 = c tan phi - sigma_t / cos^2 phi:  d = sqrt((c cos phi + mc sin phi)^2 - b^2)   (hyperbolic branch)
#     mc <  m0:                                      d = mc + sigma_t                             (nearest point = tip:
#                                                                                                  the cap smax <= sigma_t)
#   i.e. F_h = sqrt(R^2 + b^2) + m sin phi - c cos phi on the hyperbolic branch (smoothing constant b, NOT b cos phi),
#   and the cap only where mc < m0.  The two meet with continuous gradient (d' = 1 at m0).
# ---------------------------------------------------------------------------------------------
b = c - st * np.tan(phi)
m0 = c * np.tan(phi) - st / co ** 2


def d_env(mc):
    return np.sqrt(np.maximum((c * co + mc * s) ** 2 - b ** 2, 0.0)) if mc >= m0 else mc + st


def F_B(v):
    m, R = (v.max() + v.min()) / 2, (v.max() - v.min()) / 2
    return R - d_env(-m)


def envelope_s1(s3c, n=400001):
    """Mohr construction by brute force (compression positive): largest s1 with the circle under the curve."""
    sg = np.linspace(-st, s3c + 200 * c, n)
    tg = np.sqrt(np.clip((c + sg * np.tan(phi)) ** 2 - b ** 2, 0, None))
    lo, hi = s3c, s3c + 150 * c
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ctr, R = 0.5 * (s3c + mid), 0.5 * (mid - s3c)
        lo, hi = (mid, hi) if np.min(np.hypot(sg - ctr, tg)) >= R else (lo, mid)
    return lo


def closed_s1(s3c):
    return brentq(lambda q: F_B(np.array([-s3c, 0.5 * (-s3c - q), -q])), s3c + 1e-12, s3c + 150 * c)


print(f"\nB  hyperbolic Mohr envelope: b = {b:.4f}, cap/hyperbola junction at centre mc = {m0:.4f} (compression +)")
worst = 0.0
for ten in (0.3, 0.4, 0.5, 0.517, 0.52, 0.0, -1.0, -5.0):
    e, q = envelope_s1(-ten), closed_s1(-ten)
    worst = max(worst, abs(e - q) / max(1.0, abs(e)))
    print(f"   tension {ten:6.3f}: Mohr construction {e:9.4f}   closed form {q:9.4f}")
print(f"   worst relative difference {worst:.2e}")
bad, wv = 0, 0.0
for a_, b_ in pts:
    if F_B(a_) <= 0 and F_B(b_) <= 0:
        v = F_B((a_ + b_) / 2)
        if v > 1e-12:
            bad += 1
            wv = max(wv, v)
T = [brentq(lambda t: F_B(t * np.array(dv, float)), 1e-12, 10 * c) for dv in ([1, 0, 0], [1, 1, 0], [1, 1, 1])]
h = 1e-6
dl, dr = (d_env(m0) - d_env(m0 - h)) / h, (d_env(m0 + h) - d_env(m0)) / h
print(f"   nonconvex midpoints {bad}, worst F {wv:.3g}; tensile uni/bi/hydro {T[0]:.4f} / {T[1]:.4f} / {T[2]:.4f}; "
      f"slope of d at the junction {dl:.6f} (cap) / {dr:.6f} (hyperbola)")


# The first-guess principal form (cap AND f <= 0 with alpha = b cos phi over all pairs) is not the envelope:
def F_guess(v):
    al2 = (b * co) ** 2
    return max(v.max() - st, pairs(v, al2))


print("   first-guess form 'cap and max over pairs of f, alpha = b cos phi' for comparison:")
for ten in (0.3, 0.4, 0.5, 0.517, 0.52):
    q = brentq(lambda y: F_guess(np.array([ten, 0.5 * (ten - y), -y])), 0, 150 * c) if F_guess(np.array([ten, ten, ten])) <= 0 else float("nan")
    print(f"   tension {ten:6.3f}: allowed compression {q:.4f}")
print(f"   at the tip (hydrostatic sigma_t): first-guess F = {F_guess(np.full(3, st)):.4f}")
