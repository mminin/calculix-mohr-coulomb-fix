"""Independent point reference for the Abaqus Mohr-Coulomb flow potential (issue 024).

Yield (Abaqus Theory Guide 4.4.5, unchanged sharp Mohr-Coulomb):
    F = R_mc(Theta, phi) q - p tan(phi) - c,
    R_mc = sin(Theta + pi/3) / (sqrt(3) cos(phi)) + cos(Theta + pi/3) tan(phi) / 3,
    p = -trace(sigma)/3, q = Mises stress, cos(3 Theta) = (r/q)^3, r = (9/2 S.S:S)^(1/3).
Flow on the Mohr-Coulomb surface (Menetrey-Willam):
    G = sqrt((eps c0 tan(psi))^2 + (R_mw(Theta, e) q)^2) - p tan(psi),
    R_mw = (4(1-e^2) cos^2 Theta + (2e-1)^2)
           / (2(1-e^2) cos Theta + (2e-1) sqrt(4(1-e^2) cos^2 Theta + 5e^2 - 4e)) * R_mc(pi/3, phi),
    R_mc(pi/3, phi) = (3 - sin phi) / (6 cos phi); defaults e = (3 - sin phi)/(3 + sin phi), eps = 0.1;
    c0 = cohesion at zero plastic strain.
Optional Rankine cap (CalculiX cut-off law, sigma_t = ratio c or absolute):
    F_t = sigma_max - sigma_t, flow (Abaqus Analysis User's Guide 23.3.3)
    G_t = sqrt((eps_t sigma_t0)^2 + (R_t(Theta, e_t) q)^2) - p, R_t = R_mw with R_mc(pi/3) -> 1/3,
    e_t = 0.6, eps_t = 0.1, sigma_t0 = initial tensile strength.

This reference does not share the Fortran algorithm. It evaluates everything through the
invariants (p, q, Theta) exactly as written in the Abaqus documentation, takes gradients by
central finite differences of these scalar functions, and solves each active set
({MC}, {cap}, {MC, cap}) with scipy's general nonlinear solver from several starts, requiring
the admissible solutions to agree. Plastic history (PEEQ) is CalculiX's tensor norm
sqrt(2/3 deps.deps) of the cut-off law (Abaqus uses plastic work / c instead); cohesion tables
use a bracketed root c = c(p_n + dp(c)) as in the Fortran law.
"""
import itertools
import math

import numpy as np
from scipy.optimize import brentq, fsolve, minimize

E_T, EPS_T = 0.6, 0.1          # Abaqus's fixed Rankine-potential eccentricities


def invariants(s):
    """(p, q, Theta); also for complex-step perturbed stresses (analytic away from the meridians)."""
    s = np.asarray(s)
    cplx = np.iscomplexobj(s)
    s = s if cplx else s.astype(float)
    p = -s.mean()
    S = s + p
    q = np.sqrt(1.5 * (S * S).sum())
    r3 = 4.5 * (S ** 3).sum()            # (9/2) S.S:S in principal axes
    if abs(q) <= 1e-300:
        return p, 0.0 * q, 0.0 * q
    c3 = r3 / q ** 3                      # cos(3 Theta) as in the Abaqus definition
    # sin(3 Theta) >= 0 without cancellation: 1 - cos^2(3 Theta) = (4 J2^3 - 27 J3^2) / (4 J2^3)
    # and 4 J2^3 - 27 J3^2 = ((s1 - s2)(s2 - s3)(s3 - s1))^2 (exact near the meridians)
    j2 = q * q / 3.0
    prod2 = ((s[0] - s[1]) * (s[1] - s[2]) * (s[2] - s[0])) ** 2
    if cplx:
        if abs(prod2.real) <= 1e-24 * abs(q.real) ** 6:
            raise ValueError("complex step not analytic on a meridian")
        s3 = np.sqrt(prod2 / (4.0 * j2 ** 3))
        # 3 Theta = atan2(s3, c3) written with real-analytic arctangents only (an explicit
        # imaginary unit would mix with the complex step)
        if abs(c3.real) >= abs(s3.real):
            t3 = np.arctan(s3 / c3) + (0.0 if c3.real > 0 else math.pi)
        else:
            t3 = math.pi / 2 - np.arctan(c3 / s3)
        return p, q, t3 / 3.0
    s3 = math.sqrt(max(0.0, float(prod2 / (4.0 * j2 ** 3))))
    return p, q, math.atan2(s3, float(c3)) / 3.0


def elliptic(theta, e):
    """Menetrey-Willam function without the R_mc(pi/3) factor: 1/e at Theta = 0, 1 at pi/3."""
    ct = np.cos(theta)
    a = 1.0 - e * e
    num = 4 * a * ct * ct + (2 * e - 1) ** 2
    den = 2 * a * ct + (2 * e - 1) * np.sqrt(4 * a * ct * ct + 5 * e * e - 4 * e)
    return num / den


class AbaqusMCReference:
    def __init__(self, E, nu, phi, psi, c, eps=0.1, e=None, ratio=None, absolute=None, table=None):
        if ratio is not None and absolute is not None:
            raise ValueError("give at most one of ratio or absolute tensile strength")
        self.E, self.nu = E, nu
        self.G2 = E / (1 + nu)
        self.lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.D = self.lam * np.ones((3, 3)) + self.G2 * np.eye(3)
        self.Dinv = np.linalg.inv(self.D)
        self.phi, self.psi = math.radians(phi), math.radians(psi)
        self.sp = math.sin(self.phi)
        self.eps = eps
        self.e = (3 - self.sp) / (3 + self.sp) if e is None else e
        if not (0.5 < self.e <= 1.0) or eps <= 0:
            raise ValueError("need 1/2 < e <= 1 and eps > 0")
        self.table = np.array(table if table is not None else [(0.0, c)], float)
        self.softening = bool((np.diff(self.table[:, 1]) != 0).any())
        self.c0 = self.cohesion(0.0)
        if absolute is not None and self.softening:          # cap follows c(p)/c(0), as in the Fortran law
            ratio, absolute = absolute / self.c0, None
        self.ratio, self.absolute = ratio, absolute
        self.cap = ratio is not None or absolute is not None
        self.st0 = (ratio * self.c0 if ratio is not None else absolute) if self.cap else None

    # ---- material functions -------------------------------------------------------------
    def cohesion(self, p):
        return float(np.interp(p, self.table[:, 0], self.table[:, 1]))

    def tensile(self, c):
        return self.ratio * c if self.absolute is None else self.absolute

    def F(self, s, c):
        if np.iscomplexobj(s):
            raise TypeError("yield functions take central differences")
        p, q, th = invariants(s)
        rmc = math.sin(th + math.pi / 3) / (math.sqrt(3) * math.cos(self.phi)) \
            + math.cos(th + math.pi / 3) * math.tan(self.phi) / 3
        return rmc * q - p * math.tan(self.phi) - c

    def G(self, s):
        p, q, th = invariants(s)
        rmw = elliptic(th, self.e) * (3 - self.sp) / (6 * math.cos(self.phi))
        a = self.eps * self.c0 * math.tan(self.psi)
        return np.sqrt(a * a + (rmw * q) ** 2) - p * math.tan(self.psi)

    def Ft(self, s, c):
        if np.iscomplexobj(s):
            raise TypeError("yield functions take central differences")
        return max(s) - self.tensile(c)

    def Gt(self, s):
        p, q, th = invariants(s)
        rt = elliptic(th, E_T) / 3.0
        return np.sqrt((EPS_T * self.st0) ** 2 + (rt * q) ** 2) - p

    @staticmethod
    def _grad(fun, s, h):
        """Complex-step gradient where fun is analytic (the potentials away from the meridians),
        central differences otherwise (yield functions with max(), meridian states)."""
        try:
            hc = 1e-30 * max(np.abs(s).max(), 1.0)
            g = np.zeros(3)
            for i in range(3):
                d = np.zeros(3, complex)
                d[i] = 1j * hc
                v = fun(np.asarray(s, float) + d)
                if not np.iscomplexobj(v):
                    raise TypeError
                g[i] = v.imag / hc
            return g
        except (TypeError, ValueError):
            pass
        if fun.__name__ in ("G", "Gt"):    # a potential exactly on a meridian: fine differences
            h = 1e-9 * max(np.abs(s).max(), 1.0)
        g = np.zeros(3)
        for i in range(3):
            d = np.zeros(3)
            d[i] = h
            g[i] = (fun(s + d) - fun(s - d)) / (2 * h)
        return g

    def admissible(self, s, c, tol):
        return self.F(s, c) <= tol and (not self.cap or self.Ft(s, c) <= tol)

    def principal(self, trial, c):
        """Return (stress, multipliers, active set) for a principal trial stress."""
        trial = np.asarray(trial, float)
        scale = max(np.abs(trial).max(), c, 1.0)
        tol = 1e-9 * scale
        if self.admissible(trial, c, tol):
            return trial.copy(), [], ()
        h = 1e-6 * scale
        surfaces = {"mc": (lambda v: self.F(v, c), self.G)}
        if self.cap:
            surfaces["cap"] = (lambda v: self.Ft(v, c), self.Gt)
        found = []
        for n in (1, 2):
            for active in itertools.combinations(sorted(surfaces), n):
                def residual(x):
                    s, dl = x[:3], x[3:]
                    flow = np.zeros(3)
                    for k, name in enumerate(active):
                        flow += dl[k] * self._grad(surfaces[name][1], s, h)
                    return list((s - trial + self.D @ flow) / scale) + [surfaces[a][0](s) / scale for a in active]
                cands = []
                for g0 in (1e-6, 1e-4, 1e-2, 1.0):
                    guess = np.r_[trial, np.full(n, g0 * scale / self.E)]
                    x, info, ier, _ = fsolve(residual, guess, full_output=True, xtol=1e-14)
                    if np.max(np.abs(residual(x))) <= 1e-10:
                        cands.append(x)
                        break
                # bracketed multiplier roots with continuation (robust near edges, where
                # the direct solve may wander across the principal order)
                nested = self._nested(trial, c, active, surfaces, scale, h)
                if nested is not None:
                    cands.append(nested)
                for sol in cands:
                    s, dl = sol[:3], sol[3:]
                    if (dl < -1e-12 * max(1.0, np.abs(dl).max())).any():
                        continue
                    if not self.admissible(s, c, tol):
                        continue
                    found.append((s, dl, active))
                    break
            if found:
                s0 = found[0][0]
                for s, _, a in found[1:]:
                    if np.abs(s - s0).max() > 1e-7 * scale:
                        raise RuntimeError(f"non-unique return: {s0} ({found[0][2]}) vs {s} ({a})")
                return found[0]
        raise RuntimeError("no admissible return")

    def _inner(self, trial, dls, surfaces, s0, scale, h):
        """Stress for fixed multipliers {name: dl}: s - trial + D sum dl grad G = 0."""
        def flow(s):
            f = np.zeros(3)
            for name, dl in dls.items():
                if dl:
                    f += dl * self._grad(surfaces[name][1], s, h)
            return f

        def r(s):
            return (s - trial + self.D @ flow(s)) / scale
        for start in (s0, trial):
            s, info, ier, _ = fsolve(r, start, full_output=True, xtol=1e-14)
            if np.abs(r(s)).max() <= 1e-11:
                return s
        # the equation is the stationarity condition of the convex function
        #   Phi(s) = 1/2 (s - trial).D^-1.(s - trial) + sum dl G(s),
        # so a minimiser always exists and is found from any start; then polish
        w = self.E / scale

        def phi(x):
            s = x * scale
            d = s - trial
            val = 0.5 * d @ self.Dinv @ d
            for name, dl in dls.items():
                if dl:
                    val += dl * float(np.real(surfaces[name][1](s)))
            return val * w / scale

        def dphi(x):
            s = x * scale
            return (self.Dinv @ (s - trial) + flow(s)) * w
        def d2phi(x):
            # Hessian by central differences of the (exact, complex-step) gradient; the
            # Menetrey-Willam section is nearly triangular at high friction angles
            # (e -> 1/2), so its curvature near the meridians can be large
            hh = 1e-9 * scale
            H = np.zeros((3, 3))
            for j in range(3):
                d = np.zeros(3)
                d[j] = hh / scale
                H[:, j] = (dphi(x + d) - dphi(x - d)) / (2 * hh / scale)
            return 0.5 * (H + H.T)
        best = None
        for meth, kw in (("trust-exact", {"hess": d2phi}), ("BFGS", {})):
            res = minimize(phi, np.asarray(s0, float) / scale, jac=dphi, method=meth,
                           options={"gtol": 1e-15, "maxiter": 1000}, **kw)
            for cand in (res.x * scale, fsolve(r, res.x * scale, xtol=1e-14)):
                if best is None or np.abs(r(cand)).max() < np.abs(r(best)).max():
                    best = cand
        s = best
        # exactly on a meridian the gradient falls back to fine differences: residuals
        # of 1e-9 of the stress scale (~0.002 MPa / 1000) are accepted here
        if np.abs(r(s)).max() <= 1e-9:
            return s
        return None

    def _root1(self, trial, name, fixed, surfaces, s0, scale, h):
        """dl >= 0 with F_name(s(dl)) = 0 (plus fixed multipliers); (dl, s) or (0, s) if not violated."""
        f = surfaces[name][0]
        s_a = self._inner(trial, dict(fixed), surfaces, s0, scale, h)
        if s_a is None:
            return None
        fa = f(s_a)
        if fa <= 0:
            return 0.0, s_a
        g = self._grad(surfaces[name][1], s_a, h)
        df = self._grad(f, s_a, h)
        den = df @ self.D @ g
        if den <= 0:
            return None
        a, b = 0.0, fa / den
        for _ in range(60):
            s_b = self._inner(trial, {**fixed, name: b}, surfaces, s_a, scale, h)
            if s_b is None:
                return None
            if f(s_b) <= 0:
                break
            a, s_a, b = b, s_b, 2 * b
        else:
            return None
        cache = {a: s_a, b: s_b}

        def fun(x):
            near = min(cache, key=lambda k: abs(k - x))
            s = self._inner(trial, {**fixed, name: x}, surfaces, cache[near], scale, h)
            if s is None:
                raise RuntimeError("inner solve failed")
            cache[x] = s
            return f(s)
        try:
            dl = brentq(fun, a, b, xtol=1e-18, rtol=1e-14, maxiter=300)
        except (RuntimeError, ValueError):
            return None
        return dl, self._inner(trial, {**fixed, name: dl}, surfaces, cache[dl], scale, h)

    def _nested(self, trial, c, active, surfaces, scale, h):
        """Bracketed roots in the multipliers (one surface, or MC outside the cap root)."""
        if len(active) == 1:
            out = self._root1(trial, active[0], {}, surfaces, trial, scale, h)
            if out is None or out[0] <= 0:
                return None
            return np.r_[out[1], out[0]]
        state = {"s": trial}

        def h_mc(d1):
            out = self._root1(trial, "cap", {"mc": d1}, surfaces, state["s"], scale, h)
            if out is None:
                raise RuntimeError("cap root failed")
            if out[0] <= 0:
                raise ValueError("cap released")
            state["s"], state["d2"] = out[1], out[0]
            return surfaces["mc"][0](out[1])
        try:
            fa = h_mc(0.0)
            if fa <= 0:
                return None
            g = self._grad(self.G, state["s"], h)
            df = self._grad(surfaces["mc"][0], state["s"], h)
            b = fa / (df @ self.D @ g)
            a = 0.0
            for _ in range(60):
                if h_mc(b) <= 0:
                    break
                a, b = b, 2 * b
            else:
                return None
            d1 = brentq(h_mc, a, b, xtol=1e-18, rtol=1e-14, maxiter=300)
            h_mc(d1)
        except (RuntimeError, ValueError):
            return None
        return np.r_[state["s"], d1, state["d2"]]

    def _return_at(self, trial, c):
        s, dl, active = self.principal(trial, c)
        deps = self.Dinv @ (trial - s)
        dp = math.sqrt(2.0 / 3.0 * deps @ deps)
        return s, dp, active

    # ---- full update (tensor strains, tension positive) ----------------------------------
    def update(self, strain, state=None):
        """strain: 6 tensor components (xx yy zz xy xz yz); state: [peeq, eps_p(6)]."""
        state = np.zeros(7) if state is None else np.array(state, float)
        p0, epl = state[0], state[1:].copy()
        el = np.asarray(strain, float) - epl
        tr = el[:3].sum()
        sig = self.G2 * el
        sig[:3] += self.lam * tr
        tensor = np.array([[sig[0], sig[3], sig[4]], [sig[3], sig[1], sig[5]], [sig[4], sig[5], sig[2]]])
        w, z = np.linalg.eigh(tensor)
        cn = self.cohesion(p0)
        if self.admissible(w, cn, 1e-9 * max(np.abs(w).max(), cn, 1.0)):
            return sig, np.r_[p0, epl], ()
        if not self.softening:
            s, dp, active = self._return_at(w, cn)
        else:
            def g(c):
                return c - self.cohesion(p0 + self._return_at(w, c)[1])
            lo, hi = self.table[:, 1].min(), self.table[:, 1].max()
            c = cn if abs(g(cn)) < 1e-12 * hi else brentq(g, lo, hi, xtol=1e-13 * hi)
            s, dp, active = self._return_at(w, c)
        deps = self.Dinv @ (w - s)
        out = z @ np.diag(s) @ z.T
        de = z @ np.diag(deps) @ z.T
        stress = np.array([out[0, 0], out[1, 1], out[2, 2], out[0, 1], out[0, 2], out[1, 2]])
        epl = epl + np.array([de[0, 0], de[1, 1], de[2, 2], de[0, 1], de[0, 2], de[1, 2]])
        return stress, np.r_[p0 + dp, epl], active
