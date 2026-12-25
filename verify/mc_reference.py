"""Independent reference for incremental Mohr-Coulomb plasticity (perfectly plastic), small strain.

Written to check CalculiX's mohrcoulomb.f. It shares no code or
algorithm with mohrcoulomb.f:
  * all six M-C planes are used (no principal ordering, no sector geometry);
  * the return is found by enumerating active sets of 1-3 planes and keeping the one that satisfies
    the KKT conditions (lambda >= 0, every plane f <= tol);
  * plastic strain is stored as a tensor and updated incrementally.
Convention: tension positive (as CalculiX). f_ij = k*s_i - s_j - 2c*sqrt(k), g_ij = m*s_i - s_j,
k = (1+sin phi)/(1-sin phi), m = (1+sin psi)/(1-sin psi), over all ordered pairs i != j.
"""
import itertools
import numpy as np

V = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]   # CalculiX order 11 22 33 12 13 23


def to_tensor(v):
    t = np.zeros((3, 3))
    for k, (i, j) in enumerate(V):
        t[i, j] = t[j, i] = v[k]
    return t


def to_vec(t):
    return np.array([t[i, j] for i, j in V])


class MohrCoulomb:
    def __init__(self, E, nu, phi_deg, psi_deg, c):
        self.E, self.nu, self.c = E, nu, c
        s, sp = np.sin(np.radians(phi_deg)), np.sin(np.radians(psi_deg))
        self.k, self.m = (1 + s) / (1 - s), (1 + sp) / (1 - sp)
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
        self.lam, self.mu = lam, mu
        self.Dp = lam * np.ones((3, 3)) + 2 * mu * np.eye(3)     # principal elastic matrix
        self.Cp = np.linalg.inv(self.Dp)
        self.planes = []
        for i, j in itertools.permutations(range(3), 2):
            a = np.zeros(3); a[i], a[j] = self.k, -1.0          # df/dsigma
            b = np.zeros(3); b[i], b[j] = self.m, -1.0          # dg/dsigma
            self.planes.append((a, b))
        self.rhs = 2 * c * np.sqrt(self.k)

    def f(self, s):
        return np.array([a @ s - self.rhs for a, _ in self.planes])

    def return_principal(self, st, tol=1e-9):
        """Return (sigma, n_active, sum of multipliers) in principal space for trial st, or None if no
        KKT point."""
        scale = max(1.0, np.abs(st).max(), self.rhs)
        if self.f(st).max() <= tol * scale:
            return st, 0, 0.0
        best = None
        for n in (1, 2, 3):
            for A in itertools.combinations(range(6), n):
                a = np.array([self.planes[p][0] for p in A])
                Db = np.array([self.Dp @ self.planes[p][1] for p in A]).T   # 3 x n
                M = a @ Db                                                   # n x n
                if abs(np.linalg.det(M)) < 1e-12 * np.abs(M).max() ** n:
                    continue
                lam = np.linalg.solve(M, a @ st - self.rhs)
                if (lam < -tol).any():
                    continue
                s = st - Db @ lam
                if self.f(s).max() <= 1e-7 * scale:
                    if best is None or lam.sum() < best[2]:
                        best = (s, n, lam.sum())
            if best is not None:
                return best
        return None

    def update(self, sig_trial):
        """Full-tensor return: eigen-decompose, return in principal space, rotate back."""
        w, Q = np.linalg.eigh(to_tensor(sig_trial))
        r = self.return_principal(w)
        if r is None:
            return None, -1, 0.0
        s, n, lam = r
        return to_vec(Q @ np.diag(s) @ Q.T), n, lam

    def D6(self):
        D = np.zeros((6, 6))
        D[:3, :3] = self.lam
        D[:3, :3] += 2 * self.mu * np.eye(3)
        D[3:, 3:] = 2 * self.mu * np.eye(3)      # tensor shear strain -> stress (CalculiX convention)
        return D


def drive(mat, eps_path, nsub=1, peeq_rule="norm"):
    """Strain-driven integration. eps_path: list of total strain 6-vectors (tensor shear) at the end
    of each increment. nsub: equal sub-steps per increment. Returns stress, PEEQ, n_active per increment.
    peeq_rule "norm": PEEQ += sqrt(2/3) |d eps_p|, the general definition in the CalculiX manual.
    peeq_rule "multipliers": PEEQ += sqrt(2/3) |b| * (sum of the plastic multipliers), the rule the manual
    gives for returns to an edge or the apex (|b| = sqrt(1 + m^2) is the same for every plane). The two
    agree for a return to a single plane; on an edge the second is larger."""
    bnorm = np.linalg.norm(mat.planes[0][1])
    D = mat.D6()
    Dinv = np.linalg.inv(D)
    eps_p = np.zeros(6)
    peeq = 0.0
    eps_prev = np.zeros(6)
    out = []
    for e in eps_path:
        n_act = 0
        for s in range(1, nsub + 1):
            es = eps_prev + (e - eps_prev) * s / nsub
            st = D @ (es - eps_p)
            sig, n_act, lam = mat.update(st)
            if sig is None:
                out.append((None, peeq, -1))
                return out
            dep = Dinv @ (st - sig)
            eps_p += dep
            if peeq_rule == "multipliers":
                peeq += np.sqrt(2.0 / 3.0) * bnorm * lam
            else:
                t = to_tensor(dep)
                peeq += np.sqrt(2.0 / 3.0 * np.sum(t * t))
        eps_prev = e
        out.append((sig.copy(), peeq, n_act))
    return out
