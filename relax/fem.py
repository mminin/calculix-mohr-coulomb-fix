"""Plane-strain CPE8/CPE4 geometry in CalculiX's integration-point order.

CalculiX expands CPE8 to C3D20 (3x3x3 points) and CPE4 to C3D8 (2x2x2). In plane strain the layers
through the thickness are identical, so the in-plane rule with weights w_xi*w_eta*t reproduces the
expanded element; in-plane point k (xi fastest) is native point k of the first layer
(verify/newton_stall.py checked this ordering against native matrices to 4e-12).
"""
import numpy as np

G3, W3 = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9])
G2, W2 = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)]), np.array([1.0, 1.0])
# local node coordinates and edge (face) node triples / pairs, faces 1-4 as in CalculiX
Q8_FACES = {1: (0, 1, 4), 2: (1, 2, 5), 3: (2, 3, 6), 4: (3, 0, 7)}
Q4_FACES = {1: (0, 1), 2: (1, 2), 3: (2, 3), 4: (3, 0)}


def shape_q8(xi, eta):
    N, d = [], []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        N.append(.25 * (1 + sx * xi) * (1 + sy * eta) * (sx * xi + sy * eta - 1))
        d.append([.25 * sx * (1 + sy * eta) * (2 * sx * xi + sy * eta), .25 * sy * (1 + sx * xi) * (sx * xi + 2 * sy * eta)])
    N += [.5 * (1 - xi * xi) * (1 - eta), .5 * (1 + xi) * (1 - eta * eta), .5 * (1 - xi * xi) * (1 + eta), .5 * (1 - xi) * (1 - eta * eta)]
    d += [[-xi * (1 - eta), -.5 * (1 - xi * xi)], [.5 * (1 - eta * eta), -eta * (1 + xi)],
          [-xi * (1 + eta), .5 * (1 - xi * xi)], [-.5 * (1 - eta * eta), -eta * (1 - xi)]]
    return np.array(N), np.array(d).T          # (8,), (2, 8)


def shape_q4(xi, eta):
    s = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    N = np.array([.25 * (1 + a * xi) * (1 + b * eta) for a, b in s])
    d = np.array([[.25 * a * (1 + b * eta) for a, b in s], [.25 * b * (1 + a * xi) for a, b in s]])
    return N, d


def rule(etype):
    if etype == "CPE8":
        return shape_q8, [(G3[i], G3[j], W3[i] * W3[j]) for j in range(3) for i in range(3)]
    return shape_q4, [(G2[i], G2[j], W2[i] * W2[j]) for j in range(2) for i in range(2)]


def geometry(xy, etype, thickness):
    """xy: (ne, npe, 2). Returns B (ne, nq, 3, 2*npe) with engineering shear, vol (ne, nq), N (nq, npe)."""
    shape, points = rule(etype)
    ne, npe = xy.shape[:2]
    B = np.zeros((ne, len(points), 3, 2 * npe))
    vol = np.zeros((ne, len(points)))
    Ns = np.zeros((len(points), npe))
    for q, (xi, eta, w) in enumerate(points):
        N, dN = shape(xi, eta)
        Ns[q] = N
        J = np.einsum("ij,ejk->eik", dN, xy)
        det = np.linalg.det(J)
        if np.any(det <= 0):
            raise ValueError("nonpositive Jacobian")
        g = np.linalg.solve(J, np.broadcast_to(dN, (ne, 2, npe)))
        B[:, q, 0, 0::2] = g[:, 0]
        B[:, q, 1, 1::2] = g[:, 1]
        B[:, q, 2, 0::2] = g[:, 1]
        B[:, q, 2, 1::2] = g[:, 0]
        vol[:, q] = det * w * thickness
    return B, vol, Ns


def elastic_D(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


def stiffness_rowsums(B, vol, D):
    """Row sums of |K_e| per element DOF: (ne, 2*npe), K_e = sum_q B^T D B vol."""
    K = np.einsum("eqai,eab,eqbj,eq->eij", B, D, B, vol)
    return np.abs(K).sum(axis=2)


def face_load(xy, etype, face, pressure, thickness):
    """Consistent nodal forces (npe, 2) of a pressure on a face; positive pressure pushes into the element."""
    npe = xy.shape[0]
    idx = (Q8_FACES if etype == "CPE8" else Q4_FACES)[face]
    f = np.zeros((npe, 2))
    if etype == "CPE8":
        pts, wts = G3, W3
        def line(s):
            return np.array([.5 * s * (s - 1), .5 * s * (s + 1), 1 - s * s]), np.array([s - .5, s + .5, -2 * s])
    else:
        pts, wts = G2, W2
        def line(s):
            return np.array([.5 * (1 - s), .5 * (1 + s)]), np.array([-.5, .5])
    X = xy[list(idx)]
    for s, w in zip(pts, wts):
        N, dN = line(s)
        t = dN @ X                                  # tangent along the face (counter-clockwise element)
        normal_out = np.array([t[1], -t[0]])        # |t| ds included
        for a, n in enumerate(idx):
            f[n] -= pressure * N[a] * normal_out * w * thickness
    return f
