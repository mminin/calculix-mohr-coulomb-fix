"""Verify the actual unsymmetrised tangent and its skew assembly kernel.

Usage: python3 verify/nonassociated.py MATERIAL_SO [ELEMENT_SO]
ELEMENT_SO exports mc_skew_element_ from the end of the patched e_c3d.f.
"""
import ctypes as ct
import sys
from pathlib import Path

import numpy as np

from material_point import Point, differentiate
from mc_reference import MohrCoulomb, to_vec
import edge


def states():
    material, paths = edge.load_paths()
    for associated in (False, True):
        m = dict(material)
        if associated:
            m["psi"] = m["phi"]
        for path in paths:
            yield m, np.asarray(path["strain"])
        mat = MohrCoulomb(m["E"], m["nu"], m["phi"], m["psi"], m["c"])
        rotation, _ = np.linalg.qr(np.random.default_rng(10010).normal(size=(3, 3)))
        for axes in (np.eye(3), rotation):
            # Face, sigma1=sigma2 edge, sigma2=sigma3 edge, respectively.
            for stress, active in ((np.array([(mat.rhs-2*m["c"])/mat.k, -m["c"], -2*m["c"]]), (1,)),
                                   (np.array([-.2*m["c"], -.2*m["c"], -.2*mat.k*m["c"]-mat.rhs]), (1, 3)),
                                   (np.array([(mat.rhs-2*m["c"])/mat.k, -2*m["c"], -2*m["c"]]), (1, 0))):
                # Plane order is (01,02,10,12,20,21).
                plastic = sum(mat.planes[a][1] for a in active)*m["c"]/m["E"]
                strain = to_vec(axes @ np.diag(mat.Cp @ stress + plastic) @ axes.T)
                yield m, np.array([strain])


def check_tangents(library):
    total = 0
    worst = discarded = 0.
    for material, strains in states():
        full = Point(library, material, full_tangent=True)
        symmetric = Point(library, material)
        state = np.zeros(7)
        for strain in strains:
            stress, updated, tangent, cut = full.update(strain, state)
            ss, pp, packed, old_cut = symmetric.update(strain, state)
            if cut < 1 or old_cut < 1:
                raise AssertionError("tangent regression requested a cutback")
            np.testing.assert_array_equal(stress, ss)
            np.testing.assert_array_equal(updated, pp)
            fd = differentiate(full, strain, state)
            error = np.abs(tangent-fd).max()/material["E"]
            if not np.isfinite(error) or error > 1e-6:
                raise AssertionError(f"full tangent error/E {error}")
            worst = max(worst, error)
            discarded = max(discarded, np.abs(packed-fd).max()/material["E"])
            state = updated
            total += 1
    print(f"full tangent: {total} states, max error/E {worst:.3e}; symmetric error/E up to {discarded:.3e}")


def check_element(library):
    function = ct.CDLL(str(Path(library).resolve())).mc_skew_element_
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    function.argtypes = [ct.POINTER(ct.c_int), array, ct.POINTER(ct.c_double), array, array]
    rng = np.random.default_rng(10011)
    total = 0
    for nodes in (4, 6, 8, 10, 11, 15, 20):
        for _ in range(4):
            gradients = np.asfortranarray(rng.normal(size=(4, 20)))
            matrix = rng.normal(size=(6, 6)); matrix = (matrix-matrix.T)/2
            packed = np.array([matrix[i, j] for j in range(1, 6) for i in range(j)])
            B = np.zeros((6, 3*nodes))
            for n in range(nodes):
                x, y, z = gradients[:3, n]
                B[:, 3*n:3*n+3] = [[x, 0, 0], [0, y, 0], [0, 0, z],
                                    [y, x, 0], [z, 0, x], [0, z, y]]
            weight = ct.c_double(.37)
            actual = np.zeros((60, 60), order="F")
            function(ct.byref(ct.c_int(nodes)), gradients, ct.byref(weight), packed, actual)
            np.testing.assert_allclose(actual[:3*nodes, :3*nodes], B.T@matrix@B*weight.value, atol=1e-12)
            np.testing.assert_array_equal(actual+actual.T, np.zeros((60, 60)))
            total += 1
    print(f"skew element assembly: {total} independent B^T C B checks pass")


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    check_tangents(sys.argv[1])
    if len(sys.argv) == 3:
        check_element(sys.argv[2])
