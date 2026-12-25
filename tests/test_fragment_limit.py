"""Analytic three-cell bound, nine-plane LP and corrupt-witness controls."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"verify"))
from fragment_limit import audit, support


def fixture():
    nodes, elements, labels = {}, {}, {}
    for e in range(3):
        xy = [(e, 0.), (e+1., 0.), (e+1., 1.), (e, 1.),
              (e+.5, 0.), (e+1., .5), (e+.5, 1.), (e, .5)]
        ns = []
        for point in xy:
            if point not in labels:
                labels[point] = len(labels)+1
                nodes[labels[point]] = point
            ns.append(labels[point])
        elements[e+1] = ns
    text = "*NODE,NSET=NALL\n"+"".join(f"{n},{x},{y}\n" for n, (x,y) in nodes.items())
    text += "*ELEMENT,TYPE=CPE8,ELSET=EALL\n"+"".join(
        f"{e},"+",".join(map(str, ns))+"\n" for e, ns in elements.items())
    text += f"""*NSET,NSET=FIXED
{labels[0.,0.]},{labels[0.,1.]},{labels[0.,.5]}
*MATERIAL,NAME=ROCK
*ELASTIC
1000.,.25,0.
1000.,.25,1.
*MOHR COULOMB
30.,30.,0.
30.,30.,1.
*MOHR COULOMB HARDENING
1e12,0.,0.
1.,0.,1.
*DENSITY
1.
*SOLID SECTION,ELSET=EALL,MATERIAL=ROCK
1.
*AMPLITUDE,NAME=ONE
0.,1.,1.,1.
*AMPLITUDE,NAME=UP
0.,0.,1.,1.
*AMPLITUDE,NAME=DOWN
0.,1.,1.,0.
*BOUNDARY
FIXED,1,2,0.
*STEP,INC=100
*STATIC
1.,1.
*TEMPERATURE
NALL,0.
*CLOAD,AMPLITUDE=ONE
1,1,0.
*END STEP
*STEP,INC=2000
*STATIC
.02,1.,1e-6,.05
*TEMPERATURE,AMPLITUDE=ONE
NALL,1.
*DLOAD,AMPLITUDE=UP
EALL,GRAV,1.,1.,0.,0.
*CLOAD,AMPLITUDE=DOWN
1,1,0.
*END STEP
"""
    # Connector ux=x-1, uy=0: trace=radius=1. The fragment translates
    # rigidly by (1,0). D=.5, G.v=.5+1=1.5, hence lambda<=1/3.
    exclusive = sorted([labels[1.5, 0.], labels[1.5, 1.]])
    witness = dict(connector=2, fragment=[3], center=[2.5,.5], rotation_scale=1.,
                   velocity_parameters=[1.,0.,0.]+[a for n in exclusive for a in (.5,0.)],
                   cutoff_ratio=.5)
    return text, witness


class FragmentLimitTests(unittest.TestCase):
    def run_audit(self, text, witness):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"job.inp"
            path.write_text(text)
            witness = dict(witness, original_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            return audit(path, witness)

    def test_exact_three_cell_edge_mechanism(self):
        result = self.run_audit(*fixture())
        self.assertTrue(result["passed"])
        self.assertEqual(result["original_elements"], 3)
        self.assertAlmostEqual(result["dissipation"], .5, places=13)
        self.assertAlmostEqual(result["gravity_work"], 1.5, places=13)
        self.assertAlmostEqual(result["numerical_upper_bound"], 1/3, places=13)
        self.assertGreater(result["reported_upper_bound"], 1/3)

    def test_support_matches_all_nine_principal_planes(self):
        rng = np.random.default_rng(237)
        for phi in (15., 67.2773):
            s = np.sin(np.deg2rad(phi)); k = (1+s)/(1-s)
            planes = []
            for i in range(3):
                for j in range(3):
                    if i != j:
                        row = np.zeros(3); row[i] = k; row[j] = -1.
                        planes.append(row)
            for ratio in (0., .2807956061, 10.):
                for _ in range(24):
                    strain = rng.normal(size=(2,2)); strain = .5*(strain+strain.T)
                    eigen = np.r_[np.linalg.eigvalsh(strain), 0.]
                    trace = np.trace(strain)
                    radius = np.hypot(strain[0,0]-strain[1,1], 2*strain[0,1])
                    result = linprog(-eigen, A_ub=np.vstack((planes, np.eye(3))),
                                     b_ub=np.r_[np.full(6,2*np.sqrt(k)), np.full(3,ratio)],
                                     bounds=[(None,None)]*3, method="highs")
                    finite = trace >= s*radius
                    self.assertEqual(result.status, 0 if finite else 3)
                    if finite:
                        self.assertAlmostEqual(-result.fun, support(trace,radius,phi,1.,ratio), places=10)

    def test_static_yield_bound_is_independent_of_dilation(self):
        text, witness = fixture()
        associated = self.run_audit(text, witness)
        nonassociated = self.run_audit(text.replace("30.,30.,", "30.,10.,"), witness)
        self.assertEqual(associated["numerical_upper_bound"], nonassociated["numerical_upper_bound"])

    def test_multiple_materials_use_original_connector_assignment(self):
        text, witness = fixture()
        text = text.replace("*MATERIAL,NAME=ROCK", "*ELSET,ELSET=MAIN\n1\n"
                            "*ELSET,ELSET=CONNECTOR_AND_FRAGMENT\n2,3\n*MATERIAL,NAME=ROCK")
        text = text.replace("*SOLID SECTION,ELSET=EALL", "*SOLID SECTION,ELSET=MAIN")
        other = """*MATERIAL,NAME=OTHER
*ELASTIC
1000.,.25,0.
1000.,.25,1.
*MOHR COULOMB
30.,10.,0.
30.,10.,1.
*MOHR COULOMB HARDENING
1e12,0.,0.
2.,0.,1.
*DENSITY
1.
*SOLID SECTION,ELSET=CONNECTOR_AND_FRAGMENT,MATERIAL=OTHER
1.
"""
        text = text.replace("*AMPLITUDE,NAME=ONE", other+"*AMPLITUDE,NAME=ONE")
        result = self.run_audit(text, witness)
        self.assertEqual(result["cohesion"], 2.)
        self.assertAlmostEqual(result["numerical_upper_bound"], 2/3, places=13)
        for bad in (text.replace("2,3\n*MATERIAL", "1,2,3\n*MATERIAL"),
                    text.replace("2,3\n*MATERIAL", "2\n*MATERIAL"),
                    text.replace("MATERIAL=OTHER", "MATERIAL=MISSING"),
                    text.replace("*DENSITY\n1.\n*SOLID SECTION,ELSET=CONNECTOR", "*DENSITY\n2.\n*SOLID SECTION,ELSET=CONNECTOR"),
                    text.replace("ELSET=CONNECTOR_AND_FRAGMENT,MATERIAL=OTHER\n1.", "ELSET=CONNECTOR_AND_FRAGMENT,MATERIAL=OTHER\n2.")):
            with self.subTest(bad=bad[-200:]), self.assertRaises(ValueError):
                self.run_audit(bad, witness)

    def test_bad_witnesses_and_moving_supports_fail(self):
        for case in ("touch", "cone", "nan", "size", "support", "duplicate", "reverse"):
            text, witness = fixture()
            if case == "touch": witness["fragment"] = [1,3]
            elif case == "cone": witness["velocity_parameters"][1] = 10.
            elif case == "nan": witness["velocity_parameters"][0] = float("nan")
            elif case == "size": witness["velocity_parameters"].pop()
            elif case == "support":
                text = text.replace("FIXED,1,2,0.", "FIXED,1,2,0.\n9,1,2,0.")
            elif case == "duplicate": witness["fragment"] = [3,3]
            elif case == "reverse": witness["velocity_parameters"] = [-v for v in witness["velocity_parameters"]]
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.run_audit(text, witness)

    def test_unsupported_models_and_changed_input_fail(self):
        original, witness = fixture()
        for text in (original.replace("TYPE=CPE8", "TYPE=CPE8R"),
                     original.replace("*NODE,NSET=NALL", "*NODE,NSET=NALL,SYSTEM=C"),
                     original.replace("*STEP,INC=2000", "*STEP,INC=2000,NLGEOM=YES"),
                     original.replace("*CLOAD,AMPLITUDE=DOWN", "*CLOAD,AMPLITUDE=UP"),
                     original.replace("1.,0.,1.\n*DENSITY", "1.,.1,1.\n*DENSITY"),
                     original+"*MPC\n", original+"*BOUNDARY\n1,1,2,0.\n",
                     original.replace("NALL,1.\n*DLOAD", "NALL,.5\n*DLOAD")):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                self.run_audit(text, witness)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"job.inp"; path.write_text(original)
            with self.assertRaisesRegex(ValueError, "changed original"):
                audit(path, dict(witness, original_sha256="changed"))


if __name__ == "__main__":
    unittest.main()
