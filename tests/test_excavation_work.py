"""Analytic edge tractions and corrupt-field controls for the mechanism audit."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"verify"))
from excavation_work import audit, audit_archive, check_mesh


def fixture():
    xy = np.array([(0., 0.), (1., 0.), (1., 1.), (0., 1.),
                   (.5, 0.), (1., .5), (.5, 1.), (0., .5)])
    # Exact consistent nodal forces from uniform edge tractions: quadratic
    # edge corner weights are 1/6 and midside weights are 2/3.
    traction = np.array([(-1/6, -1/6), (1/6, -1/6), (1/6, 1/6), (-1/6, 1/6),
                         (0., -2/3), (2/3, 0.), (0., 2/3), (-2/3, 0.)])
    final = np.zeros((1, 27, 7)); final[:, :, 1:3] = [.001, .0005]
    final[:, :, 0] = np.sqrt(2/3*(.001**2+.0005**2))
    fixed = np.zeros((8, 2), dtype=bool); fixed[0] = True
    stress = np.tile([1., 1., .5, 0., 0., 0.], (1, 27, 1))
    return dict(coordinates=xy, connectivity=np.arange(8).reshape(1, 8),
                u_initial=np.zeros((8, 2)), u_final=xy*[.001, .0005],
                balancing_force=2*traction, fixed=fixed, gravity=np.zeros(2),
                density=np.zeros(1), thickness=np.ones(1), elastic=np.array([[1000., .25]]),
                yield_parameters=np.array([[30., 1., 1.]]), stress_initial=stress.copy(),
                stress_final=stress.copy(), state_initial=np.zeros((1, 27, 7)),
                state_final=final, factor=np.array(.5))


class ExcavationWorkTests(unittest.TestCase):
    def test_export_must_match_every_original_node_and_element(self):
        data = fixture()
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary)/"job.inp"
            original.write_text("*NODE\n"+"\n".join(
                f"{10*(i+1)},{x},{y},0." for i, (x, y) in enumerate(data["coordinates"]))+
                "\n*ELEMENT,TYPE=CPE8\n7,10,20,30,40,50,60,70,80\n")
            check_mesh(data, original)
            for case in ("missing", "coordinate", "connectivity"):
                bad = {key: value.copy() for key, value in data.items()}
                if case == "missing": bad["connectivity"] = bad["connectivity"][:0]
                elif case == "coordinate": bad["coordinates"][0, 0] += .1
                else: bad["connectivity"][0, :2] = bad["connectivity"][0, 1::-1]
                with self.subTest(case=case), self.assertRaisesRegex(ValueError, "complete original mesh"):
                    check_mesh(bad, original)

    def test_constant_stress_mechanism_balances_exact_edge_tractions(self):
        result = audit(fixture())
        self.assertTrue(result["passed"])
        self.assertEqual(result["mechanical_dofs"], 14)
        self.assertLess(result["maximum_independent_residual"], 1.e-14)
        self.assertAlmostEqual(result["internal_work"], .0015, places=14)
        self.assertAlmostEqual(result["plastic_work"], .0015, places=14)
        self.assertAlmostEqual(result["virtual_work_factor"], .5, places=14)

    def test_bad_forces_history_strain_supports_geometry_and_nonfinite_values_fail(self):
        for case in ("force", "history", "strain", "support", "geometry", "nan", "factor", "yield"):
            data = fixture()
            if case == "force": data["balancing_force"][2, 0] += .1
            elif case == "history": data["state_final"][0, 0, 0] = -.001
            elif case == "strain": data["state_final"][:, :, 1:3] = 0.
            elif case == "support": data["u_final"][0, 0] = .01
            elif case == "geometry": data["coordinates"][:, 1] = 0.
            elif case == "nan": data["stress_final"][0, 0, 0] = np.nan
            elif case == "factor": data["factor"] = np.array(.6)
            elif case == "yield": data["yield_parameters"][0, 2] = .5
            with self.subTest(case=case), self.assertRaises(ValueError):
                audit(data)

    def test_failed_or_changed_run_is_rejected_before_field_acceptance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for status in ({"exit": 201, "timeout": False}, {"exit": True, "timeout": False},
                           {"exit": 0, "timeout": True}, {"exit": 0, "timeout": False, "interrupted": True}):
                (root/"status.json").write_text(json.dumps(status))
                with self.subTest(status=status), self.assertRaisesRegex(ValueError, "did not complete"):
                    audit_archive(root/"missing.npz", root, root/"original.inp")
            (root/"status.json").write_text(json.dumps({"exit": 0, "timeout": False}))
            sources = {"input_sha256": "job.inp", "checkpoint_sha256": "job.rin",
                       "restart_sha256": "job.rout", "original_sha256": "original.inp"}
            metadata = {}
            for key, name in sources.items():
                (root/name).write_bytes(name.encode())
                metadata[key] = hashlib.sha256(name.encode()).hexdigest()
            (root/"manifest.json").write_text(json.dumps({"input_sha256": metadata["input_sha256"]}))
            np.savez(root/"fields.npz", **fixture(), metadata=np.array(json.dumps(metadata)))
            (root/"job.rout").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed source: restart_sha256"):
                audit_archive(root/"fields.npz", root, root/"original.inp")


if __name__ == "__main__":
    unittest.main()
