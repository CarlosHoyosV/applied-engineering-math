"""Unit tests for Lab 01: Cauchy tensor, 2D/3D Mohr circles, eigenvalues, and yield."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab01_mohr import (
    StressTensor,
    analyze_stress_state,
    render_mohr_yield_svg,
    tresca_envelope_vertices,
    von_mises_envelope_points,
)


class TestLab01Mohr(unittest.TestCase):
    """Verify spectral decomposition, invariants, Mohr 3D circles, and yield bounds."""

    def test_uniaxial_tension(self) -> None:
        res = analyze_stress_state(StressTensor(sx=150.0, sy=0.0, txy=0.0), sy_yield=250.0)
        self.assertAlmostEqual(res.principal_stresses[0], 150.0, places=9)
        self.assertAlmostEqual(res.principal_stresses[1], 0.0, places=9)
        self.assertAlmostEqual(res.principal_stresses[2], 0.0, places=9)
        self.assertAlmostEqual(res.von_mises_stress, 150.0, places=9)
        self.assertAlmostEqual(res.tresca_stress, 150.0, places=9)
        self.assertAlmostEqual(res.tresca_to_vm_ratio, 1.0, places=9)

    def test_pure_shear_exact_ratio(self) -> None:
        res = analyze_stress_state(StressTensor(sx=0.0, sy=0.0, txy=100.0), sy_yield=250.0)
        self.assertAlmostEqual(res.principal_stresses[0], 100.0, places=9)
        self.assertAlmostEqual(res.principal_stresses[1], 0.0, places=9)
        self.assertAlmostEqual(res.principal_stresses[2], -100.0, places=9)
        self.assertAlmostEqual(res.tresca_stress, 200.0, places=9)
        self.assertAlmostEqual(res.von_mises_stress, 100.0 * math.sqrt(3.0), places=9)
        self.assertAlmostEqual(res.tresca_to_vm_ratio, 2.0 / math.sqrt(3.0), places=12)

    def test_hydrostatic_zero_deviatoric(self) -> None:
        res = analyze_stress_state(StressTensor(sx=120.0, sy=120.0, sz=120.0), sy_yield=250.0)
        self.assertAlmostEqual(res.von_mises_stress, 0.0, places=12)
        self.assertAlmostEqual(res.tresca_stress, 0.0, places=12)
        self.assertTrue(math.isinf(res.fos_von_mises))
        self.assertTrue(math.isinf(res.fos_tresca))

    def test_same_sign_plane_stress_3d_tau_max(self) -> None:
        # Both in-plane principal stresses positive => sigma_3 = 0 => tau_max_3d = 180 / 2 = 90 MPa
        res = analyze_stress_state(StressTensor(sx=180.0, sy=120.0, txy=0.0), sy_yield=250.0)
        self.assertEqual(tuple(round(v, 6) for v in res.principal_stresses), (180.0, 120.0, 0.0))
        self.assertAlmostEqual(res.tau_max_3d, 90.0, places=9)

    def test_general_3d_jacobi_reconstruction_and_invariants(self) -> None:
        t = StressTensor(sx=140.0, sy=-50.0, sz=80.0, txy=45.0, tyz=-30.0, tzx=60.0)
        res = analyze_stress_state(t, sy_yield=250.0)
        s1, s2, s3 = res.principal_stresses
        self.assertGreaterEqual(s1, s2)
        self.assertGreaterEqual(s2, s3)

        # Invariant preservation
        self.assertAlmostEqual(s1 + s2 + s3, res.invariants[0], places=7)
        self.assertAlmostEqual(s1 * s2 + s2 * s3 + s3 * s1, res.invariants[1], places=5)
        self.assertAlmostEqual(s1 * s2 * s3, res.invariants[2], places=3)

        # Eigenvector orthonormality Q^T Q = I and reconstruction Q Lambda Q^T = sigma
        vecs = res.principal_vectors
        for i in range(3):
            for j in range(3):
                dot = sum(vecs[i][k] * vecs[j][k] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=9)

        mat = t.as_matrix()
        evals = res.principal_stresses
        for r in range(3):
            for c in range(3):
                reconstructed = sum(evals[k] * vecs[k][r] * vecs[k][c] for k in range(3))
                self.assertAlmostEqual(reconstructed, mat[r][c], places=7)

    def test_tresca_von_mises_ratio_bounds(self) -> None:
        states = [
            StressTensor(100, 0, 0),
            StressTensor(100, 100, 0),
            StressTensor(100, -100, 0),
            StressTensor(160, 80, 0, 40, 20, -15),
            StressTensor(-90, 45, 10, 60, -25, 30),
        ]
        upper = 2.0 / math.sqrt(3.0) + 1e-12
        for st in states:
            res = analyze_stress_state(st, sy_yield=250.0)
            self.assertGreaterEqual(res.tresca_to_vm_ratio, 1.0 - 1e-12)
            self.assertLessEqual(res.tresca_to_vm_ratio, upper)

    def test_envelopes_svg_and_html_audit(self) -> None:
        res = analyze_stress_state(StressTensor(sx=120.0, sy=0.0, txy=75.0), sy_yield=250.0)
        vm_pts = von_mises_envelope_points(250.0, n_points=72)
        tr_pts = tresca_envelope_vertices(250.0)
        self.assertEqual(len(vm_pts), 73)
        self.assertEqual(len(tr_pts), 7)
        svg = render_mohr_yield_svg(res)
        self.assertIn("<svg", svg)
        self.assertIn("#0284C7", svg)
        self.assertIn("#B91C1C", svg)

        html_path = REPO_ROOT / "docs" / "lab01_mohr.html"
        self.assertTrue(html_path.is_file())
        html_txt = html_path.read_text(encoding="utf-8")
        self.assertNotIn("<script src=\"http", html_txt)
        self.assertNotIn("<link href=\"http", html_txt)
        self.assertIn("border-radius: 0 !important", html_txt)
        self.assertIn("#0284C7", html_txt)


if __name__ == "__main__":
    unittest.main()
