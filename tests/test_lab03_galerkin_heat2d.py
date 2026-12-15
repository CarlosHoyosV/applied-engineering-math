"""Unit tests for Lab 03: Galerkin FEM, Rayleigh-Ritz, 2D heat PDE, colormaps, and Pages hub."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab03_galerkin_heat2d import (
    galerkin_convergence_study,
    render_galerkin_heat2d_svg,
    sample_colormap,
    solve_galerkin_convective_fin,
    solve_heat2d_fd_sor,
    solve_heat2d_fourier,
    solve_rayleigh_ritz_bar,
)


def _rel_luminance(hex_color: str) -> float:
    c = hex_color.lstrip("#")
    r, g, b = int(c[0:2], 16) / 255.0, int(c[2:4], 16) / 255.0, int(c[4:6], 16) / 255.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class TestLab03GalerkinHeat2D(unittest.TestCase):
    """Verify Galerkin weak form convergence, Rayleigh-Ritz, 2D heat PDE, and colormaps."""

    def test_galerkin_bar_convergence_and_symmetry(self) -> None:
        study = galerkin_convergence_study()
        self.assertGreaterEqual(study["l2_rate"], 1.90)
        self.assertLessEqual(study["l2_rate"], 2.10)
        finest = study["finest"]
        self.assertLess(finest.max_nodal_rel_error, 0.002)

        k_mat = finest.k_global
        for i in range(len(k_mat)):
            for j in range(len(k_mat)):
                self.assertAlmostEqual(k_mat[i][j], k_mat[j][i], places=10)

    def test_galerkin_convective_fin_accuracy(self) -> None:
        fin = solve_galerkin_convective_fin(n_elem=16, length=0.1, ml=1.5, theta_base=100.0)
        self.assertLess(fin.max_nodal_rel_error, 0.005)

    def test_rayleigh_ritz_bar(self) -> None:
        ritz = solve_rayleigh_ritz_bar(n_terms=4)
        self.assertLess(ritz["tip_rel_error"], 0.005)

    def test_fourier_2d_midpoint_and_no_overflow(self) -> None:
        # Exact analytical identity on a unit square: T(0.5, 0.5) = T_amb + 0.25*(T_base - T_amb)
        res = solve_heat2d_fourier(lx=1.0, ly=1.0, t_base=100.0, t_amb=20.0, n_terms=99, nx=31, ny=31)
        self.assertAlmostEqual(res["center_T"], 40.0, places=5)

    def test_fd_sor_matches_fourier_and_maximum_principle(self) -> None:
        fourier = solve_heat2d_fourier(lx=1.0, ly=1.0, t_base=100.0, t_amb=20.0, n_terms=45, nx=31, ny=31)
        sor = solve_heat2d_fd_sor(lx=1.0, ly=1.0, t_base=100.0, t_amb=20.0, nx=31, ny=31, biot_tip=0.0)
        rel_diff = abs(sor["center_T"] - fourier["center_T"]) / (100.0 - 20.0)
        self.assertLess(rel_diff, 0.005)

        for row in sor["T"]:
            for val in row:
                self.assertGreaterEqual(val, 20.0 - 1e-9)
                self.assertLessEqual(val, 100.0 + 1e-9)

    def test_scientific_colormaps_and_prohibited(self) -> None:
        for cmap in ("inferno", "viridis"):
            lums = [_rel_luminance(sample_colormap(cmap, i / 10.0)) for i in range(11)]
            for a, b in zip(lums, lums[1:]):
                self.assertGreaterEqual(b, a - 1e-4)

        for bad in ("jet", "rainbow", "turbo"):
            with self.assertRaises(ValueError):
                sample_colormap(bad, 0.5)

    def test_svg_and_html_pages_audit(self) -> None:
        conv = galerkin_convergence_study()
        heat = solve_heat2d_fourier(n_terms=21, nx=21, ny=21)
        svg = render_galerkin_heat2d_svg(conv, heat, colormap="viridis")
        self.assertIn("<svg", svg)

        for fname in ("lab03_galerkin_heat2d.html", "index.html"):
            p = REPO_ROOT / "docs" / fname
            self.assertTrue(p.is_file())
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("<script src=\"http", txt)
            self.assertNotIn("<link href=\"http", txt)
            self.assertIn("border-radius: 0 !important", txt)

        hub = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for target in ("lab01_mohr.html", "lab02_oscillator.html", "lab03_galerkin_heat2d.html"):
            self.assertIn(target, hub)


if __name__ == "__main__":
    unittest.main()
