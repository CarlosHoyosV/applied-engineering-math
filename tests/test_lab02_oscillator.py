"""Unit tests for Lab 02: 1-DOF Bode, 2-DOF modal eigensolver, TMD, RK4, and Radix-2 FFT."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab02_oscillator import (
    compute_single_sided_spectrum,
    fft_radix2,
    render_bode_fft_svg,
    simulate_1dof_rk4,
    solve_1dof_bode,
    solve_2dof_frf,
    solve_2dof_modal,
)


class TestLab02Oscillator(unittest.TestCase):
    """Verify 1-DOF resonance, 2-DOF modal orthogonality, TMD anti-resonance, and FFT."""

    def test_1dof_bode_exact_points(self) -> None:
        zeta = 0.1
        bode = solve_1dof_bode(m=10.0, k=1000.0, zeta=zeta, r_min=0.001, r_max=2.0, n_points=1000)
        self.assertAlmostEqual(bode.mag_linear[0], 1.0, places=4)
        self.assertAlmostEqual(bode.r_peak, math.sqrt(1.0 - 2.0 * zeta * zeta), places=10)

        # Evaluate directly at r = 1.0 via tight sweep
        b_res = solve_1dof_bode(m=10.0, k=1000.0, zeta=zeta, r_min=1.0, r_max=1.5, n_points=2)
        self.assertAlmostEqual(b_res.mag_linear[0], 1.0 / (2.0 * zeta), places=9)
        self.assertAlmostEqual(b_res.phase_deg[0], -90.0, places=9)

    def test_2dof_symmetric_eigenproblem_and_orthogonality(self) -> None:
        m = 5.0
        k = 2000.0
        modal = solve_2dof_modal(m1=m, m2=m, k1=k, k2=k, k3=k)
        self.assertAlmostEqual(modal.omega_sq[0], k / m, places=9)
        self.assertAlmostEqual(modal.omega_sq[1], 3.0 * k / m, places=9)

        phi1, phi2 = modal.mode_shapes_m_orthonormal
        # M-orthonormality: Phi^T M Phi = I
        self.assertAlmostEqual(m * phi1[0] ** 2 + m * phi1[1] ** 2, 1.0, places=12)
        self.assertAlmostEqual(m * phi2[0] ** 2 + m * phi2[1] ** 2, 1.0, places=12)
        self.assertAlmostEqual(m * phi1[0] * phi2[0] + m * phi1[1] * phi2[1], 0.0, places=12)

        # K-orthogonality: Phi^T K Phi = diag(w1^2, w2^2)
        kmat = [[2.0 * k, -k], [-k, 2.0 * k]]
        for idx, phi in enumerate((phi1, phi2)):
            rq = (
                phi[0] * (kmat[0][0] * phi[0] + kmat[0][1] * phi[1])
                + phi[1] * (kmat[1][0] * phi[0] + kmat[1][1] * phi[1])
            )
            self.assertAlmostEqual(rq, modal.omega_sq[idx], places=9)

    def test_tmd_antiresonance_zero(self) -> None:
        m2 = 1.5
        k2 = 6000.0
        f_tune = math.sqrt(k2 / m2) / (2.0 * math.pi)
        frf = solve_2dof_frf(m1=12.0, m2=m2, k1=48000.0, k2=k2, k3=0.0, freqs_hz=[f_tune])
        self.assertLess(frf["h11_mag"][0], 1e-12)

    def test_fft_radix2_parseval_and_harmonics(self) -> None:
        n = 512
        fs = 512.0
        sig = [
            2.5 * math.sin(2.0 * math.pi * 20.0 * i / fs) + 1.1 * math.cos(2.0 * math.pi * 45.0 * i / fs)
            for i in range(n)
        ]
        spec = fft_radix2(sig)
        time_energy = sum(v * v for v in sig)
        freq_energy = sum(abs(c) ** 2 for c in spec) / n
        self.assertAlmostEqual(time_energy, freq_energy, places=9)

        freqs, amps = compute_single_sided_spectrum(sig, fs=fs, apply_hann=True)
        idx_20 = freqs.index(20.0)
        idx_45 = freqs.index(45.0)
        self.assertAlmostEqual(amps[idx_20], 2.5, places=1)
        self.assertAlmostEqual(amps[idx_45], 1.1, places=1)

        with self.assertRaises(ValueError):
            fft_radix2([1.0, 2.0, 3.0])

    def test_rk4_vs_bode_steady_state_consistency(self) -> None:
        m, k, zeta = 10.0, 40000.0, 0.12
        f_drive = 15.0
        amp = 100.0
        _, disp = simulate_1dof_rk4(m, k, zeta, f1_hz=f_drive, amp1_n=amp, dt=0.0005, n_steps=4096)
        steady_max = max(abs(v) for v in disp[3072:])

        fn = math.sqrt(k / m) / (2.0 * math.pi)
        r = f_drive / fn
        expected = (amp / k) / math.hypot(1.0 - r * r, 2.0 * zeta * r)
        rel_err = abs(steady_max - expected) / expected
        self.assertLess(rel_err, 0.02)

    def test_svg_and_html_audit(self) -> None:
        bode = solve_1dof_bode(12.0, 48000.0, 0.08)
        _, disp = simulate_1dof_rk4(12.0, 48000.0, 0.08, f1_hz=30.0, amp1_n=100.0, dt=0.001, n_steps=1024)
        freqs, amps = compute_single_sided_spectrum(disp, fs=1000.0, apply_hann=True)
        svg = render_bode_fft_svg(bode, freqs, amps, f_drive_hz=30.0)
        self.assertIn("<svg", svg)
        self.assertIn("#0284C7", svg)

        html_path = REPO_ROOT / "docs" / "lab02_oscillator.html"
        self.assertTrue(html_path.is_file())
        html_txt = html_path.read_text(encoding="utf-8")
        self.assertNotIn("<script src=\"http", html_txt)
        self.assertNotIn("<link href=\"http", html_txt)
        self.assertIn("border-radius: 0 !important", html_txt)


if __name__ == "__main__":
    unittest.main()
