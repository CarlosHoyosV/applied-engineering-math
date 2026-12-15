"""CLI runner for Lab 02: 1-DOF/2-DOF damped oscillator, Bode plot, and Radix-2 FFT."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab02_oscillator import (
    compute_single_sided_spectrum,
    render_bode_fft_svg,
    simulate_1dof_rk4,
    simulate_2dof_rk4,
    solve_1dof_bode,
    solve_2dof_modal,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 02: Damped Oscillator, Bode FRF & Radix-2 FFT")
    parser.add_argument("--mode", choices=("1dof", "2dof"), default="1dof")
    parser.add_argument("--m1", type=float, default=12.0, help="Primary mass m1 [kg]")
    parser.add_argument("--k1", type=float, default=48000.0, help="Primary stiffness k1 [N/m]")
    parser.add_argument("--zeta", type=float, default=0.08, help="Damping ratio zeta")
    parser.add_argument("--m2", type=float, default=1.2, help="Secondary mass m2 [kg] (2-DOF)")
    parser.add_argument("--k2", type=float, default=4800.0, help="Coupling stiffness k2 [N/m] (2-DOF)")
    parser.add_argument("--k3", type=float, default=0.0, help="Ground stiffness k3 [N/m] (2-DOF)")
    parser.add_argument("--rpm", type=float, default=1800.0, help="Shaft speed [RPM]")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for JSON and SVG")
    args = parser.parse_args()

    f_drive = args.rpm / 60.0
    dt = 0.001
    n_steps = 2048
    fs = 1.0 / dt

    bode1 = solve_1dof_bode(args.m1, args.k1, args.zeta)
    _, disp1 = simulate_1dof_rk4(
        args.m1,
        args.k1,
        args.zeta,
        f1_hz=f_drive,
        amp1_n=100.0,
        f2_hz=2.0 * f_drive,
        amp2_n=35.0,
        dt=dt,
        n_steps=n_steps,
    )
    fft_f, fft_a = compute_single_sided_spectrum(disp1[1024:], fs=fs, apply_hann=True)
    peak_idx = max(range(len(fft_a)), key=lambda i: fft_a[i])

    summary: dict = {
        "mode": args.mode,
        "drive_freq_Hz": round(f_drive, 3),
        "1dof": {
            "f_n_Hz": round(bode1.f_n, 4),
            "r_peak": round(bode1.r_peak, 4) if bode1.r_peak is not None else None,
            "h_peak": round(bode1.h_peak, 4) if bode1.h_peak is not None else None,
            "fft_dominant_Hz": round(fft_f[peak_idx], 3),
            "fft_dominant_amp_m": round(fft_a[peak_idx], 6),
        },
    }

    if args.mode == "2dof":
        modal = solve_2dof_modal(args.m1, args.m2, args.k1, args.k2, args.k3)
        _, x1, x2 = simulate_2dof_rk4(
            args.m1,
            args.m2,
            args.k1,
            args.k2,
            args.k3,
            c1=20.0,
            c2=8.0,
            c3=0.0,
            f1_hz=f_drive,
            amp1_n=100.0,
            dt=dt,
            n_steps=n_steps,
        )
        summary["2dof"] = {
            "freqs_Hz": [round(f, 4) for f in modal.freqs_hz],
            "mode1": [round(v, 4) for v in modal.mode_shapes_m_orthonormal[0]],
            "mode2": [round(v, 4) for v in modal.mode_shapes_m_orthonormal[1]],
            "steady_x1_max_mm": round(max(abs(v) for v in x1[1024:]) * 1000.0, 4),
            "steady_x2_max_mm": round(max(abs(v) for v in x2[1024:]) * 1000.0, 4),
        }

    print(json.dumps(summary, indent=2))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "lab02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out_dir / "lab02_bode_fft.svg").write_text(
            render_bode_fft_svg(bode1, fft_f, fft_a, f_drive_hz=f_drive),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
