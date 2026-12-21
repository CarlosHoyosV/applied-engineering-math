"""CLI runner for Lab 01: Cauchy stress tensor, 2D/3D Mohr circles, and yield criteria."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab01_mohr import StressTensor, analyze_stress_state, render_mohr_yield_svg


BENCHMARKS: dict[str, StressTensor] = {
    "uniaxial_tension": StressTensor(sx=150.0, sy=0.0, txy=0.0),
    "pure_shear": StressTensor(sx=0.0, sy=0.0, txy=100.0),
    "pressure_vessel_2_1": StressTensor(sx=160.0, sy=80.0, txy=0.0),
    "shaft_bending_torsion": StressTensor(sx=120.0, sy=0.0, txy=75.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 01: Cauchy Tensor, Mohr Circle & Yield Criteria")
    parser.add_argument("--sx", type=float, default=None, help="Normal stress sigma_x [MPa]")
    parser.add_argument("--sy", type=float, default=0.0, help="Normal stress sigma_y [MPa]")
    parser.add_argument("--sz", type=float, default=0.0, help="Normal stress sigma_z [MPa]")
    parser.add_argument("--txy", type=float, default=0.0, help="Shear stress tau_xy [MPa]")
    parser.add_argument("--tyz", type=float, default=0.0, help="Shear stress tau_yz [MPa]")
    parser.add_argument("--tzx", type=float, default=0.0, help="Shear stress tau_zx [MPa]")
    parser.add_argument("--sy-yield", type=float, default=250.0, help="Material yield strength Sy [MPa]")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for JSON and SVG")
    args = parser.parse_args()

    if args.sx is not None:
        tensor = StressTensor(
            sx=args.sx,
            sy=args.sy,
            sz=args.sz,
            txy=args.txy,
            tyz=args.tyz,
            tzx=args.tzx,
        )
        res = analyze_stress_state(tensor, sy_yield=args.sy_yield)
        payload = {
            "principal_stresses_MPa": [round(v, 4) for v in res.principal_stresses],
            "invariants_I1_I2_I3": [round(v, 4) for v in res.invariants],
            "J2_MPa2": round(res.deviatoric_j2, 4),
            "tau_max_3d_MPa": round(res.tau_max_3d, 4),
            "theta_p_deg": round(res.plane_theta_p_deg, 4),
            "von_mises_MPa": round(res.von_mises_stress, 4),
            "tresca_MPa": round(res.tresca_stress, 4),
            "fos_von_mises": round(res.fos_von_mises, 4),
            "fos_tresca": round(res.fos_tresca, 4),
            "tresca_to_vm_ratio": round(res.tresca_to_vm_ratio, 6),
        }
        print(json.dumps(payload, indent=2))
        if args.out_dir is not None:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "lab01_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            (args.out_dir / "lab01_mohr_yield.svg").write_text(render_mohr_yield_svg(res), encoding="utf-8")
        return

    rows = []
    for name, tensor in BENCHMARKS.items():
        res = analyze_stress_state(tensor, sy_yield=args.sy_yield)
        rows.append(
            {
                "case": name,
                "s1_s2_s3": [round(v, 2) for v in res.principal_stresses],
                "tau_max": round(res.tau_max_3d, 2),
                "von_mises": round(res.von_mises_stress, 2),
                "tresca": round(res.tresca_stress, 2),
                "fos_vm": round(res.fos_von_mises, 3),
                "fos_tr": round(res.fos_tresca, 3),
                "ratio_tr_vm": round(res.tresca_to_vm_ratio, 4),
            }
        )
    print(json.dumps({"sy_yield_MPa": args.sy_yield, "benchmarks": rows}, indent=2))
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "lab01_benchmarks.json").write_text(
            json.dumps({"sy_yield_MPa": args.sy_yield, "benchmarks": rows}, indent=2),
            encoding="utf-8",
        )
        rep = analyze_stress_state(BENCHMARKS["shaft_bending_torsion"], sy_yield=args.sy_yield)
        (args.out_dir / "lab01_mohr_yield.svg").write_text(render_mohr_yield_svg(rep), encoding="utf-8")


if __name__ == "__main__":
    main()
