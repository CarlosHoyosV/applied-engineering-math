"""CLI runner for Lab 03: Galerkin weak-form FEM & 2D heat conduction PDE / Fourier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from eng_math.lab03_galerkin_heat2d import (
    galerkin_convergence_study,
    render_galerkin_heat2d_svg,
    solve_galerkin_convective_fin,
    solve_heat2d_fd_sor,
    solve_heat2d_fourier,
    solve_rayleigh_ritz_bar,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 03: Galerkin FEM & 2D Heat Conduction PDE")
    parser.add_argument("--n-elem", type=int, default=16, help="Number of 1D P1 elements for fin")
    parser.add_argument("--ml", type=float, default=1.5, help="Dimensionless fin parameter mL")
    parser.add_argument("--n-terms", type=int, default=31, help="Odd Fourier series terms")
    parser.add_argument("--colormap", choices=("inferno", "viridis"), default="inferno")
    parser.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for JSON and SVG")
    args = parser.parse_args()

    conv = galerkin_convergence_study()
    fin = solve_galerkin_convective_fin(n_elem=args.n_elem, ml=args.ml)
    ritz = solve_rayleigh_ritz_bar(n_terms=4)
    fourier = solve_heat2d_fourier(lx=1.0, ly=1.0, t_base=100.0, t_amb=20.0, n_terms=args.n_terms, nx=31, ny=31)
    sor = solve_heat2d_fd_sor(lx=1.0, ly=1.0, t_base=100.0, t_amb=20.0, nx=31, ny=31, biot_tip=0.0)

    summary = {
        "galerkin_bar": {
            "l2_rate": round(conv["l2_rate"], 4),
            "h1_rate": round(conv["h1_rate"], 4),
            "finest_n_elem": conv["finest"].n_elem,
            "finest_nodal_rel_error": round(conv["finest"].max_nodal_rel_error, 6),
        },
        "rayleigh_ritz_4terms": {
            "u_tip_rr": round(ritz["u_tip_rr"], 6),
            "u_tip_exact": round(ritz["u_tip_exact"], 6),
            "tip_rel_error": round(ritz["tip_rel_error"], 6),
        },
        "galerkin_fin": {
            "n_elem": args.n_elem,
            "mL": args.ml,
            "max_nodal_rel_error": round(fin.max_nodal_rel_error, 6),
        },
        "heat2d": {
            "fourier_center_T": round(fourier["center_T"], 5),
            "sor_center_T": round(sor["center_T"], 5),
            "sor_iterations": sor["iterations"],
            "colormap": args.colormap,
        },
    }
    print(json.dumps(summary, indent=2))

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "lab03_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (args.out_dir / "lab03_galerkin_heat2d.svg").write_text(
            render_galerkin_heat2d_svg(conv, fourier, colormap=args.colormap),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
