"""Lab 01: Cauchy stress tensor, 2D/3D Mohr's circle, eigenvalues, and yield envelopes."""

from __future__ import annotations

import math
from dataclasses import dataclass

from eng_math.palette import COLORS, STROKES


@dataclass(frozen=True)
class StressTensor:
    """Symmetric 3D Cauchy stress tensor components in MPa."""

    sx: float
    sy: float
    sz: float = 0.0
    txy: float = 0.0
    tyz: float = 0.0
    tzx: float = 0.0

    def as_matrix(self) -> list[list[float]]:
        """Return 3x3 symmetric matrix representation."""
        return [
            [float(self.sx), float(self.txy), float(self.tzx)],
            [float(self.txy), float(self.sy), float(self.tyz)],
            [float(self.tzx), float(self.tyz), float(self.sz)],
        ]


@dataclass(frozen=True)
class MohrCircleSpec:
    """Center and radius of a Mohr circle in (sigma, tau) space."""

    name: str
    center: float
    radius: float


@dataclass(frozen=True)
class MohrYieldAnalysis:
    """Complete spectral, Mohr circle, and multiaxial yield evaluation."""

    tensor: StressTensor
    sy_yield: float
    principal_stresses: tuple[float, float, float]
    principal_vectors: tuple[tuple[float, float, float], ...]
    invariants: tuple[float, float, float]
    deviatoric_j2: float
    deviatoric_j3: float
    plane_sigma_a: float
    plane_sigma_b: float
    plane_theta_p_deg: float
    tau_max_3d: float
    circles_3d: tuple[MohrCircleSpec, MohrCircleSpec, MohrCircleSpec]
    von_mises_stress: float
    tresca_stress: float
    fos_von_mises: float
    fos_tresca: float
    tresca_to_vm_ratio: float


def _jacobi_eigen_3x3(
    matrix: list[list[float]], tol: float = 1e-13, max_sweeps: int = 60
) -> tuple[list[float], list[list[float]]]:
    """Compute sorted eigenvalues (desc) and orthonormal eigenvectors of a 3x3 symmetric matrix."""
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]

    for _ in range(max_sweeps):
        off_diag_sq = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2
        if off_diag_sq <= tol * tol:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[p][q]
            if abs(apq) <= tol:
                continue
            tau = (a[q][q] - a[p][p]) / (2.0 * apq)
            if tau >= 0.0:
                t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
            else:
                t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
            c = 1.0 / math.sqrt(1.0 + t * t)
            s = t * c

            app = a[p][p]
            aqq = a[q][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0
            a[q][p] = 0.0

            for r in range(3):
                if r != p and r != q:
                    arp = a[r][p]
                    arq = a[r][q]
                    a[r][p] = c * arp - s * arq
                    a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq
                    a[q][r] = a[r][q]

            for r in range(3):
                vrp = v[r][p]
                vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq

    pairs = sorted(
        [(a[i][i], (v[0][i], v[1][i], v[2][i])) for i in range(3)],
        key=lambda item: item[0],
        reverse=True,
    )
    eigenvalues = [p[0] for p in pairs]
    eigenvectors = [[p[1][r] for p in pairs] for r in range(3)]
    return eigenvalues, eigenvectors


def analyze_stress_state(tensor: StressTensor, sy_yield: float = 250.0) -> MohrYieldAnalysis:
    """Evaluate Cauchy invariants, 3D eigenvalues, Mohr circles, and von Mises vs Tresca yield."""
    if sy_yield <= 0.0:
        raise ValueError("sy_yield must be positive.")

    sx, sy, sz = float(tensor.sx), float(tensor.sy), float(tensor.sz)
    txy, tyz, tzx = float(tensor.txy), float(tensor.tyz), float(tensor.tzx)

    i1 = sx + sy + sz
    i2 = sx * sy + sy * sz + sz * sx - txy * txy - tyz * tyz - tzx * tzx
    i3 = (
        sx * sy * sz
        + 2.0 * txy * tyz * tzx
        - sx * tyz * tyz
        - sy * tzx * tzx
        - sz * txy * txy
    )

    mean_p = i1 / 3.0
    dsx, dsy, dsz = sx - mean_p, sy - mean_p, sz - mean_p
    j2 = 0.5 * (dsx * dsx + dsy * dsy + dsz * dsz) + txy * txy + tyz * tyz + tzx * tzx
    j3 = (
        dsx * dsy * dsz
        + 2.0 * txy * tyz * tzx
        - dsx * tyz * tyz
        - dsy * tzx * tzx
        - dsz * txy * txy
    )

    evals, evecs = _jacobi_eigen_3x3(tensor.as_matrix())
    s1, s2, s3 = evals[0], evals[1], evals[2]
    vecs_tuple = tuple((evecs[0][col], evecs[1][col], evecs[2][col]) for col in range(3))

    avg_xy = 0.5 * (sx + sy)
    rad_xy = math.hypot(0.5 * (sx - sy), txy)
    sigma_a = avg_xy + rad_xy
    sigma_b = avg_xy - rad_xy
    theta_p_deg = math.degrees(0.5 * math.atan2(2.0 * txy, sx - sy))

    tau_max_3d = 0.5 * (s1 - s3)
    circles_3d = (
        MohrCircleSpec("C13", 0.5 * (s1 + s3), 0.5 * (s1 - s3)),
        MohrCircleSpec("C12", 0.5 * (s1 + s2), 0.5 * (s1 - s2)),
        MohrCircleSpec("C23", 0.5 * (s2 + s3), 0.5 * (s2 - s3)),
    )

    vm = math.sqrt(max(0.0, 3.0 * j2))
    tresca = s1 - s3
    fos_vm = (sy_yield / vm) if vm > 1e-12 else math.inf
    fos_tr = (sy_yield / tresca) if tresca > 1e-12 else math.inf
    ratio = (tresca / vm) if vm > 1e-12 else 1.0

    return MohrYieldAnalysis(
        tensor=tensor,
        sy_yield=float(sy_yield),
        principal_stresses=(s1, s2, s3),
        principal_vectors=vecs_tuple,
        invariants=(i1, i2, i3),
        deviatoric_j2=j2,
        deviatoric_j3=j3,
        plane_sigma_a=sigma_a,
        plane_sigma_b=sigma_b,
        plane_theta_p_deg=theta_p_deg,
        tau_max_3d=tau_max_3d,
        circles_3d=circles_3d,
        von_mises_stress=vm,
        tresca_stress=tresca,
        fos_von_mises=fos_vm,
        fos_tresca=fos_tr,
        tresca_to_vm_ratio=ratio,
    )


def von_mises_envelope_points(sy_yield: float, n_points: int = 180) -> list[tuple[float, float]]:
    """Generate closed plane-stress von Mises ellipse points (sigma_A, sigma_B)."""
    if sy_yield <= 0.0:
        raise ValueError("sy_yield must be positive.")
    pts: list[tuple[float, float]] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for k in range(n_points + 1):
        theta = 2.0 * math.pi * k / n_points
        u = sy_yield * math.sqrt(2.0) * math.cos(theta)
        v = sy_yield * math.sqrt(2.0 / 3.0) * math.sin(theta)
        s_a = inv_sqrt2 * (u + v)
        s_b = inv_sqrt2 * (u - v)
        pts.append((s_a, s_b))
    return pts


def tresca_envelope_vertices(sy_yield: float) -> list[tuple[float, float]]:
    """Return the 6 vertices (plus closing point) of the plane-stress Tresca hexagon."""
    if sy_yield <= 0.0:
        raise ValueError("sy_yield must be positive.")
    return [
        (sy_yield, 0.0),
        (sy_yield, sy_yield),
        (0.0, sy_yield),
        (-sy_yield, 0.0),
        (-sy_yield, -sy_yield),
        (0.0, -sy_yield),
        (sy_yield, 0.0),
    ]


def render_mohr_yield_svg(analysis: MohrYieldAnalysis, width: int = 980, height: int = 430) -> str:
    """Render a dual-panel CIELAB-compliant SVG: 3D Mohr circles + von Mises vs Tresca envelopes."""
    sy_yield = analysis.sy_yield
    s1, s2, s3 = analysis.principal_stresses

    # Panel 1: Mohr's Circle (left half)
    p1_x0, p1_y0, p1_w, p1_h = 55.0, 52.0, 405.0, 325.0
    p1_cx = p1_x0 + 0.5 * p1_w
    p1_cy = p1_y0 + 0.5 * p1_h

    c13 = analysis.circles_3d[0]
    span = max(abs(s1), abs(s3), c13.radius * 1.25, 100.0)
    scale1 = (0.42 * min(p1_w, p1_h)) / max(span, 1.0)
    mid_s = c13.center

    def m_x(sig: float) -> float:
        return p1_cx + (sig - mid_s) * scale1

    def m_y(tau: float) -> float:
        return p1_cy - tau * scale1

    circles_svg = []
    circle_styles = [
        (analysis.circles_3d[0], COLORS["primary_slate"], STROKES["structure"], ""),
        (analysis.circles_3d[1], COLORS["steel_blue"], STROKES["medium"], "6,4"),
        (analysis.circles_3d[2], COLORS["secondary_ok"], STROKES["medium"], "3,3"),
    ]
    for spec, stroke_col, stroke_w, dash in circle_styles:
        r_px = max(0.5, spec.radius * scale1)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        circles_svg.append(
            f'<circle cx="{m_x(spec.center):.2f}" cy="{m_y(0.0):.2f}" r="{r_px:.2f}" '
            f'fill="none" stroke="{stroke_col}" stroke-width="{stroke_w}"{dash_attr}/>'
        )

    # Panel 2: Yield Envelopes (right half)
    p2_x0, p2_y0, p2_w, p2_h = 525.0, 52.0, 405.0, 325.0
    p2_cx = p2_x0 + 0.5 * p2_w
    p2_cy = p2_y0 + 0.5 * p2_h
    max_env = max(sy_yield * 1.35, abs(analysis.plane_sigma_a) * 1.15, abs(analysis.plane_sigma_b) * 1.15)
    scale2 = (0.43 * min(p2_w, p2_h)) / max_env

    def e_x(sa: float) -> float:
        return p2_cx + sa * scale2

    def e_y(sb: float) -> float:
        return p2_cy - sb * scale2

    vm_pts = " ".join(f"{e_x(x):.2f},{e_y(y):.2f}" for x, y in von_mises_envelope_points(sy_yield))
    tr_pts = " ".join(f"{e_x(x):.2f},{e_y(y):.2f}" for x, y in tresca_envelope_vertices(sy_yield))

    op_x = e_x(analysis.plane_sigma_a)
    op_y = e_y(analysis.plane_sigma_b)
    op_color = COLORS["accent_load"] if analysis.fos_tresca < 1.0 else COLORS["secondary_ok"]

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Mohr Circle and Yield Envelopes">\n'
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{COLORS["surface_canvas"]}"/>\n'
        f'  <rect x="12" y="10" width="{width - 24}" height="{height - 20}" fill="none" '
        f'stroke="{COLORS["primary_slate"]}" stroke-width="1.2"/>\n'
        f'  <text x="26" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" '
        f'fill="{COLORS["primary_slate"]}">LAB 01 — 3D MOHR CIRCLES &amp; MULTIAXIAL YIELD ENVELOPES (Sy={sy_yield:.0f} MPa)</text>\n'
        f'  <rect x="{p1_x0}" y="{p1_y0}" width="{p1_w}" height="{p1_h}" fill="{COLORS["surface_panel"]}" '
        f'stroke="{COLORS["border_subtle"]}" stroke-width="1"/>\n'
        f'  <line x1="{p1_x0}" y1="{p1_cy:.2f}" x2="{p1_x0 + p1_w}" y2="{p1_cy:.2f}" '
        f'stroke="{COLORS["neutral_muted"]}" stroke-width="{STROKES["auxiliary"]}"/>\n'
        f'  <line x1="{m_x(0.0):.2f}" y1="{p1_y0}" x2="{m_x(0.0):.2f}" y2="{p1_y0 + p1_h}" '
        f'stroke="{COLORS["neutral_muted"]}" stroke-width="{STROKES["auxiliary"]}" stroke-dasharray="4,4"/>\n'
        f'  {"".join(circles_svg)}\n'
        f'  <circle cx="{m_x(s1):.2f}" cy="{m_y(0.0):.2f}" r="4" fill="{COLORS["primary_slate"]}"/>\n'
        f'  <circle cx="{m_x(s2):.2f}" cy="{m_y(0.0):.2f}" r="4" fill="{COLORS["steel_blue"]}"/>\n'
        f'  <circle cx="{m_x(s3):.2f}" cy="{m_y(0.0):.2f}" r="4" fill="{COLORS["secondary_ok"]}"/>\n'
        f'  <text x="{p1_x0 + 8}" y="{p1_y0 + 18}" font-family="Consolas, monospace" font-size="11" '
        f'fill="{COLORS["primary_slate"]}">s1={s1:.1f}, s2={s2:.1f}, s3={s3:.1f} MPa | tmax={analysis.tau_max_3d:.1f}</text>\n'
        f'  <rect x="{p2_x0}" y="{p2_y0}" width="{p2_w}" height="{p2_h}" fill="{COLORS["surface_panel"]}" '
        f'stroke="{COLORS["border_subtle"]}" stroke-width="1"/>\n'
        f'  <line x1="{p2_x0}" y1="{p2_cy:.2f}" x2="{p2_x0 + p2_w}" y2="{p2_cy:.2f}" '
        f'stroke="{COLORS["neutral_muted"]}" stroke-width="{STROKES["auxiliary"]}"/>\n'
        f'  <line x1="{p2_cx:.2f}" y1="{p2_y0}" x2="{p2_cx:.2f}" y2="{p2_y0 + p2_h}" '
        f'stroke="{COLORS["neutral_muted"]}" stroke-width="{STROKES["auxiliary"]}"/>\n'
        f'  <polygon points="{vm_pts}" fill="none" stroke="{COLORS["steel_blue"]}" stroke-width="{STROKES["structure"]}"/>\n'
        f'  <polygon points="{tr_pts}" fill="none" stroke="{COLORS["accent_load"]}" stroke-width="{STROKES["medium"]}" stroke-dasharray="6,4"/>\n'
        f'  <line x1="{p2_cx:.2f}" y1="{p2_cy:.2f}" x2="{op_x:.2f}" y2="{op_y:.2f}" '
        f'stroke="{op_color}" stroke-width="{STROKES["auxiliary"]}" stroke-dasharray="3,3"/>\n'
        f'  <circle cx="{op_x:.2f}" cy="{op_y:.2f}" r="5" fill="{op_color}" stroke="{COLORS["surface_canvas"]}" stroke-width="1.5"/>\n'
        f'  <text x="{p2_x0 + 8}" y="{p2_y0 + 18}" font-family="Consolas, monospace" font-size="11" '
        f'fill="{COLORS["primary_slate"]}">vM={analysis.von_mises_stress:.1f} (n={analysis.fos_von_mises:.2f}) | '
        f'Tr={analysis.tresca_stress:.1f} (n={analysis.fos_tresca:.2f})</text>\n'
        f'</svg>\n'
    )
