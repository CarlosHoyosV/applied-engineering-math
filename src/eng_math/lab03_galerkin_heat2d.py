"""Lab 03: Galerkin weak-form FEM, Rayleigh-Ritz, 2D heat conduction PDE, and Fourier series."""

from __future__ import annotations

import math
from dataclasses import dataclass

from eng_math.palette import COLORMAPS, COLORS, STROKES

# 16-stop perceptually uniform RGB lookup tables (0..255)
_INFERNO_LUT: tuple[tuple[int, int, int], ...] = (
    (0, 0, 4),
    (12, 7, 38),
    (36, 12, 79),
    (66, 10, 104),
    (95, 19, 110),
    (124, 30, 109),
    (153, 41, 100),
    (181, 54, 87),
    (206, 72, 71),
    (226, 94, 52),
    (242, 120, 32),
    (250, 150, 14),
    (253, 182, 26),
    (248, 214, 67),
    (242, 240, 122),
    (252, 255, 164),
)

_VIRIDIS_LUT: tuple[tuple[int, int, int], ...] = (
    (68, 1, 84),
    (72, 24, 106),
    (71, 45, 123),
    (64, 67, 135),
    (54, 92, 141),
    (44, 113, 142),
    (36, 134, 142),
    (31, 154, 138),
    (39, 173, 129),
    (66, 190, 113),
    (102, 203, 92),
    (144, 215, 67),
    (186, 222, 40),
    (221, 227, 24),
    (244, 230, 30),
    (253, 231, 37),
)


def sample_colormap(name: str, value: float) -> str:
    """Sample a perceptually uniform scientific colormap ('inferno' or 'viridis') as hex."""
    key = name.strip().lower()
    if key in COLORMAPS["prohibited"]:
        raise ValueError(f"Colormap '{name}' is prohibited by CIELAB policy.")
    if key == "inferno":
        lut = _INFERNO_LUT
    elif key == "viridis":
        lut = _VIRIDIS_LUT
    else:
        raise ValueError(f"Unsupported colormap '{name}'. Use 'inferno' or 'viridis'.")

    t = min(max(float(value), 0.0), 1.0)
    scaled = t * (len(lut) - 1)
    idx = min(int(math.floor(scaled)), len(lut) - 2)
    frac = scaled - idx
    c0, c1 = lut[idx], lut[idx + 1]
    r = round(c0[0] + frac * (c1[0] - c0[0]))
    g = round(c0[1] + frac * (c1[1] - c0[1]))
    b = round(c0[2] + frac * (c1[2] - c0[2]))
    return f"#{r:02X}{g:02X}{b:02X}"


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve dense linear system A x = b via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0 or len(matrix) != n:
        raise ValueError("Matrix dimensions must match rhs length.")
    a = [row[:] for row in matrix]
    b = list(rhs)

    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            raise ValueError("Singular matrix encountered in linear solver.")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]

        diag = a[col][col]
        for row in range(col + 1, n):
            factor = a[row][col] / diag
            if factor == 0.0:
                continue
            for k in range(col, n):
                a[row][k] -= factor * a[col][k]
            b[row] -= factor * b[col]

    x = [0.0] * n
    for row in range(n - 1, -1, -1):
        s = sum(a[row][k] * x[k] for k in range(row + 1, n))
        x[row] = (b[row] - s) / a[row][row]
    return x


@dataclass(frozen=True)
class Galerkin1DResult:
    """Result of 1D P1 Galerkin FEM weak-form assembly and error norms."""

    n_elem: int
    h_elem: float
    x_nodes: tuple[float, ...]
    u_fem: tuple[float, ...]
    u_exact: tuple[float, ...]
    k_global: tuple[tuple[float, ...], ...]
    f_global: tuple[float, ...]
    l2_error: float
    h1_seminorm_error: float
    max_nodal_rel_error: float


_GAUSS3_XI = (-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0))
_GAUSS3_W = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)


def _exact_bar_u(x: float, length: float, ea: float, q0: float) -> float:
    return (q0 * length * length / (math.pi * math.pi * ea)) * (
        math.sin(math.pi * x / length) + math.pi * x / length
    )


def _exact_bar_du(x: float, length: float, ea: float, q0: float) -> float:
    return (q0 * length / (math.pi * ea)) * (math.cos(math.pi * x / length) + 1.0)


def solve_galerkin_sinusoidal_bar(
    n_elem: int, length: float = 1.0, ea: float = 1.0, q0: float = 1.0
) -> Galerkin1DResult:
    """Solve -EA u'' = q0*sin(pi*x/L), u(0)=0, u'(L)=0 via P1 Galerkin FEM."""
    if n_elem < 1:
        raise ValueError("n_elem must be >= 1.")
    n_nodes = n_elem + 1
    h = length / n_elem
    x_nodes = [i * h for i in range(n_nodes)]

    k_mat = [[0.0] * n_nodes for _ in range(n_nodes)]
    f_vec = [0.0] * n_nodes

    for e in range(n_elem):
        x0 = x_nodes[e]
        ke = ea / h
        k_mat[e][e] += ke
        k_mat[e][e + 1] -= ke
        k_mat[e + 1][e] -= ke
        k_mat[e + 1][e + 1] += ke

        fe0 = 0.0
        fe1 = 0.0
        jac = 0.5 * h
        for xi, w in zip(_GAUSS3_XI, _GAUSS3_W):
            x_gp = x0 + 0.5 * h * (1.0 + xi)
            load = q0 * math.sin(math.pi * x_gp / length)
            n0 = 0.5 * (1.0 - xi)
            n1 = 0.5 * (1.0 + xi)
            fe0 += w * jac * load * n0
            fe1 += w * jac * load * n1
        f_vec[e] += fe0
        f_vec[e + 1] += fe1

    # Snapshot symmetric global system before Dirichlet elimination on node 0
    k_snap = tuple(tuple(row) for row in k_mat)
    f_snap = tuple(f_vec)

    # Impose u(0) = 0 cleanly on reduced system (indices 1..n_elem)
    k_red = [row[1:] for row in k_mat[1:]]
    f_red = f_vec[1:]
    u_red = solve_linear_system(k_red, f_red)
    u_fem = [0.0] + u_red
    u_exact = [_exact_bar_u(x, length, ea, q0) for x in x_nodes]

    # Compute L2 and H1 seminorm errors via 3-point Gauss quadrature per element
    l2_sq = 0.0
    h1_sq = 0.0
    for e in range(n_elem):
        x0 = x_nodes[e]
        u0, u1 = u_fem[e], u_fem[e + 1]
        du_fem = (u1 - u0) / h
        jac = 0.5 * h
        for xi, w in zip(_GAUSS3_XI, _GAUSS3_W):
            x_gp = x0 + 0.5 * h * (1.0 + xi)
            n0 = 0.5 * (1.0 - xi)
            n1 = 0.5 * (1.0 + xi)
            u_h = n0 * u0 + n1 * u1
            err_u = _exact_bar_u(x_gp, length, ea, q0) - u_h
            err_du = _exact_bar_du(x_gp, length, ea, q0) - du_fem
            l2_sq += w * jac * err_u * err_u
            h1_sq += w * jac * err_du * err_du

    max_u = max(abs(v) for v in u_exact)
    max_rel = max(abs(uf - ue) / max_u for uf, ue in zip(u_fem, u_exact))

    return Galerkin1DResult(
        n_elem=n_elem,
        h_elem=h,
        x_nodes=tuple(x_nodes),
        u_fem=tuple(u_fem),
        u_exact=tuple(u_exact),
        k_global=k_snap,
        f_global=f_snap,
        l2_error=math.sqrt(l2_sq),
        h1_seminorm_error=math.sqrt(h1_sq),
        max_nodal_rel_error=max_rel,
    )


def galerkin_convergence_study(
    elem_counts: tuple[int, ...] = (2, 4, 8, 16, 32),
) -> dict:
    """Run h-refinement study and compute log-log L2 and H1 convergence rates."""
    results = [solve_galerkin_sinusoidal_bar(n) for n in elem_counts]
    h_vals = [r.h_elem for r in results]
    l2_vals = [r.l2_error for r in results]
    h1_vals = [r.h1_seminorm_error for r in results]

    def _slope(xs: list[float], ys: list[float]) -> float:
        lx = [math.log(x) for x in xs]
        ly = [math.log(y) for y in ys]
        mx = sum(lx) / len(lx)
        my = sum(ly) / len(ly)
        num = sum((x - mx) * (y - my) for x, y in zip(lx, ly))
        den = sum((x - mx) ** 2 for x in lx)
        return num / den

    return {
        "elem_counts": list(elem_counts),
        "h_vals": h_vals,
        "l2_errors": l2_vals,
        "h1_errors": h1_vals,
        "l2_rate": _slope(h_vals, l2_vals),
        "h1_rate": _slope(h_vals, h1_vals),
        "finest": results[-1],
    }


def solve_galerkin_convective_fin(
    n_elem: int, length: float = 0.1, ml: float = 1.5, theta_base: float = 100.0
) -> Galerkin1DResult:
    """Solve -theta'' + m^2*theta = 0, theta(0)=theta_base, theta'(L)=0 via P1 Galerkin FEM."""
    if n_elem < 1 or length <= 0.0:
        raise ValueError("Invalid fin mesh parameters.")
    m = ml / length
    n_nodes = n_elem + 1
    h = length / n_elem
    x_nodes = [i * h for i in range(n_nodes)]

    k_mat = [[0.0] * n_nodes for _ in range(n_nodes)]
    f_vec = [0.0] * n_nodes
    c_diff = 1.0 / h
    c_mass = (m * m * h) / 6.0

    for e in range(n_elem):
        k_mat[e][e] += c_diff + 2.0 * c_mass
        k_mat[e][e + 1] += -c_diff + c_mass
        k_mat[e + 1][e] += -c_diff + c_mass
        k_mat[e + 1][e + 1] += c_diff + 2.0 * c_mass

    k_snap = tuple(tuple(row) for row in k_mat)
    f_snap = tuple(f_vec)

    # Apply Dirichlet theta(0) = theta_base
    k_red = [row[1:] for row in k_mat[1:]]
    f_red = [f_vec[i] - k_mat[i][0] * theta_base for i in range(1, n_nodes)]
    u_red = solve_linear_system(k_red, f_red)
    u_fem = [theta_base] + u_red
    u_exact = [theta_base * math.cosh(m * (length - x)) / math.cosh(m * length) for x in x_nodes]

    max_rel = max(abs(uf - ue) / theta_base for uf, ue in zip(u_fem, u_exact))
    return Galerkin1DResult(
        n_elem=n_elem,
        h_elem=h,
        x_nodes=tuple(x_nodes),
        u_fem=tuple(u_fem),
        u_exact=tuple(u_exact),
        k_global=k_snap,
        f_global=f_snap,
        l2_error=0.0,
        h1_seminorm_error=0.0,
        max_nodal_rel_error=max_rel,
    )


def solve_rayleigh_ritz_bar(
    n_terms: int, length: float = 1.0, ea: float = 1.0, q0: float = 1.0
) -> dict:
    """Global Rayleigh-Ritz solution using admissible trigonometric basis phi_k(x)=sin((2k-1)pi x/(2L))."""
    if n_terms < 1:
        raise ValueError("n_terms must be >= 1.")
    coeffs: list[float] = []
    for k in range(1, n_terms + 1):
        alpha = (2 * k - 1) * math.pi / (2.0 * length)
        # Basis functions are orthogonal under both K and L2 on [0, L]
        k_kk = ea * alpha * alpha * (0.5 * length)
        # Exact integral of q0 * sin(pi*x/L) * sin(alpha*x) over [0, L]
        n_gp = 32
        f_k = 0.0
        for i in range(n_gp):
            x_a = length * i / n_gp
            x_b = length * (i + 1) / n_gp
            xm = 0.5 * (x_a + x_b)
            dx = x_b - x_a
            f_k += dx * q0 * math.sin(math.pi * xm / length) * math.sin(alpha * xm)
        coeffs.append(f_k / k_kk)

    def _eval(x: float) -> float:
        return sum(
            c * math.sin((2 * k - 1) * math.pi * x / (2.0 * length))
            for k, c in enumerate(coeffs, start=1)
        )

    u_tip_rr = _eval(length)
    u_tip_exact = _exact_bar_u(length, length, ea, q0)
    return {
        "n_terms": n_terms,
        "coeffs": coeffs,
        "u_tip_rr": u_tip_rr,
        "u_tip_exact": u_tip_exact,
        "tip_rel_error": abs(u_tip_rr - u_tip_exact) / u_tip_exact,
    }


def _stable_sinh_ratio(a: float, eta: float) -> float:
    """Compute sinh(a*(1-eta)) / sinh(a) without floating-point overflow for large a."""
    if a < 1e-12:
        return 1.0 - eta
    num = math.exp(-a * eta) - math.exp(-a * (2.0 - eta))
    den = 1.0 - math.exp(-2.0 * a)
    return num / den


def solve_heat2d_fourier(
    lx: float = 1.0,
    ly: float = 1.0,
    t_base: float = 100.0,
    t_amb: float = 20.0,
    n_terms: int = 31,
    nx: int = 31,
    ny: int = 31,
) -> dict:
    """Analytical Fourier series for 2D steady Laplace heat conduction (base at T_base, other 3 sides at T_amb)."""
    if lx <= 0.0 or ly <= 0.0 or n_terms < 1 or nx < 3 or ny < 3:
        raise ValueError("Invalid 2D heat domain or Fourier parameters.")

    xs = [lx * i / (nx - 1) for i in range(nx)]
    ys = [ly * j / (ny - 1) for j in range(ny)]
    delta_t = t_base - t_amb
    grid: list[list[float]] = []

    odd_ns = [2 * k + 1 for k in range(n_terms)]
    for j, y in enumerate(ys):
        eta = y / ly
        row: list[float] = []
        for i, x in enumerate(xs):
            if j == 0 and 0 < i < nx - 1:
                row.append(t_base)
                continue
            if i in (0, nx - 1) or j == ny - 1:
                row.append(t_amb)
                continue
            s = 0.0
            for n in odd_ns:
                a = n * math.pi * ly / lx
                s += (4.0 / (n * math.pi)) * math.sin(n * math.pi * x / lx) * _stable_sinh_ratio(a, eta)
            row.append(t_amb + delta_t * s)
        grid.append(row)

    center_t = grid[ny // 2][nx // 2]
    return {"xs": xs, "ys": ys, "T": grid, "center_T": center_t}


def solve_heat2d_fd_sor(
    lx: float = 1.0,
    ly: float = 1.0,
    t_base: float = 100.0,
    t_amb: float = 20.0,
    nx: int = 31,
    ny: int = 31,
    biot_tip: float = 0.0,
    tol: float = 1e-7,
    max_iter: int = 5000,
) -> dict:
    """5-point finite difference SOR solver for 2D steady conduction with optional tip Biot convection."""
    if lx <= 0.0 or ly <= 0.0 or nx < 5 or ny < 5 or biot_tip < 0.0:
        raise ValueError("Invalid FD-SOR grid or Biot number.")

    dx = lx / (nx - 1)
    dy = ly / (ny - 1)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    denom = 2.0 * (inv_dx2 + inv_dy2)
    omega = 1.75

    t_grid = [[t_amb for _ in range(nx)] for _ in range(ny)]
    for i in range(1, nx - 1):
        t_grid[0][i] = t_base

    bi_dy = biot_tip * (dy / ly)
    iters = 0
    max_diff = 0.0

    for it in range(1, max_iter + 1):
        max_diff = 0.0
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                t_gs = (
                    (t_grid[j][i - 1] + t_grid[j][i + 1]) * inv_dx2
                    + (t_grid[j - 1][i] + t_grid[j + 1][i]) * inv_dy2
                ) / denom
                new_val = (1.0 - omega) * t_grid[j][i] + omega * t_gs
                diff = abs(new_val - t_grid[j][i])
                if diff > max_diff:
                    max_diff = diff
                t_grid[j][i] = new_val

        if biot_tip > 0.0:
            j = ny - 1
            for i in range(1, nx - 1):
                t_top = (t_grid[j - 1][i] + bi_dy * t_amb) / (1.0 + bi_dy)
                diff = abs(t_top - t_grid[j][i])
                if diff > max_diff:
                    max_diff = diff
                t_grid[j][i] = t_top

        iters = it
        if max_diff < tol:
            break

    return {
        "xs": [lx * i / (nx - 1) for i in range(nx)],
        "ys": [ly * j / (ny - 1) for j in range(ny)],
        "T": t_grid,
        "iterations": iters,
        "residual": max_diff,
        "center_T": t_grid[ny // 2][nx // 2],
    }


def render_galerkin_heat2d_svg(
    conv: dict,
    heat: dict,
    colormap: str = "inferno",
    t_base: float = 100.0,
    t_amb: float = 20.0,
    width: int = 980,
    height: int = 430,
) -> str:
    """Render dual-panel CIELAB SVG: Galerkin L2/H1 convergence + 2D Heat field."""
    p1_x, p1_y, p1_w, p1_h = 58.0, 54.0, 405.0, 320.0
    p2_x, p2_y, p2_w, p2_h = 528.0, 54.0, 360.0, 320.0

    hs = conv["h_vals"]
    l2s = conv["l2_errors"]
    h1s = conv["h1_errors"]
    min_lx, max_lx = math.log10(min(hs)), math.log10(max(hs))
    all_e = l2s + h1s
    min_ly, max_ly = math.log10(min(all_e)) - 0.3, math.log10(max(all_e)) + 0.3

    def cx(h: float) -> float:
        return p1_x + ((math.log10(h) - min_lx) / max(max_lx - min_lx, 1e-9)) * p1_w

    def cy(err: float) -> float:
        return p1_y + p1_h - ((math.log10(err) - min_ly) / max(max_ly - min_ly, 1e-9)) * p1_h

    l2_pts = " ".join(f"{cx(h):.2f},{cy(e):.2f}" for h, e in zip(hs, l2s))
    h1_pts = " ".join(f"{cx(h):.2f},{cy(e):.2f}" for h, e in zip(hs, h1s))

    t_grid = heat["T"]
    ny = len(t_grid)
    nx = len(t_grid[0])
    cw = p2_w / nx
    ch = p2_h / ny
    span_t = max(t_base - t_amb, 1e-6)
    cells: list[str] = []
    for j in range(ny):
        for i in range(nx):
            norm = (t_grid[j][i] - t_amb) / span_t
            col = sample_colormap(colormap, norm)
            rx = p2_x + i * cw
            ry = p2_y + p2_h - (j + 1) * ch
            cells.append(f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{cw + 0.4:.2f}" height="{ch + 0.4:.2f}" fill="{col}"/>')

    bar_x = p2_x + p2_w + 14.0
    bar_steps = 16
    bar_cells = []
    for k in range(bar_steps):
        frac = k / (bar_steps - 1)
        col = sample_colormap(colormap, frac)
        by = p2_y + p2_h - (k + 1) * (p2_h / bar_steps)
        bar_cells.append(f'<rect x="{bar_x:.1f}" y="{by:.1f}" width="16" height="{p2_h / bar_steps + 0.5:.1f}" fill="{col}"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Galerkin Convergence and 2D Heat Field">\n'
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{COLORS["surface_canvas"]}"/>\n'
        f'  <rect x="12" y="10" width="{width - 24}" height="{height - 20}" fill="none" '
        f'stroke="{COLORS["primary_slate"]}" stroke-width="1.2"/>\n'
        f'  <text x="26" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" '
        f'fill="{COLORS["primary_slate"]}">LAB 03 — GALERKIN FEM CONVERGENCE (p_L2={conv["l2_rate"]:.2f}) &amp; 2D HEAT PDE ({colormap})</text>\n'
        f'  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" fill="{COLORS["surface_panel"]}" '
        f'stroke="{COLORS["border_subtle"]}" stroke-width="1"/>\n'
        f'  <polyline points="{l2_pts}" fill="none" stroke="{COLORS["steel_blue"]}" stroke-width="{STROKES["structure"]}"/>\n'
        f'  <polyline points="{h1_pts}" fill="none" stroke="{COLORS["accent_load"]}" stroke-width="{STROKES["medium"]}" stroke-dasharray="6,4"/>\n'
        f'  {"".join(cells)}\n'
        f'  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" fill="none" stroke="{COLORS["primary_slate"]}" stroke-width="1"/>\n'
        f'  {"".join(bar_cells)}\n'
        f'</svg>\n'
    )
