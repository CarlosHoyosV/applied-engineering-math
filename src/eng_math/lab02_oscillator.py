"""Lab 02: Damped 1-DOF & 2-DOF oscillator, modal eigenvalues, Bode FRF, and Radix-2 FFT."""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from eng_math.palette import COLORS, STROKES


@dataclass(frozen=True)
class Bode1DOFResult:
    """Analytical frequency response of a viscously damped 1-DOF oscillator."""

    m: float
    k: float
    zeta: float
    omega_n: float
    f_n: float
    omega_d: float
    r_peak: float | None
    h_peak: float | None
    ratios: tuple[float, ...]
    freqs_hz: tuple[float, ...]
    mag_linear: tuple[float, ...]
    mag_db: tuple[float, ...]
    phase_deg: tuple[float, ...]
    unbalance_mag: tuple[float, ...]


@dataclass(frozen=True)
class Modal2DOFResult:
    """Exact modal eigensystem of an undamped 2-DOF spring-mass chain."""

    m1: float
    m2: float
    k1: float
    k2: float
    k3: float
    omega_sq: tuple[float, float]
    omegas: tuple[float, float]
    freqs_hz: tuple[float, float]
    mode_shapes_m_orthonormal: tuple[tuple[float, float], tuple[float, float]]


def solve_1dof_bode(
    m: float,
    k: float,
    zeta: float,
    r_min: float = 0.05,
    r_max: float = 4.0,
    n_points: int = 240,
) -> Bode1DOFResult:
    """Compute dimensionless Bode magnitude, dB, phase, and unbalance FRF for 1-DOF system."""
    if m <= 0.0 or k <= 0.0 or zeta < 0.0:
        raise ValueError("m > 0, k > 0, and zeta >= 0 are required.")
    if n_points < 2 or r_max <= r_min:
        raise ValueError("Invalid frequency sweep range.")

    omega_n = math.sqrt(k / m)
    f_n = omega_n / (2.0 * math.pi)
    omega_d = omega_n * math.sqrt(max(0.0, 1.0 - zeta * zeta))

    if zeta < 1.0 / math.sqrt(2.0):
        r_peak = math.sqrt(1.0 - 2.0 * zeta * zeta)
        h_peak = 1.0 / (2.0 * zeta * math.sqrt(1.0 - zeta * zeta)) if zeta > 0.0 else math.inf
    else:
        r_peak = None
        h_peak = None

    ratios: list[float] = []
    freqs_hz: list[float] = []
    mag_linear: list[float] = []
    mag_db: list[float] = []
    phase_deg: list[float] = []
    unbalance_mag: list[float] = []

    for i in range(n_points):
        r = r_min + (r_max - r_min) * i / (n_points - 1)
        denom_re = 1.0 - r * r
        denom_im = 2.0 * zeta * r
        denom_abs = math.hypot(denom_re, denom_im)
        h_mag = (1.0 / denom_abs) if denom_abs > 1e-15 else 1e12
        phi = -math.degrees(math.atan2(denom_im, denom_re))
        if phi > 0.0:
            phi -= 360.0
        ratios.append(r)
        freqs_hz.append(r * f_n)
        mag_linear.append(h_mag)
        mag_db.append(20.0 * math.log10(max(h_mag, 1e-12)))
        phase_deg.append(phi)
        unbalance_mag.append((r * r) * h_mag)

    return Bode1DOFResult(
        m=m,
        k=k,
        zeta=zeta,
        omega_n=omega_n,
        f_n=f_n,
        omega_d=omega_d,
        r_peak=r_peak,
        h_peak=h_peak,
        ratios=tuple(ratios),
        freqs_hz=tuple(freqs_hz),
        mag_linear=tuple(mag_linear),
        mag_db=tuple(mag_db),
        phase_deg=tuple(phase_deg),
        unbalance_mag=tuple(unbalance_mag),
    )


def solve_2dof_modal(m1: float, m2: float, k1: float, k2: float, k3: float = 0.0) -> Modal2DOFResult:
    """Solve mass-normalized 2x2 symmetric eigenvalue problem K_tilde = M^{-1/2} K M^{-1/2}."""
    if m1 <= 0.0 or m2 <= 0.0 or k1 < 0.0 or k2 <= 0.0 or k3 < 0.0:
        raise ValueError("Masses must be positive and stiffnesses non-negative (k2 > 0).")

    a = (k1 + k2) / m1
    d = (k2 + k3) / m2
    b = -k2 / math.sqrt(m1 * m2)

    trace = a + d
    diff = a - d
    disc = math.sqrt(diff * diff + 4.0 * b * b)
    lam1 = 0.5 * (trace - disc)
    lam2 = 0.5 * (trace + disc)

    def _evec_from_lam(lam: float) -> tuple[float, float]:
        # Solve (K_tilde - lam I) q = 0
        if abs(b) > 1e-14:
            q1, q2 = -b, a - lam
            if math.hypot(q1, q2) < 1e-14:
                q1, q2 = d - lam, -b
        else:
            q1, q2 = (1.0, 0.0) if abs(a - lam) <= abs(d - lam) else (0.0, 1.0)
        norm_q = math.hypot(q1, q2)
        q1 /= norm_q
        q2 /= norm_q
        # Convert to physical M-orthonormal eigenvector phi = M^{-1/2} q
        p1 = q1 / math.sqrt(m1)
        p2 = q2 / math.sqrt(m2)
        return (p1, p2)

    phi1 = _evec_from_lam(lam1)
    phi2 = _evec_from_lam(lam2)
    w1 = math.sqrt(max(0.0, lam1))
    w2 = math.sqrt(max(0.0, lam2))
    return Modal2DOFResult(
        m1=m1,
        m2=m2,
        k1=k1,
        k2=k2,
        k3=k3,
        omega_sq=(lam1, lam2),
        omegas=(w1, w2),
        freqs_hz=(w1 / (2.0 * math.pi), w2 / (2.0 * math.pi)),
        mode_shapes_m_orthonormal=(phi1, phi2),
    )


def solve_2dof_frf(
    m1: float,
    m2: float,
    k1: float,
    k2: float,
    k3: float = 0.0,
    c1: float = 0.0,
    c2: float = 0.0,
    c3: float = 0.0,
    freqs_hz: list[float] | None = None,
) -> dict[str, list[float]]:
    """Compute exact 2x2 complex receptance H11(w) and H21(w) for force applied on mass 1."""
    if freqs_hz is None:
        modal = solve_2dof_modal(m1, m2, k1, k2, k3)
        f_max = max(modal.freqs_hz[1] * 2.2, 5.0)
        freqs_hz = [0.2 + (f_max - 0.2) * i / 239 for i in range(240)]

    h11_mag: list[float] = []
    h21_mag: list[float] = []
    h11_phase: list[float] = []

    for f in freqs_hz:
        w = 2.0 * math.pi * f
        z11 = complex((k1 + k2) - w * w * m1, w * (c1 + c2))
        z22 = complex((k2 + k3) - w * w * m2, w * (c2 + c3))
        z12 = complex(-k2, -w * c2)
        det = z11 * z22 - z12 * z12
        if abs(det) < 1e-18:
            det = complex(1e-18, 0.0)
        h11 = z22 / det
        h21 = -z12 / det
        h11_mag.append(abs(h11))
        h21_mag.append(abs(h21))
        h11_phase.append(math.degrees(cmath.phase(h11)))

    return {
        "freqs_hz": list(freqs_hz),
        "h11_mag": h11_mag,
        "h21_mag": h21_mag,
        "h11_phase_deg": h11_phase,
    }


def simulate_1dof_rk4(
    m: float,
    k: float,
    zeta: float,
    f1_hz: float,
    amp1_n: float,
    f2_hz: float = 0.0,
    amp2_n: float = 0.0,
    dt: float = 0.001,
    n_steps: int = 2048,
) -> tuple[list[float], list[float]]:
    """Integrate 1-DOF damped oscillator using 4th-order Runge-Kutta."""
    c = 2.0 * zeta * math.sqrt(k * m)
    x = 0.0
    v = 0.0
    times: list[float] = []
    disp: list[float] = []

    def _force(t: float) -> float:
        return amp1_n * math.sin(2.0 * math.pi * f1_hz * t) + amp2_n * math.sin(2.0 * math.pi * f2_hz * t)

    def _deriv(t: float, state_x: float, state_v: float) -> tuple[float, float]:
        acc = (_force(t) - c * state_v - k * state_x) / m
        return state_v, acc

    for step in range(n_steps):
        t = step * dt
        times.append(t)
        disp.append(x)
        k1x, k1v = _deriv(t, x, v)
        k2x, k2v = _deriv(t + 0.5 * dt, x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)
        k3x, k3v = _deriv(t + 0.5 * dt, x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)
        k4x, k4v = _deriv(t + dt, x + dt * k3x, v + dt * k3v)
        x += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        v += (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

    return times, disp


def simulate_2dof_rk4(
    m1: float,
    m2: float,
    k1: float,
    k2: float,
    k3: float,
    c1: float,
    c2: float,
    c3: float,
    f1_hz: float,
    amp1_n: float,
    f2_hz: float = 0.0,
    amp2_n: float = 0.0,
    dt: float = 0.001,
    n_steps: int = 2048,
) -> tuple[list[float], list[float], list[float]]:
    """Integrate 2-DOF damped system using RK4 with force applied on mass 1."""
    s = [0.0, 0.0, 0.0, 0.0]  # x1, v1, x2, v2
    times: list[float] = []
    x1_hist: list[float] = []
    x2_hist: list[float] = []

    def _force(t: float) -> float:
        return amp1_n * math.sin(2.0 * math.pi * f1_hz * t) + amp2_n * math.sin(2.0 * math.pi * f2_hz * t)

    def _deriv(t: float, y: list[float]) -> list[float]:
        x1, v1, x2, v2 = y
        a1 = (_force(t) - (c1 + c2) * v1 + c2 * v2 - (k1 + k2) * x1 + k2 * x2) / m1
        a2 = (c2 * v1 - (c2 + c3) * v2 + k2 * x1 - (k2 + k3) * x2) / m2
        return [v1, a1, v2, a2]

    for step in range(n_steps):
        t = step * dt
        times.append(t)
        x1_hist.append(s[0])
        x2_hist.append(s[2])
        k1y = _deriv(t, s)
        k2y = _deriv(t + 0.5 * dt, [s[i] + 0.5 * dt * k1y[i] for i in range(4)])
        k3y = _deriv(t + 0.5 * dt, [s[i] + 0.5 * dt * k2y[i] for i in range(4)])
        k4y = _deriv(t + dt, [s[i] + dt * k3y[i] for i in range(4)])
        s = [s[i] + (dt / 6.0) * (k1y[i] + 2.0 * k2y[i] + 2.0 * k3y[i] + k4y[i]) for i in range(4)]

    return times, x1_hist, x2_hist


def fft_radix2(samples: list[float] | list[complex]) -> list[complex]:
    """Iterative Cooley-Tukey Radix-2 FFT in pure Python (requires len(samples) = 2^k)."""
    n = len(samples)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FFT input length must be a power of 2.")

    x = [complex(v) for v in samples]
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]

    length = 2
    while length <= n:
        half = length >> 1
        angle = -2.0 * math.pi / length
        w_step = complex(math.cos(angle), math.sin(angle))
        for start in range(0, n, length):
            w = complex(1.0, 0.0)
            for k in range(half):
                u = x[start + k]
                t = w * x[start + k + half]
                x[start + k] = u + t
                x[start + k + half] = u - t
                w *= w_step
        length <<= 1
    return x


def compute_single_sided_spectrum(
    signal: list[float], fs: float, apply_hann: bool = True
) -> tuple[list[float], list[float]]:
    """Compute single-sided amplitude spectrum via Radix-2 FFT with coherent Hann gain."""
    n = len(signal)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Signal length must be a power of 2.")

    if apply_hann and n > 1:
        win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1))) for i in range(n)]
        coherent_gain = sum(win) / n
        windowed = [signal[i] * win[i] for i in range(n)]
    else:
        coherent_gain = 1.0
        windowed = list(signal)

    spec = fft_radix2(windowed)
    half = n // 2
    freqs = [k * fs / n for k in range(half + 1)]
    amps: list[float] = []
    for k in range(half + 1):
        scale = (1.0 / (n * coherent_gain)) if k in (0, half) else (2.0 / (n * coherent_gain))
        amps.append(abs(spec[k]) * scale)
    return freqs, amps


def render_bode_fft_svg(
    bode: Bode1DOFResult,
    fft_freqs: list[float],
    fft_amps: list[float],
    f_drive_hz: float,
    width: int = 980,
    height: int = 430,
) -> str:
    """Render dual-panel CIELAB SVG: 1-DOF Bode Magnitude & Single-Sided FFT Spectrum."""
    p1_x, p1_y, p1_w, p1_h = 58.0, 54.0, 405.0, 320.0
    p2_x, p2_y, p2_w, p2_h = 528.0, 54.0, 405.0, 320.0

    max_r = max(bode.ratios)
    min_db, max_db = -30.0, max(24.0, max(bode.mag_db) + 3.0)

    def bx(r: float) -> float:
        return p1_x + (r / max_r) * p1_w

    def by(db: float) -> float:
        clamped = min(max(db, min_db), max_db)
        return p1_y + p1_h - ((clamped - min_db) / (max_db - min_db)) * p1_h

    bode_pts = " ".join(f"{bx(r):.2f},{by(db):.2f}" for r, db in zip(bode.ratios, bode.mag_db))
    r_op = f_drive_hz / bode.f_n

    max_f_fft = min(max(fft_freqs), max(bode.f_n * 3.5, f_drive_hz * 2.5, 40.0))
    vis_pairs = [(f, a) for f, a in zip(fft_freqs, fft_amps) if f <= max_f_fft]
    max_amp = max((a for _, a in vis_pairs), default=1.0) * 1.15
    if max_amp <= 1e-12:
        max_amp = 1.0

    def fx(f: float) -> float:
        return p2_x + (f / max_f_fft) * p2_w

    def fy(a: float) -> float:
        return p2_y + p2_h - (a / max_amp) * p2_h

    fft_pts = " ".join(f"{fx(f):.2f},{fy(a):.2f}" for f, a in vis_pairs)
    fn_x = fx(bode.f_n) if bode.f_n <= max_f_fft else None
    fn_line = (
        f'<line x1="{fn_x:.2f}" y1="{p2_y}" x2="{fn_x:.2f}" y2="{p2_y + p2_h}" '
        f'stroke="{COLORS["accent_load"]}" stroke-width="{STROKES["medium"]}" stroke-dasharray="5,4"/>'
        if fn_x is not None
        else ""
    )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="Bode and FFT Diagnostics">\n'
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="{COLORS["surface_canvas"]}"/>\n'
        f'  <rect x="12" y="10" width="{width - 24}" height="{height - 20}" fill="none" '
        f'stroke="{COLORS["primary_slate"]}" stroke-width="1.2"/>\n'
        f'  <text x="26" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" '
        f'fill="{COLORS["primary_slate"]}">LAB 02 — BODE MAGNITUDE (fn={bode.f_n:.2f} Hz, zeta={bode.zeta:.2f}) &amp; RADIX-2 FFT</text>\n'
        f'  <rect x="{p1_x}" y="{p1_y}" width="{p1_w}" height="{p1_h}" fill="{COLORS["surface_panel"]}" '
        f'stroke="{COLORS["border_subtle"]}" stroke-width="1"/>\n'
        f'  <line x1="{p1_x}" y1="{by(0.0):.2f}" x2="{p1_x + p1_w}" y2="{by(0.0):.2f}" '
        f'stroke="{COLORS["neutral_muted"]}" stroke-width="{STROKES["auxiliary"]}" stroke-dasharray="4,4"/>\n'
        f'  <line x1="{bx(min(r_op, max_r)):.2f}" y1="{p1_y}" x2="{bx(min(r_op, max_r)):.2f}" y2="{p1_y + p1_h}" '
        f'stroke="{COLORS["accent_load"]}" stroke-width="{STROKES["medium"]}" stroke-dasharray="5,4"/>\n'
        f'  <polyline points="{bode_pts}" fill="none" stroke="{COLORS["steel_blue"]}" stroke-width="{STROKES["structure"]}"/>\n'
        f'  <rect x="{p2_x}" y="{p2_y}" width="{p2_w}" height="{p2_h}" fill="{COLORS["surface_panel"]}" '
        f'stroke="{COLORS["border_subtle"]}" stroke-width="1"/>\n'
        f'  {fn_line}\n'
        f'  <polyline points="{fft_pts}" fill="none" stroke="{COLORS["primary_slate"]}" stroke-width="{STROKES["medium"]}"/>\n'
        f'</svg>\n'
    )
