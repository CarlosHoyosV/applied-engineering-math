# `applied-engineering-math` — Interactive Engineering Mathematics Labs

[![CI — Labs & CIELAB Audit](https://github.com/CarlosHoyosV/applied-engineering-math/actions/workflows/ci.yml/badge.svg)](https://github.com/CarlosHoyosV/applied-engineering-math/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F172A.svg)](LICENSE)

**Author:** Carlos Hoyos (`@CarlosHoyosV`)  
**Unit System:** SI / **NOM-008-SE-2021** ($\text{mm}$, $\text{N}$, $\text{MPa}$, $\text{rad/s}$, $\text{Hz}$, $\text{K}$, $\text{W}/(\text{m}\cdot\text{K})$)  
**Engineering Stack:** Pure Python 3.11+ Stdlib (`unittest`) · Self-Contained HTML5/SVG Interactive Labs ([`docs/index.html`](docs/index.html)) · CIELAB Palette

---

## Overview

Lightweight, dependency-free computational engineering laboratories bridging **continuum mechanics, structural dynamics, and variational PDEs** with real-world industrial engineering decisions: multiaxial yield envelopes, rotor resonance diagnostics, and thermal dissipation.

---

## Interactive Labs Roadmap

| Lab | Topic & Engineering Scope | Textbook Reference | Interactive Deliverable |
| :---: | :--- | :--- | :--- |
| **Lab 01** | Cauchy Stress Tensor, 2D/3D Mohr's Circle & Eigenvalues $\to$ **von Mises vs. Tresca** Yield Envelopes | *Strømmen (2020) Sec. 3.5, 4.2*; *Shames & Dym (2018) Sec. 1.5–1.6*; *Budynas & Nisbett (2021)* | [`lab01_mohr_eigenvalues_yield.py`](labs/lab01_mohr_eigenvalues_yield.py) · [`docs/lab01_mohr.html`](docs/lab01_mohr.html) |
| **Lab 02** | Damped 1-DOF & 2-DOF Oscillator, Modal Eigenvalues/Eigenvectors & **Bode / Radix-2 FFT** | *Öchsner (2016) Ch. 8–9*; *Shames & Dym (2018) Sec. 7.3–7.6* | [`lab02_oscillator_bode_fft.py`](labs/lab02_oscillator_bode_fft.py) · [`docs/lab02_oscillator.html`](docs/lab02_oscillator.html) |
| **Lab 03** | Variational Weak Form (**Rayleigh–Ritz / Galerkin** $\to [K]\{u\}=\{F\}$) & **2D Heat Conduction PDE / Fourier Series** | *Shames & Dym (2018) Sec. 3.16–3.17*; *Strømmen (2020) App. A.6–A.7*; *Öchsner (2016)* | [`lab03_galerkin_heat2d_pde.py`](labs/lab03_galerkin_heat2d_pde.py) · [`docs/lab03_galerkin_heat2d.html`](docs/lab03_galerkin_heat2d.html) |

---

## Quick Local Execution

```powershell
# Run foundation & lab unit tests
python -m unittest discover -s tests -v

# Run CLI benchmarks
python labs/lab01_mohr_eigenvalues_yield.py
python labs/lab02_oscillator_bode_fft.py --mode 2dof
python labs/lab03_galerkin_heat2d_pde.py --colormap inferno
```

Open [`docs/index.html`](docs/index.html) directly in any modern browser (no local server or CDN required).

---

## Engineering Scope & Liability Disclaimer

The models, analytical scripts, Finite Element Analysis (FEA) benchmarks, CAD deliverables (`.FCStd`, `.STEP`, `.DXF`, `.STL`), and interactive visualizations in this repository are provided **strictly for educational, methodological demonstration, and technical portfolio purposes**.

* **Idealized Assumptions:** All analytical calculations and numerical simulations rely on idealized boundary conditions, isotropic linear-elastic or simplified contact/fatigue models, and nominal textbook/standard properties (ISO, ASME, AISC, ASTM, NOM).
* **No Professional Certification:** Nothing in this repository constitutes a certified structural calculation, fabrication sign-off, or Professional Engineer (PE) approval.
* **Real-World Deployment:** Any physical fabrication, load-bearing installation, or safety-critical application requires independent experimental/physical testing, verification of actual material certificates, welding/manufacturing tolerances, local building or industrial code compliance, and formal review and sign-off by a licensed engineer.
* **License & Warranty:** Provided under the **MIT License** on an **"AS IS"** basis, without warranty of any kind, express or implied.

---

<details>
<summary>Resumen en Español (Laboratorios Interactivos de Matemáticas Aplicadas)</summary>

<br>

Colección ligera de laboratorios computacionales en **Python puro + HTML/SVG interactivo** (sin dependencias externas) que conectan conceptos matemáticos fundamentales con decisiones industriales cotidianas:

* **Lab 01:** Tensor de esfuerzos de Cauchy, Círculo de Mohr 2D/3D y eigenvalores $\rightarrow$ envolventes de fluencia von Mises vs. Tresca.
* **Lab 02:** Oscilador amortiguado 1-GDL / 2-GDL, modos propios y diagramas de Bode / FFT para resonancia en maquinaria rotativa.
* **Lab 03:** Formulación débil variacional de Galerkin ($\to [K]\{u\}=\{F\}$) y EDP de conducción de calor 2D / Series de Fourier en aleta de enfriamiento.

**Aviso de Alcance y Responsabilidad Técnica:** Los modelos, scripts de cálculo, visualizaciones interactivas y ejemplos se publican estrictamente con fines educativos, de demostración metodológica y de portafolio bajo supuestos idealizados. No constituyen una memoria de cálculo certificada ni autorización de fabricación; cualquier uso real requiere pruebas físicas independientes, cumplimiento normativo vigente y firma de un ingeniero responsable acreditado. Distribuido bajo Licencia MIT *"TAL CUAL"* (*AS IS*).

</details>
