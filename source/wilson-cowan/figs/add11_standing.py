"""Item 11 (WC ch21 box): global standing waves of a closed cortex (Nunez's hypothesis), as a property of the
damped-wave neural field on a sphere.

Linearised field (item 4 PDE, ch21 delayed exponential kernel; gamma = v/s), with spatially white noise xi:
    [(1 + d_t/gamma)^2 - s^2 Delta_S2] psi = G (1 + d_t/gamma) psi + xi .
Spherical harmonic Y_lm (mu_l = l(l+1)/R^2):  with q = 1 + p/gamma,  q^2 - G q + s^2 mu_l = 0, so
    Re p = -gamma (1 - G/2),   Im p = gamma sqrt(s^2 mu_l - G^2/4)   (oscillatory only if s^2 mu_l > G^2/4),
and the noise spectrum of each mode is S_l(w) = 1 / |(1 - G + s^2 mu_l) - (w/gamma)^2 + i (2 - G) w/gamma|^2 (time in 1/gamma).
Dimensionless: time in s/v, lengths in R; the only geometric parameter is sigma = s/R.

FEM check (dolfinx + gmsh, unit sphere): Crank-Nicolson time stepping of the PDE with noise, modal spectra (Welch)
against S_l, for l = 1..4.
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add11_standing.py compute
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add11_standing.py figs
"""
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K

G0, SIG0 = 0.8, 1.0          # gain and s/R for the FEM check


def S_l(w, l, G=G0, sig=SIG0):
    a = 1 - G + sig ** 2 * l * (l + 1)
    return 1.0 / np.abs(a - w ** 2 + 1j * (2 - G) * w) ** 2


def freq(l, G, sig):
    """Imaginary part of the least-damped root (units of gamma = v/s); NaN if overdamped."""
    x = sig ** 2 * l * (l + 1) - G ** 2 / 4
    return np.where(x > 0, np.sqrt(np.maximum(x, 0)), np.nan)


def compute():
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.signal import welch
    import add02_femlib as F
    msh = F.sphere_mesh(1.0, 0.07)
    Km, Mm, xyz, V = F.assemble(msh)
    n = Km.shape[0]
    mu, X = F.eigs(Km, Mm, 25)
    print(f"unit sphere: {n} nodes; FEM mu for l=1..4: " + ", ".join(f"{mu[l * l:(l + 1) ** 2].mean():.4f} (exact {l * (l + 1)})" for l in range(1, 5)))
    G, sig, dt, T = G0, SIG0, 0.05, 8000.0
    B = (1 - G) * Mm + sig ** 2 * Km
    c = 2 - G
    I = sp.identity(n, format="csr")
    Alhs = sp.bmat([[Mm, -dt / 2 * Mm], [dt / 2 * B, Mm + dt / 2 * c * Mm]]).tocsc()
    Arhs = sp.bmat([[Mm, dt / 2 * Mm], [-dt / 2 * B, Mm - dt / 2 * c * Mm]]).tocsr()
    lu = spla.splu(Alhs)
    ml = np.asarray(Mm.sum(1)).ravel()              # lumped mass: noise load with covariance ~ M
    P = (X.T @ Mm)                                   # modal projection
    print(f"  modal noise intensity phi^T M_L phi for l=1..4: {np.round([(X[:, i] ** 2 * ml).sum() for i in range(1, 25)], 4).mean():.4f} (ideal 1)")
    rng = np.random.default_rng(7)
    y = np.zeros(2 * n)
    steps = int(T / dt)
    rec = np.empty((steps, 25), np.float32)
    t0 = time.time()
    for i in range(steps):
        rhs = Arhs @ y
        rhs[n:] += np.sqrt(ml * dt) * rng.standard_normal(n)
        y = lu.solve(rhs)
        rec[i] = P @ y[:n]
    print(f"  {steps} CN steps in {time.time() - t0:.0f} s")
    burn = int(100 / dt)
    f, Pw = welch(rec[burn:], fs=1 / dt, nperseg=4096, axis=0)
    w = 2 * np.pi * f
    Sm = Pw / 2                                      # one-sided per Hz -> two-sided S(w)
    out = dict(w=w, mu=mu)
    for l in range(1, 5):
        idx = np.arange(l * l, (l + 1) ** 2)
        est = Sm[:, idx].mean(1)
        out[f"S{l}"] = est
        th = S_l(w, l)
        band = (w > 0.2) & (w < 5)
        pk = w[np.argmax(est * (w < 6))]
        print(f"  l={l}: spectral peak at w = {pk:.3f} (theory resonance {np.sqrt(max(1 - G + sig ** 2 * l * (l + 1) - c ** 2 / 2, 0)):.3f},"
              f" eigenfrequency {freq(l, G, sig):.3f}); mean |log(est/theory)| on 0.2<w<5: {np.mean(np.abs(np.log(est[band] / th[band]))):.3f};"
              f" variance ratio {np.trapz(est, w) / np.trapz(S_l(np.linspace(0, 200, 400001), l), np.linspace(0, 200, 400001)):.3f}")
    K.savedata("ch21_standing", **out)


def figs():
    d = K.loaddata("ch21_standing")
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2))
    ax = axs[0]
    ls = np.arange(1, 13)
    for sig, col in ((1.0, K.ACC2), (0.3, K.ORANGE), (0.05, K.BLUE)):
        fr = freq(ls, G0, sig) / sig                  # in units of v/R
        ax.plot(ls, fr, "o-", color=col, ms=4, lw=1.2, label=f"$s/R = {sig:g}$")
        od = ~np.isfinite(fr)
        if od.any():
            ax.plot(ls[od], np.zeros(od.sum()), "x", color=col, ms=6)
    ax.plot(ls, np.sqrt(ls * (ls + 1)), ls=":", color=K.INK, lw=1, label="$\\sqrt{\\ell(\\ell+1)}$")
    ax.set_xlabel("degree $\\ell$"); ax.set_ylabel("angular frequency $\\omega_\\ell$ (units of $v/R$)")
    ax.set_title("a ladder of frequencies (× = overdamped)"); ax.legend(fontsize=8.5, loc="upper left")
    ax = axs[1]
    w = d["w"]
    wf = np.linspace(0.02, 6, 600)
    cols = [K.ACC, K.ORANGE, K.ACC2, K.BLUE]
    for l, col in zip(range(1, 5), cols):
        ax.plot(wf, S_l(wf, l), color=col, lw=1.6, label=f"$\\ell = {l}$")
        sel = (w > 0.05) & (w < 6)
        ax.plot(w[sel][::3], d[f"S{l}"][sel][::3], ".", color=col, ms=3.5, alpha=0.8)
    ax.set_yscale("log"); ax.set_xlim(0, 6); ax.set_ylim(2e-3, 30)
    ax.set_xlabel("angular frequency $\\omega$ (units of $v/s$)"); ax.set_ylabel("power of each mode $S_\\ell(\\omega)$")
    ax.set_title(f"$s/R = {SIG0:g}$, $G = {G0:g}$: theory (lines), FEM (dots)"); ax.legend(fontsize=8.5, loc="upper right")
    ax = axs[2]
    wf = np.linspace(0.01, 8, 1600)
    for sig, col in ((3.0, K.INK), (1.0, K.ACC2), (0.3, K.ORANGE), (0.05, K.BLUE)):
        tot = sum((2 * l + 1) / (4 * np.pi) * S_l(wf * sig, l, sig=sig) for l in range(0, 400))   # w in units of v/R
        ax.plot(wf, tot / tot[0], color=col, lw=1.6, label=f"$s/R = {sig:g}$")
    ax.set_yscale("log"); ax.set_xlabel("angular frequency $\\omega$ (units of $v/R$)")
    ax.set_ylabel("spectrum at one point (relative)")
    ax.set_title("what one electrode would see"); ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    K.save(fig, "ch21_standing", wide=True)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["compute", "figs"]:
        globals()[w]()
