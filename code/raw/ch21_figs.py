"""Chapter 21 figures: modelling the cortical data (Cowan, Neuman & van Drongelen 2016, Sec. 6).
(1) A 1-D Wilson–Cowan field with conduction delays (0.3 mm/ms) and a high inhibitory threshold: a weak brief pulse
    launches a travelling wave that decays with distance; a strong pulse recruits inhibition and stays local.
    (stoch_lib.field_1d, Numba: an XPP array of 200 delayed units would be impractical.)
(2) Pair correlations in a noisy, linearised field: the closer the operating point is to marginal stability (rest,
    near balance), the further correlations reach; inhibition recruited by a stimulus lowers the effective gain and
    shortens them. Theory: correlation length xi = s / sqrt(1 - G).
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch21_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import stoch_lib as S
import figkit as K

NX, DX = 200, 0.05                    # 10 mm ring
FIELD = dict(tauE=3.0, tauI=1.5, wEE=6.0, wEI=12.0, wIE=12.0, wII=1.0, sE=1.0, sI=0.3, aE=4.0, thE=1.0, aI=4.0, thI=6.0, v=0.3)
T, DT, REC = 40.0, 0.02, 10           # ms; record every 0.2 ms


def run_pulse(amp):
    p = FIELD
    E, I = S.field_1d(NX, DX, T, DT, p["tauE"], p["tauI"], p["wEE"], p["wEI"], p["wIE"], p["wII"], p["sE"], p["sI"],
                      p["aE"], p["thE"], p["aI"], p["thI"], p["v"], amp, NX * DX / 2, 0.25, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1, REC)
    return E, I


def waves():
    fig = plt.figure(figsize=(13.4, 6.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1])
    x = np.arange(NX) * DX - NX * DX / 2
    out = {}
    for row, (amp, lab, col) in enumerate([(3.0, "weak pulse", K.ACC), (15.0, "strong pulse", K.ACC2)]):
        E, I = run_pulse(amp)
        t = np.arange(E.shape[0]) * DT * REC
        ax = fig.add_subplot(gs[row, 0])
        im = ax.imshow(E.T, aspect="auto", origin="lower", extent=[t[0], t[-1], x[0], x[-1]], cmap="magma",
                       vmin=0, vmax=0.08 if row == 0 else 0.08)
        ax.set_ylim(-4, 4); ax.set_xlabel("time (ms)"); ax.set_ylabel("position (mm)")
        ax.set_title(f"{lab}: $E(x, t)$, colour capped", fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        pk = E.max(0); tp = t[E.argmax(0)]
        right = x > 0.2
        ax2 = fig.add_subplot(gs[row, 1])
        ax2.semilogy(x[right], pk[right] / pk[NX // 2], "o", ms=3, color=col)
        lo = 0.5 if row == 0 else 1.2
        sel = (x > lo) & (x < 3.5)
        k, b = np.polyfit(x[sel], np.log(pk[sel] / pk[NX // 2]), 1)
        ax2.semilogy(x[right], np.exp(b + k * x[right]), "--", color=K.INK, lw=1.2, label=f"decay length {-1 / k:.2f} mm")
        ax2.set_ylim(1e-3, 1.5); ax2.set_xlim(0, 4)
        ax2.set_xlabel("distance from the stimulus (mm)"); ax2.set_ylabel("peak $E$ / peak at centre"); ax2.legend(fontsize=9)
        ax2.set_title("amplitude against distance")
        ax3 = fig.add_subplot(gs[row, 2])
        ax3.plot(x[right], tp[right], "o", ms=3, color=col)
        sel2 = (x > lo) & (x < 3.5)
        k2, b2 = np.polyfit(x[sel2], tp[sel2], 1)
        ax3.plot(x[right], b2 + k2 * x[right], "--", color=K.INK, lw=1.2, label=f"speed {1 / k2:.2f} mm/ms = {1 / k2:.2f} m/s")
        ax3.set_xlim(0, 4); ax3.set_xlabel("distance (mm)"); ax3.set_ylabel("time of peak (ms)"); ax3.legend(fontsize=9)
        ax3.set_title("time to peak against distance")
        out[f"E{int(amp)}"] = E[:, ::2]; out[f"pk{int(amp)}"] = pk; out[f"tp{int(amp)}"] = tp
        print(lab, "decay length", -1 / k, "speed", 1 / k2, "max I", I.max())
    K.savedata("ch21_waves", x=x, **out)
    fig.tight_layout()
    K.save(fig, "ch21_waves", wide=True)


def linear_field(G, s=1.0, tau=10.0, L=20.0, nx=200, dt=0.5, Tm=40000.0, seed=1):
    """tau u' = -u + G (K * u) + sqrt(tau) xi(x, t), exponential kernel of width s on a ring (FFT convolution)."""
    rng = np.random.default_rng(seed)
    dx = L / nx
    xs = np.minimum(np.arange(nx) * dx, L - np.arange(nx) * dx)
    Kk = np.fft.rfft(np.exp(-xs / s) / (2 * s) * dx)
    u = np.zeros(nx)
    n = int(Tm / dt); keep = []
    for i in range(n):
        conv = np.fft.irfft(np.fft.rfft(u) * Kk, nx)
        u = u + dt / tau * (-u + G * conv) + np.sqrt(dt / tau) / np.sqrt(dx) * rng.normal(size=nx) * 0.05
        if i > 2000 and i % 4 == 0:
            keep.append(u.copy())
    X = np.array(keep); X -= X.mean(0)
    F = np.fft.rfft(X, axis=1)
    C = np.fft.irfft((np.abs(F) ** 2).mean(0), nx)
    return np.arange(nx) * dx, C / C[0]


def correlations():
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.2))
    s = 1.0
    out = {}
    for G, lab, col in [(0.95, "rest: near marginal stability ($G = 0.95$)", K.ACC), (0.6, "driven: inhibition lowers the gain ($G = 0.6$)", K.ACC2)]:
        d, C = linear_field(G, s)
        sel = (d > 0) & (d <= 8)
        axs[0].plot(d[sel], C[sel], "o", ms=3.5, color=col, label=lab)
        xi = s / np.sqrt(1 - G)
        # theory: C(d) for d > 0 is proportional to exp(-d/xi); normalise at the first grid point
        th = np.cosh((10.0 - d[sel]) / xi); th *= C[sel][0] / th[0]      # exp(-d/xi) closed around the 20 mm ring
        axs[0].plot(d[sel], th, "-", color=K.INK, lw=1.2)
        out[f"C{G}"] = np.c_[d, C]
    axs[0].set_xlabel("separation (mm)"); axs[0].set_ylabel("pair correlation"); axs[0].legend(fontsize=9)
    axs[0].set_title("noisy field on a 20 mm ring (dots) and theory (lines)")
    Gs = np.linspace(0, 0.99, 200)
    axs[1].plot(Gs, s / np.sqrt(1 - Gs), color=K.INK, lw=2)
    for G, col in [(0.95, K.ACC), (0.6, K.ACC2)]:
        axs[1].plot(G, s / np.sqrt(1 - G), "o", ms=9, color=col)
    axs[1].set_xlabel("effective gain $G$ (1 = marginal stability)"); axs[1].set_ylabel("correlation length $\\xi$ (mm)")
    axs[1].set_title("$\\xi = s/\\sqrt{1 - G}$ diverges at marginal stability"); axs[1].set_ylim(0, 8)
    K.savedata("ch21_correlations", **out)
    fig.tight_layout()
    K.save(fig, "ch21_correlations", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["waves", "correlations"]
    for w in which:
        globals()[w]()
