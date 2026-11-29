"""Chapter 17 figures: what large-scale recordings of cortex show (Cowan, Neuman & van Drongelen 2016, Sec. 2),
illustrated with synthetic signals (the original recordings are in the cited papers).
(1) A resting 'EEG': slow Brownian-like noise plus a noise-driven 10 Hz damped oscillation (XPPAUT, wiener
    variables); its power spectrum is a Lorentzian a/(b + f^2) with an alpha peak on top.
(2) How avalanches are defined from an electrode array (Beggs & Plenz 2003): frames, blank frames, sizes; the
    'cortex' here is a critical branching process on an 8 x 8 grid (Numba).
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch17_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.signal import welch
from scipy.optimize import curve_fit
import wc_lib as W
import stoch_lib as S
import figkit as K

EEG = """# a synthetic resting EEG (time in seconds): Ornstein-Uhlenbeck 'background' u plus a noise-driven damped
# oscillator (y, z) at f0 = 10 Hz (a stable focus kicked by noise)
wiener w1, w2
u'=-u/tu+su*w1
y'=z
z'=-2*g*z-(2*pi*f0)^2*y+sy*w2
aux v=u+y
par tu=0.05,su=1,g=4,f0=10,sy=60
init u=0,y=0,z=0
@ meth=euler,dt=0.001,total=120,maxstor=200000,bound=1e6,nout=1
done
"""


def spectrum():
    m = W.load_text(EEG)
    tr = m.run(total=120)
    t, v, u = np.asarray(tr.t), np.asarray(tr["v"]), np.asarray(tr["u"])
    fs = 1000.0
    f, P = welch(v, fs=fs, nperseg=4096)
    fu, Pu = welch(u, fs=fs, nperseg=4096)
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1.3, 1]})
    seg = (t > 20) & (t < 24)
    axs[0].plot(t[seg] - 20, v[seg], color=K.INK, lw=0.7)
    axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("signal (arb. units)")
    axs[0].set_title("synthetic resting signal: waxing and waning 10 Hz bursts on slow noise")
    band = (f > 0.5) & (f < 60)
    off = band & ((f < 6) | (f > 15))
    lor = lambda ff, a, b: a / (b + ff ** 2)
    (a, b), _ = curve_fit(lor, f[off], P[off], p0=(P[1] * 10, 10))
    axs[1].loglog(f[band], P[band], color=K.ACC2, lw=1.6, label="power spectrum")
    axs[1].loglog(f[band], lor(f[band], a, b), "--", color=K.INK, lw=1.4, label=f"$a/(b + f^2)$, $b = {b:.0f}$ Hz$^2$")
    axs[1].set_xlabel("frequency $f$ (Hz)"); axs[1].set_ylabel("power"); axs[1].legend(fontsize=9)
    axs[1].set_title("an alpha peak on a Lorentzian (Brownian) background")
    K.savedata("ch17_spectrum", f=f, P=P, a=a, b=b)
    fig.tight_layout()
    K.save(fig, "ch17_spectrum", wide=True)


@njit(cache=True)
def grid_branching(L, sigma, T, p_spont, seed):
    """Active sites excite each of their 8 neighbours with probability sigma/8 in the next time bin; rare
    spontaneous activations start new cascades. Returns the activity (T, L, L)."""
    np.random.seed(seed)
    A = np.zeros((T, L, L), np.int8)
    for t in range(1, T):
        for i in range(L):
            for j in range(L):
                if np.random.random() < p_spont:
                    A[t, i, j] = 1
                if A[t - 1, i, j]:
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if di == 0 and dj == 0:
                                continue
                            ii, jj = i + di, j + dj
                            if 0 <= ii < L and 0 <= jj < L and np.random.random() < sigma / 8:
                                A[t, ii, jj] = 1
    return A


def avalanche_def():
    L = 8
    A = grid_branching(L, 1.0, 400000, 2e-4, 3)
    counts = A.reshape(len(A), -1).sum(1)
    # pick a medium avalanche to display
    sizes, durs = [], []
    starts = []
    cur, d = 0, 0
    for k, c in enumerate(counts):
        if c > 0:
            if d == 0:
                st = k
            cur += c; d += 1
        elif d > 0:
            sizes.append(cur); durs.append(d); starts.append(st); cur, d = 0, 0
    sizes, durs, starts = np.array(sizes), np.array(durs), np.array(starts)
    pick = np.where((durs >= 4) & (durs <= 6) & (sizes >= 14))[0][0]
    t0, dd = starts[pick] - 1, durs[pick] + 2
    fig = plt.figure(figsize=(13.4, 6.2))
    gs = fig.add_gridspec(2, 8, height_ratios=[1, 1.25])
    for k in range(8):
        ax = fig.add_subplot(gs[0, k])
        tt = t0 + k
        if k < dd:
            ax.imshow(A[tt], cmap="Greys", vmin=0, vmax=1)
            ax.set_title(f"bin {k + 1}" + (" (blank)" if A[tt].sum() == 0 else ""), fontsize=9)
        else:
            ax.axis("off"); continue
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(K.GREY)
    fig.text(0.5, 0.97, f"an avalanche of size {sizes[pick]} and duration {durs[pick]} bins: active frames bounded by blank ones", ha="center", fontsize=12)
    ax = fig.add_subplot(gs[1, :5])
    seg = slice(t0 - 40, t0 + 160)
    tt, ee = np.nonzero(A[seg].reshape(200, -1))
    ax.plot(tt, ee, "|", ms=4, color=K.INK)
    ax.axvspan(41, 41 + durs[pick] - 1, color=K.ACC2, alpha=0.18); ax.set_xlim(0, 200)
    ax.set_xlabel("time bin"); ax.set_ylabel("electrode (1–64)"); ax.set_title("raster of the 64 electrodes")
    ax2 = fig.add_subplot(gs[1, 5:])
    c, p = S.logbins(sizes, 20)
    ax2.loglog(c, p, "o", ms=5, color=K.ACC2, label="avalanche sizes")
    xs = np.logspace(0, 2, 20)
    ax2.loglog(xs, p[0] * xs ** -1.5, "k--", lw=1.3, label="$s^{-3/2}$")
    ax2.set_xlabel("size $s$ (active electrode-bins)"); ax2.set_ylabel("$P(s)$"); ax2.legend(fontsize=9)
    ax2.set_title("8 × 8 array: a power law cut off by the array size")
    K.savedata("ch17_avalanches", sizes=sizes, durs=durs)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    K.save(fig, "ch17_avalanches", wide=True, labels=False)


if __name__ == "__main__":
    which = sys.argv[1:] or ["spectrum", "avalanche_def"]
    for w in which:
        globals()[w]()
