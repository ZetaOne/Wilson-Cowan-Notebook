"""Chapter 18 figures: a Markov Wilson–Cowan model. Two-state neurons, the master equation, its mean field,
exact stationary distributions and noise-driven switching (Cowan, Neuman & van Drongelen 2016, Sec. 4).
Gillespie simulations: stoch_lib (Numba); the mean-field ODE: XPPAUT through pyauto-xpp.
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch18_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.optimize import brentq
import wc_lib as W
import stoch_lib as S
import figkit as K

# one excitatory population, logistic response, bistable (alpha = 1: time in units of the active lifetime)
P = dict(w=8.0, h=0.42, alpha=1.0, beta=3.0, a=1.5, th=4.0)
f = lambda s: P["beta"] / (1 + np.exp(-P["a"] * (s - P["th"])))
g = lambda n: -P["alpha"] * n + (1 - n) * f(P["w"] * n + P["h"])
ODE = """# mean field of the one-population master equation (Cowan et al. 2016, eq. 13)
f(s)=beta/(1+exp(-a*(s-th)))
n'=-alpha*n+(1-n)*f(w*n+h)
par w=8,h=0.42,alpha=1,beta=3,a=1.5,th=4
init n=0.1
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.01,total=10
done
"""


def fixed_points():
    xs = np.linspace(0, 1, 4001)
    return [brentq(g, a, b) for a, b in zip(xs[:-1], xs[1:]) if g(a) * g(b) < 0]


def gil(N, n0, T, dt, seed):
    return S.gillespie_e(N, P["w"], P["h"], P["alpha"], T, dt, seed, n0, 1, P["beta"], P["a"], P["th"]) / N


def markov():
    fig = plt.figure(figsize=(13.4, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 1.2, 1.2])
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    for x, lab, col in [(0.22, "quiescent\n$q$", K.GREY), (0.78, "active\n$a$", K.ACC2)]:
        ax.add_patch(FancyBboxPatch((x - 0.16, 0.42), 0.32, 0.22, boxstyle="round,pad=0.02", fc=col, ec="none", alpha=0.25))
        ax.text(x, 0.53, lab, ha="center", va="center", fontsize=13)
    ax.add_patch(FancyArrowPatch((0.38, 0.62), (0.62, 0.62), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=18, lw=1.8, color=K.INK))
    ax.add_patch(FancyArrowPatch((0.62, 0.44), (0.38, 0.44), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>", mutation_scale=18, lw=1.8, color=K.INK))
    ax.text(0.5, 0.83, "$f(s)$, $s = w\\,n/N + h$", ha="center", fontsize=12)
    ax.text(0.5, 0.22, "$\\alpha$", ha="center", fontsize=13)
    ax.set_title("each neuron: a two-state Markov chain")
    m = W.load_text(ODE)
    out = {}
    for j, (N, col) in enumerate([(50, K.ORANGE), (2000, K.BLUE)]):
        ax = fig.add_subplot(gs[1 + j])
        for n0, seed in [(0.20, 1), (0.27, 2), (0.33, 3), (0.45, 4)]:
            x = gil(N, int(n0 * N), 12.0, 0.01, seed + 10 * j)
            t = np.arange(len(x)) * 0.01
            ax.plot(t, x, color=col, lw=0.9, alpha=0.85)
            m.set(n=n0); tr = m.run(total=12.0)
            ax.plot(tr.t, tr["n"], color=K.INK, lw=1.6, ls="--")
            out[f"N{N}_{n0}"] = x[::10]
        for r in fixed_points():
            ax.axhline(r, color=K.GREY, lw=0.8, ls=":")
        ax.set_xlabel("time (units of $1/\\alpha$)"); ax.set_ylabel("fraction active $n/N$")
        ax.set_title(f"$N = {N}$: Gillespie (colour) and mean field (dashed)")
        ax.set_ylim(-0.02, 0.9)
    K.savedata("ch18_markov", **out)
    fig.tight_layout()
    K.save(fig, "ch18_markov", wide=True)


def stationary():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2))
    n = np.linspace(0, 1, 500)
    ax = axs[0]
    ax.plot(n, P["alpha"] * n, color=K.INK, lw=2, label="loss $\\alpha n$")
    ax.plot(n, (1 - n) * f(P["w"] * n + P["h"]), color=K.ACC, lw=2, label="gain $(1-n)f(wn + h)$")
    for r, st in zip(fixed_points(), [True, False, True]):
        ax.plot(r, P["alpha"] * r, "o", ms=8, color=K.ACC2 if st else "white", mec=K.ACC2, mew=2, zorder=5)
    ax.set_xlabel("$n$ (fraction active)"); ax.set_ylabel("rate"); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("mean field: gain = loss at three points")
    out = {}
    cols = [K.ORANGE, K.ACC2, K.BLUE]
    for N, col in zip([50, 200, 1000], cols):
        Pn = S.stationary_e(N, P["w"], P["h"], P["alpha"], 1, P["beta"], P["a"], P["th"])
        x = np.arange(N + 1) / N
        axs[1].plot(x, Pn * N, color=col, lw=1.8, label=f"$N = {N}$")
        U = -np.log(np.maximum(Pn, 1e-300)) / N
        axs[2].plot(x, U - U[x < fixed_points()[1]].min(), color=col, lw=1.8, label=f"$N = {N}$")
        out[f"P{N}"] = Pn
    for r, st in zip(fixed_points(), [True, False, True]):
        for ax in axs[1:]:
            ax.axvline(r, color=K.GREY, lw=0.8, ls=":" if st else "--")
    axs[1].set_xlabel("$n/N$"); axs[1].set_ylabel("$N\\,P_n$"); axs[1].legend(fontsize=9); axs[1].set_title("exact stationary distribution")
    axs[1].set_yscale("log"); axs[1].set_ylim(1e-6, 50)
    axs[2].set_xlabel("$n/N$"); axs[2].set_ylabel("$-\\frac{1}{N}\\ln P_n$ (low state at 0)"); axs[2].legend(fontsize=9)
    axs[2].set_title("$-\\ln P_n/N$ settles to one landscape as $N$ grows"); axs[2].set_ylim(-0.06, 0.2)
    K.savedata("ch18_stationary", **out)
    fig.tight_layout()
    K.save(fig, "ch18_stationary", wide=True)


def mfpt(N, i, j):
    """mean first-passage time from i to j > i in the birth-death chain (exact)."""
    k = np.arange(N + 1)
    b = (N - k) * f(P["w"] * k / N + P["h"]); d = P["alpha"] * k
    logpi = np.zeros(N + 1)
    for q in range(1, N + 1):
        logpi[q] = logpi[q - 1] + np.log(b[q - 1]) - np.log(d[q])
    T = 0.0
    for q in range(i, j):
        T += np.sum(np.exp(logpi[:q + 1] - logpi[q])) / b[q]
    return T


def switching():
    fig, axs = plt.subplots(1, 2, figsize=(13.0, 4.0), gridspec_kw={"width_ratios": [1.7, 1]})
    N = 20
    x = gil(N, 0, 4000.0, 0.5, 7)
    t = np.arange(len(x)) * 0.5
    axs[0].plot(t, x, color=K.ACC2, lw=0.6)
    lo, mid, hi = fixed_points()
    for r in (lo, hi):
        axs[0].axhline(r, color=K.GREY, lw=0.8, ls=":")
    axs[0].axhline(mid, color=K.GREY, lw=0.8, ls="--")
    axs[0].set_xlabel("time (units of $1/\\alpha$)"); axs[0].set_ylabel("$n/N$"); axs[0].set_title(f"$N = {N}$: noise drives switches between the two stable states")
    Ns = np.array([10, 20, 30, 40, 60, 80, 100, 130, 160])
    up = [mfpt(n, int(round(lo * n)), int(round(mid * n)) + 1) for n in Ns]
    axs[1].semilogy(Ns, up, "o-", color=K.ACC, lw=1.6, label="exact (birth–death formula)")
    # Gillespie check at small N
    sims = []
    for n in [10, 20, 30]:
        ts = []
        for s in range(40):
            xx = S.gillespie_e(n, P["w"], P["h"], P["alpha"], 20000.0, 0.05, 100 + s, int(round(lo * n)), 1, P["beta"], P["a"], P["th"])
            k = np.argmax(xx >= int(round(mid * n)) + 1)
            if xx[k] >= int(round(mid * n)) + 1:
                ts.append(k * 0.05)
        sims.append(np.mean(ts))
    axs[1].semilogy([10, 20, 30], sims, "s", ms=8, mfc="none", mec=K.INK, mew=1.6, label="Gillespie (40 runs)")
    axs[1].set_xlabel("$N$"); axs[1].set_ylabel("mean time to leave the low state")
    axs[1].set_title("escape time grows exponentially with $N$"); axs[1].legend(fontsize=9)
    K.savedata("ch18_switching", t=t, x=x, Ns=Ns, up=np.array(up), sims=np.array(sims))
    fig.tight_layout()
    K.save(fig, "ch18_switching", wide=True)


if __name__ == "__main__":
    print("fixed points", fixed_points())
    which = sys.argv[1:] or ["markov", "stationary", "switching"]
    for w in which:
        globals()[w]()
