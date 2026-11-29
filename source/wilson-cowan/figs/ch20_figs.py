"""Chapter 20 figures: criticality and directed percolation in the Markov Wilson–Cowan model. With no external
input the quiescent state is absorbing; the mean field has a transcritical bifurcation at w = alpha, the
mean-field directed-percolation critical point (Cowan, Neuman & van Drongelen 2016, Sec. 5.3; Buice & Cowan 2007).
Gillespie: stoch_lib (Numba); mean field: XPPAUT through pyauto-xpp.
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch20_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import brentq
import wc_lib as W
import stoch_lib as S
import figkit as K

ALPHA = 1.0
ODE = """# mean field with no input: n' = -alpha n + (1 - n) tanh(w n)
n'=-alpha*n+(1-n)*tanh(w*n)
par w=1.2,alpha=1
init n=0.9
@ meth=cvode,tol=1e-10,atol=1e-12,dt=0.05,total=400
done
"""


def nstar(w):
    if w <= ALPHA:
        return 0.0
    return brentq(lambda n: -ALPHA * n + (1 - n) * np.tanh(w * n), 1e-9, 1.0)


@njit(cache=True)
def avalanche_e(N, w, alpha, n_aval, cap, seed):
    """Start one active neuron in an otherwise silent network (h = 0) and run until the absorbing state.
    Returns sizes (activations, counting the seed) and durations (time)."""
    np.random.seed(seed)
    sizes = np.zeros(n_aval, np.int64); durs = np.zeros(n_aval)
    for a in range(n_aval):
        n = 1; size = 1; t = 0.0
        while n > 0 and size < cap:
            b = (N - n) * np.tanh(w * n / N)
            d = alpha * n
            R = b + d
            t += np.random.exponential(1.0 / R)
            if np.random.random() * R < b:
                n += 1; size += 1
            else:
                n -= 1
        sizes[a] = size; durs[a] = t
    return sizes, durs


def absorbing():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2))
    ws = np.linspace(0.5, 2.0, 300)
    axs[0].plot(ws, [nstar(w) for w in ws], color=K.ACC2, lw=2.4, label="active state (stable)")
    axs[0].plot(ws[ws <= 1], 0 * ws[ws <= 1], color=K.INK, lw=2.4, label="quiescent, absorbing (stable)")
    axs[0].plot(ws[ws > 1], 0 * ws[ws > 1], "--", color=K.INK, lw=1.6, label="quiescent (unstable)")
    # Gillespie: long-time activity of a finite network started fully active
    N = 2000
    sim_w = np.array([0.7, 0.9, 1.0, 1.1, 1.3, 1.5, 1.8])
    dens = []
    for k, w in enumerate(sim_w):
        x = S.gillespie_e(N, w, 0.0, ALPHA, 300.0, 0.5, k + 1, N, 0, 1.0, 1.0, 0.0) / N
        dens.append(x[-200:].mean())
    axs[0].plot(sim_w, dens, "o", ms=7, mfc="none", mec=K.ACC, mew=1.8, label=f"Gillespie, $N = {N}$, $t = 200$–$300$")
    axs[0].axvline(ALPHA, color=K.GREY, lw=0.8, ls=":")
    axs[0].set_xlabel("$w/\\alpha$"); axs[0].set_ylabel("fraction active $n$"); axs[0].legend(fontsize=8)
    axs[0].set_title("a transcritical bifurcation at $w = \\alpha$")
    # decay from full activity: exponential below, 1/t at, saturation above
    m = W.load_text(ODE)
    out = {}
    for w, col in [(0.9, K.BLUE), (1.0, K.ACC2), (1.1, K.ORANGE)]:
        m.set(w=w, n=0.9); tr = m.run(total=400)
        axs[1].loglog(tr.t[1:], tr["n"][1:], color=col, lw=2, label=f"$w/\\alpha = {w}$")
        x = S.gillespie_e(20000, w, 0.0, ALPHA, 400.0, 0.25, 3, 18000, 0, 1.0, 1.0, 0.0) / 20000
        tt = np.arange(len(x)) * 0.25
        axs[1].loglog(tt[1:], np.maximum(x[1:], 1e-6), color=col, lw=0.7, alpha=0.6)
        out[f"mf{w}"] = np.c_[tr.t, tr["n"]]
    tt = np.logspace(0.5, 2.6, 20)
    axs[1].loglog(tt, 1.0 / tt, "k--", lw=1.4, label="$1/t$ (mean-field DP, $\\delta = 1$)")
    axs[1].set_ylim(1e-3, 1.2); axs[1].set_xlabel("time (units of $1/\\alpha$)"); axs[1].set_ylabel("$n(t)$")
    axs[1].set_title("decay from full activity"); axs[1].legend(fontsize=8)
    # time course of a finite network near criticality: activity wanders and is absorbed
    for k, (seed, col) in enumerate([(3, K.ACC2), (4, K.ORANGE)]):
        x = S.gillespie_e(100, 1.5, 0.0, ALPHA, 2000.0, 0.5, seed, 30, 0, 1.0, 1.0, 0.0) / 100
        axs[2].plot(np.arange(len(x)) * 0.5, x, color=col, lw=0.7, label=f"run {k + 1}")
    axs[2].axhline(nstar(1.5), color=K.GREY, lw=1, ls=":", label="mean-field active state")
    axs[2].set_xlabel("time (units of $1/\\alpha$)"); axs[2].set_ylabel("$n/N$")
    axs[2].set_title("$N = 100$, $w/\\alpha = 1.5$: absorbed in the end")
    axs[2].legend(fontsize=8)
    K.savedata("ch20_absorbing", sim_w=sim_w, dens=np.array(dens), **out)
    fig.tight_layout()
    K.save(fig, "ch20_absorbing", wide=True)


def avalanches():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2))
    N = 10 ** 6
    out = {}
    means = []
    for w, col in [(0.8, K.BLUE), (0.95, K.ACC), (1.0, K.ACC2)]:
        s, d = avalanche_e(N, w, ALPHA, 200000, 10 ** 6, 5)
        c, p = S.logbins(s, 30); cd, pd = S.logbins(np.maximum(d, 1e-3) * 10, 30)
        axs[0].loglog(c, p, "o", ms=4, color=col, label=f"$w/\\alpha = {w}$")
        axs[1].loglog(cd / 10, pd * 10, "o", ms=4, color=col, label=f"$w/\\alpha = {w}$")
        out[f"s{w}"] = np.c_[c, p]
    xs = np.logspace(0, 5.5, 30)
    axs[0].loglog(xs, 0.3 * xs ** -1.5, "k--", lw=1.4, label="$s^{-3/2}$")
    xd = np.logspace(0.3, 3, 30)
    axs[1].loglog(xd, 1.0 * xd ** -2.0, "k--", lw=1.4, label="$T^{-2}$")
    axs[0].set_xlabel("avalanche size $s$"); axs[0].set_ylabel("$P(s)$"); axs[0].legend(fontsize=9); axs[0].set_title("one active neuron in a silent network")
    axs[1].set_xlabel("duration $T$ (units of $1/\\alpha$)"); axs[1].set_ylabel("$P(T)$"); axs[1].legend(fontsize=9); axs[1].set_title("durations")
    ws = np.array([0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98])
    for w in ws:
        s, _ = avalanche_e(N, w, ALPHA, 40000, 10 ** 7, 9)
        means.append(s.mean())
    axs[2].loglog(1 - ws, means, "o", ms=7, color=K.ACC2, label="Gillespie")
    eps = np.logspace(-2, 0, 30)
    axs[2].loglog(eps, 1 / eps, "k--", lw=1.4, label="$1/(1 - w/\\alpha)$")
    axs[2].set_xlabel("distance from criticality $1 - w/\\alpha$"); axs[2].set_ylabel("mean avalanche size")
    axs[2].set_title("the mean size diverges at $w = \\alpha$"); axs[2].legend(fontsize=9)
    K.savedata("ch20_avalanches", ws=ws, means=np.array(means), **out)
    fig.tight_layout()
    K.save(fig, "ch20_avalanches", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["absorbing", "avalanches"]
    for w in which:
        globals()[w]()
