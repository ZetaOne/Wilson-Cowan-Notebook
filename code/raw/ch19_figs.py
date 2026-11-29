"""Chapter 19 figures: the system-size expansion and balanced amplification. Linear-noise checks for one
population; the excitatory–inhibitory Markov model of Benayoun et al. (2010) (alpha = 0.1/ms, f = tanh for s > 0,
w0 = wE - wI = 0.2, h = 0.001, N = 800 each), whose fixed point does not move as wE + wI grows while its
fluctuations turn into bursts (Cowan, Neuman & van Drongelen 2016, Sec. 5).
Gillespie: stoch_lib (Numba). Run:  .venv/bin/python scripts/wilson-cowan/figs/ch19_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import stoch_lib as S
import figkit as K

# ---- one population (logistic, from Chapter 18), in its upper stable state
P1 = dict(w=8.0, h=0.42, alpha=1.0, beta=3.0, a=1.5, th=4.0)
f1 = lambda s: P1["beta"] / (1 + np.exp(-P1["a"] * (s - P1["th"])))
df1 = lambda s: P1["a"] * f1(s) * (1 - f1(s) / P1["beta"])
g1 = lambda n: -P1["alpha"] * n + (1 - n) * f1(P1["w"] * n + P1["h"])

# ---- Benayoun et al. (2010)
ALPHA, H, W0, NN = 0.1, 0.001, 0.2, 800
SUMS = [0.8, 1.8, 13.8]
COLS = [K.BLUE, K.ACC, K.ACC2]
ft = lambda s: np.where(s > 0, np.tanh(np.maximum(s, 0)), 0.0)


def sigma0():
    return brentq(lambda x: -ALPHA * x + (1 - x) * np.tanh(W0 * x + H), 1e-6, 0.999)


def ei(tot, T, seed, spikes=0, dt=0.1):
    wE, wI = (tot + W0) / 2, (tot - W0) / 2
    s0 = sigma0()
    return S.gillespie_ei(NN, NN, wE, wI, wE, wI, H, H, ALPHA, T, dt, seed, int(s0 * NN), int(s0 * NN), max_spikes=spikes)


def lna():
    nhi = brentq(g1, 0.5, 0.99)
    A = -P1["alpha"] - f1(P1["w"] * nhi + P1["h"]) + (1 - nhi) * P1["w"] * df1(P1["w"] * nhi + P1["h"])
    B = 2 * P1["alpha"] * nhi                               # alpha n + (1 - n) f = 2 alpha n at the fixed point
    var_th = B / (2 * abs(A))                               # N Var(n/N)
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    Ns = np.array([100, 200, 400, 800, 1600, 3200])
    v = []
    for j, N in enumerate(Ns):
        x = S.gillespie_e(N, P1["w"], P1["h"], P1["alpha"], 3000.0, 0.5, j + 1, int(nhi * N), 1, P1["beta"], P1["a"], P1["th"]) / N
        x = x[200:]
        v.append(N * x.var())
        if N == 800:
            xs = np.linspace(nhi - 0.08, nhi + 0.08, 200)
            sd = np.sqrt(var_th / N)
            axs[1].hist(x, bins=40, density=True, color=K.ACC, alpha=0.45, label="Gillespie, $N = 800$")
            axs[1].plot(xs, np.exp(-(xs - nhi) ** 2 / (2 * sd ** 2)) / np.sqrt(2 * np.pi) / sd, color=K.INK, lw=2, label="linear noise: Gaussian")
    axs[0].semilogx(Ns, v, "o", ms=8, color=K.ACC, label="Gillespie")
    axs[0].axhline(var_th, color=K.INK, lw=1.6, ls="--", label=f"van Kampen: $B/2|A| = {var_th:.3f}$")
    axs[0].set_ylim(0, 2 * var_th); axs[0].set_xlabel("$N$"); axs[0].set_ylabel("$N\\,\\mathrm{Var}(n/N)$")
    axs[0].set_title("fluctuations shrink exactly like $1/\\sqrt{N}$"); axs[0].legend(fontsize=9)
    axs[1].set_xlabel("$n/N$"); axs[1].set_ylabel("density"); axs[1].legend(fontsize=9)
    axs[1].set_title("and are Gaussian around the stable state")
    K.savedata("ch19_lna", Ns=Ns, v=np.array(v), var_th=var_th, nhi=nhi, A=A, B=B)
    fig.tight_layout()
    K.save(fig, "ch19_lna", wide=True)


def nullclines(tot, E):
    """E- and I-nullclines of the mean field (each: solve for I given E)."""
    wE, wI = (tot + W0) / 2, (tot - W0) / 2
    out = []
    for target in ("E", "I"):
        I = np.full_like(E, np.nan)
        for k, e in enumerate(E):
            if target == "E":
                F = lambda i: -ALPHA * e + (1 - e) * ft(wE * e - wI * i + H)
            else:
                F = lambda i: -ALPHA * i + (1 - i) * ft(wE * e - wI * i + H)
            try:
                I[k] = brentq(F, 0, 1)
            except ValueError:
                pass
        out.append(I)
    return out


def balanced():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.3))
    s0 = sigma0()
    E = np.linspace(0.001, 0.999, 300)
    out = {}
    for ax, tot, col in zip(axs, SUMS, COLS):
        nE, nI = nullclines(tot, E)
        ax.plot(E, nE, color=K.ACC2, lw=1.6, label="$\\dot E = 0$")
        ax.plot(E, nI, color=K.BLUE, lw=1.6, ls="--", label="$\\dot I = 0$")
        wE, wI = (tot + W0) / 2, (tot - W0) / 2
        Xd = S.wc_mean_field(wE, wI, wE, wI, H, H, ALPHA, (0.9, 0.05), 200.0, 0.02)
        ax.plot(Xd[:, 0], Xd[:, 1], color=K.INK, lw=2, label="deterministic")
        Es, Is, _ = ei(tot, 1500.0, 3, dt=0.5)
        ax.plot(Es[200:], Is[200:], color=col, lw=0.5, alpha=0.8, label="stochastic, $N = 800$")
        ax.plot(s0, s0, "o", ms=9, color="#f2c14e", mec=K.INK, zorder=6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("$E$"); ax.set_ylabel("$I$"); ax.set_title(f"$w_E + w_I = {tot}$")
        out[f"E{tot}"] = Es[::4]; out[f"I{tot}"] = Is[::4]
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("same fixed point ($w_E - w_I = 0.2$), ever more parallel nullclines, ever larger fluctuations", fontsize=12)
    K.savedata("ch19_balanced", **out)
    fig.tight_layout()
    K.save(fig, "ch19_balanced", wide=True)


def bursts():
    fig = plt.figure(figsize=(13.4, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15])
    out = {}
    for j, (tot, col) in enumerate(zip(SUMS, COLS)):
        Es, Is, sp = ei(tot, 60000.0, 11 + j, spikes=20_000_000, dt=0.1)
        ax = fig.add_subplot(gs[0, j])
        seg = slice(20000, 30000)
        t = np.arange(len(Es))[seg] * 0.1
        ax.plot(t, Es[seg], color=col, lw=0.6)
        ax.set_ylim(0, 1); ax.set_xlabel("time (ms)"); ax.set_ylabel("$E$ (fraction active)")
        ax.set_title(f"$w_E + w_I = {tot}$")
        sp = sp[sp > 500]
        isi = np.mean(np.diff(sp))
        sz, du = S.avalanches_from_times(sp, isi)
        c, p = S.logbins(sz, 28)
        ax2 = fig.add_subplot(gs[1, j])
        ax2.loglog(c, p, "o", ms=4, color=K.INK)
        fit = (c >= 3) & (c <= 300)
        if tot < 10:
            ax2.text(0.95, 0.9, "short-tailed: no power law", transform=ax2.transAxes, ha="right", fontsize=10, color=col)
        elif fit.sum() > 4:
            k, b = np.polyfit(np.log(c[fit]), np.log(p[fit]), 1)
            xx = np.logspace(0, np.log10(c.max()), 20)
            ax2.loglog(xx, np.exp(b) * xx ** k, "--", color=col, lw=1.6, label=f"slope {k:.2f} (sizes 3–300)")
            ax2.legend(fontsize=9)
        ax2.set_xlabel("avalanche size (spikes)"); ax2.set_ylabel("$P(s)$")
        ax2.set_title(f"bin = mean inter-spike interval ({isi * 1000:.0f} µs)", fontsize=10)
        out[f"s{tot}"] = np.c_[c, p]; out[f"E{tot}"] = Es[seg]
        print(tot, "mean E", Es[5000:].mean(), "avalanches", len(sz))
    K.savedata("ch19_bursts", **out)
    fig.tight_layout()
    K.save(fig, "ch19_bursts", wide=True)


def amplification():
    """Linearised Sigma–Delta dynamics (Murphy & Miller 2009): a feedforward link wff from Delta to Sigma."""
    s0 = sigma0()
    fs0 = np.tanh(W0 * s0 + H); dfs0 = 1 - fs0 ** 2
    l2 = ALPHA + fs0
    l1 = l2 - (1 - s0) * W0 * dfs0      # Jacobian of (18.5); the published formula prints a plus sign
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    t = np.linspace(0, 60, 600)
    out = {}
    for tot, col in zip(SUMS, COLS):
        wff = (1 - s0) * tot * dfs0
        # Delta(0) = 0.01, Sigma(0) = 0
        D = 0.01 * np.exp(-l2 * t)
        Sg = 0.01 * wff / (l1 - l2) * (np.exp(-l2 * t) - np.exp(-l1 * t))
        axs[0].plot(t, Sg, color=col, lw=2, label=f"$w_E + w_I = {tot}$ ($w_{{ff}} = {wff:.2f}$)")
        axs[1].plot(D, Sg, color=col, lw=2)
        out[f"S{tot}"] = Sg
    axs[0].plot(t, 0.01 * np.exp(-l2 * t), color=K.GREY, lw=1.4, ls="--", label="the kick itself, $\\Delta(t)$")
    axs[0].set_xlabel("time (ms)"); axs[0].set_ylabel("$\\Sigma(t)$ after a kick $\\Delta(0) = 0.01$")
    axs[0].set_title(f"balanced amplification ($\\lambda_1 = {l1:.2f}$, $\\lambda_2 = {l2:.2f}$ per ms)")
    axs[0].legend(fontsize=9)
    axs[1].set_xlabel("$\\Delta = (E - I)/2$"); axs[1].set_ylabel("$\\Sigma = (E + I)/2$ deviation")
    axs[1].set_title("a small difference drives a large common response")
    K.savedata("ch19_amplification", t=t, l1=l1, l2=l2, **out)
    fig.tight_layout()
    K.save(fig, "ch19_amplification", wide=True)


if __name__ == "__main__":
    print("Sigma0 =", sigma0())
    which = sys.argv[1:] or ["lna", "balanced", "bursts", "amplification"]
    for w in which:
        globals()[w]()
