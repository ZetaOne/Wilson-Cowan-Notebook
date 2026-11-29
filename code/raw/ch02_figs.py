"""Chapter 2 figures: one neuron. The Hodgkin–Huxley spike and its threshold; excitability in the FitzHugh–Nagumo
phase plane; f–I curves of the two kinds (HH: a jump, Hopf; theta/QIF: from zero, saddle-node on a circle) and the
leaky integrate-and-fire neuron. ODEs: XPPAUT through pyauto-xpp.
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch02_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import wc_lib as W
import figkit as K

HH = """# Hodgkin-Huxley (1952), modern convention (rest near -65 mV), current pulse of amplitude amp from t0 to t0+dur
am(v)=0.1*(v+40)/(1-exp(-(v+40)/10))
bm(v)=4*exp(-(v+65)/18)
ah(v)=0.07*exp(-(v+65)/20)
bh(v)=1/(1+exp(-(v+35)/10))
an(v)=0.01*(v+55)/(1-exp(-(v+55)/10))
bn(v)=0.125*exp(-(v+65)/80)
iapp=i0+amp*heav(t-t0)*heav(t0+dur-t)
v'=(iapp-gna*m^3*h*(v-ena)-gk*n^4*(v-ek)-gl*(v-el))/c
m'=am(v)*(1-m)-bm(v)*m
h'=ah(v)*(1-h)-bh(v)*h
n'=an(v)*(1-n)-bn(v)*n
par i0=0,amp=0,t0=5,dur=1,gna=120,gk=36,gl=0.3,ena=50,ek=-77,el=-54.4,c=1
init v=-65,m=0.0529,h=0.596,n=0.3177
@ meth=rk4,dt=0.01,total=40,maxstor=200000,bound=1e6
done
"""
FHN = """# FitzHugh-Nagumo
v'=v-v^3/3-w+i
w'=eps*(v+a-b*w)
par i=0,a=0.7,b=0.8,eps=0.08
init v=-1.2,w=-0.62
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.05,total=100
done
"""


def hh():
    m = W.load_text(HH)
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    rest = dict(v=-65, m=0.0529, h=0.596, n=0.3177)
    for amp, col in [(2, K.BLUE), (4, K.ACC), (6, K.ORANGE), (8, K.ACC2), (12, K.INK)]:
        m.set(amp=amp, i0=0, **rest); tr = m.run(total=30)
        axs[0].plot(tr.t, tr["v"], color=col, lw=1.6, label=f"pulse {amp} µA/cm² × 1 ms")
    axs[0].set_xlabel("time (ms)"); axs[0].set_ylabel("$V$ (mV)"); axs[0].legend(fontsize=8)
    axs[0].set_title("all or none: a threshold between 6 and 8")
    m.set(amp=12, **rest); tr = m.run(total=20)
    for k, col in [("m", K.ACC2), ("h", K.BLUE), ("n", K.ORANGE)]:
        axs[1].plot(tr.t, tr[k], color=col, lw=2, label=f"${k}$")
    axs[1].set_xlabel("time (ms)"); axs[1].set_ylabel("gating variable"); axs[1].legend(fontsize=9)
    axs[1].set_title("fast $m$ opens Na; slower $h$ closes it, $n$ opens K")
    m.set(amp=0, i0=10, **rest); tr = m.run(total=100)
    axs[2].plot(tr.t, tr["v"], color=K.ACC2, lw=1.3)
    axs[2].set_xlabel("time (ms)"); axs[2].set_ylabel("$V$ (mV)"); axs[2].set_title("constant current 10 µA/cm²: repetitive firing")
    fig.tight_layout()
    K.save(fig, "ch02_hh", wide=True)


def fhn():
    m = W.load_text(FHN)
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    v = np.linspace(-2.5, 2.5, 400)
    ax = axs[0]
    ax.plot(v, v - v ** 3 / 3, color=K.GREEN, lw=2, label="$\\dot v = 0$")
    ax.plot(v, (v + 0.7) / 0.8, color=K.RED if hasattr(K, "RED") else "#c0392b", lw=2, label="$\\dot w = 0$")
    v0, w0 = -1.199, -0.624
    for dv, col in [(0.45, K.BLUE), (0.65, K.ACC2)]:
        m.set(v=v0 + dv, w=w0, i=0); tr = m.run(total=60)
        ax.plot(tr["v"], tr["w"], color=col, lw=2, label=f"kick $\\Delta v = {dv}$")
        axs[1].plot(tr.t, tr["v"], color=col, lw=2, label=f"kick $\\Delta v = {dv}$")
    ax.plot(v0, w0, "o", ms=9, color="#f2c14e", mec=K.INK, zorder=5)
    ax.set_xlim(-2.5, 2.5); ax.set_ylim(-1, 2); ax.set_xlabel("$v$ (fast, voltage-like)"); ax.set_ylabel("$w$ (slow recovery)")
    ax.legend(fontsize=8, loc="upper left"); ax.set_title("excitability: the middle branch is the threshold")
    axs[1].set_xlabel("time"); axs[1].set_ylabel("$v$"); axs[1].legend(fontsize=9); axs[1].set_title("small kick decays, large kick fires")
    fig.tight_layout()
    K.save(fig, "ch02_fhn", wide=True)


def fi():
    m = W.load_text(HH)
    rest = dict(v=-65, m=0.0529, h=0.596, n=0.3177)
    I = np.linspace(0, 40, 41)
    f = []
    for i0 in I:
        m.set(amp=0, i0=i0, **rest); tr = m.run(total=600)
        t, V = np.asarray(tr.t), np.asarray(tr["v"])
        up = np.where((V[1:] > 0) & (V[:-1] <= 0))[0]
        sp = t[up][t[up] > 200]
        f.append(1000 * (len(sp) - 1) / (sp[-1] - sp[0]) if len(sp) > 2 else 0.0)
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    axs[0].plot(I, f, "o-", ms=4, color=K.ACC2, lw=1.5)
    axs[0].set_xlabel("current $I$ (µA/cm²)"); axs[0].set_ylabel("firing rate (Hz)")
    axs[0].set_title("Hodgkin–Huxley: firing starts at a jump (type II)")
    Iq = np.linspace(-0.5, 2, 300)
    axs[1].plot(Iq, np.where(Iq > 0, np.sqrt(np.maximum(Iq, 0)) / np.pi, 0), color=K.ACC, lw=2.2, label="θ-neuron / QIF: $\\sqrt{I}/\\pi$")
    tau, Il = 1.0, np.linspace(0, 4, 300)
    with np.errstate(divide="ignore"):
        lif = np.where(Il > 1, 1 / (tau * np.log(Il / np.maximum(Il - 1, 1e-12))), 0)
    axs[1].plot(Il - 1, lif, color=K.ORANGE, lw=2.2, ls="--", label="leaky integrate-and-fire")
    axs[1].set_xlabel("input above threshold"); axs[1].set_ylabel("rate (per time unit)"); axs[1].legend(fontsize=9)
    axs[1].set_title("type I: firing starts from zero")
    th = np.linspace(-np.pi, np.pi, 400)
    for Ib, col in [(-0.3, K.BLUE), (0.0, K.INK), (0.3, K.ACC2)]:
        axs[2].plot(th, 1 - np.cos(th) + (1 + np.cos(th)) * Ib, color=col, lw=2, label=f"$I = {Ib}$")
    axs[2].axhline(0, color=K.GREY, lw=0.8)
    axs[2].set_xlabel("phase $\\theta$"); axs[2].set_ylabel("$\\dot\\theta$")
    axs[2].set_title("the θ-neuron: rest and threshold merge at $I = 0$"); axs[2].legend(fontsize=9)
    axs[2].set_xticks([-np.pi, 0, np.pi]); axs[2].set_xticklabels(["$-\\pi$", "0", "$\\pi$ (spike)"])
    K.savedata("ch02_fi", I=I, f=np.array(f))
    fig.tight_layout()
    K.save(fig, "ch02_fi", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["hh", "fhn", "fi"]
    for w in which:
        globals()[w]()
