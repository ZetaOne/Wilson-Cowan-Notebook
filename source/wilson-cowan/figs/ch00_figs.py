"""Chapter 0 figures: a dynamics primer. Flows on a line, linear stability in the plane (trace and determinant),
the basic bifurcations, and noise in a double well. Every ODE and Langevin run: XPPAUT through pyauto-xpp.
Run:  .venv/bin/python scripts/wilson-cowan/figs/ch00_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import wc_lib as W
import figkit as K

LINE = """# a flow on a line: x' = x - x^3
x'=x-x^3
init x=0.1
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.01,total=6
done
"""
LIN2 = """# a linear system in the plane
x'=a*x+b*y
y'=c*x+d*y
par a=-1,b=0,c=0,d=-2
init x=1,y=1
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.01,total=8,bound=1e6
done
"""
HOPF = """# Hopf normal form in Cartesian coordinates
x'=mu*x-y-x*(x^2+y^2)
y'=x+mu*y-y*(x^2+y^2)
par mu=0.2
init x=0.01,y=0
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.02,total=400,maxstor=100000
done
"""
WELL = """# Langevin dynamics in a double well V = x^4/4 - x^2/2
wiener w
x'=x-x^3+sqrt(d)*w
par d=0.25
init x=-1
@ meth=euler,dt=0.01,total=4000,maxstor=500000,nout=5
done
"""


def phaseline():
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    x = np.linspace(-1.6, 1.6, 400)
    ax = axs[0]
    ax.axhline(0, color=K.GREY, lw=0.8)
    ax.plot(x, x - x ** 3, color=K.ACC, lw=2.2)
    for xs in np.linspace(-1.45, 1.45, 12):
        v = xs - xs ** 3
        if abs(v) > 0.03:
            ax.annotate("", xy=(xs + 0.12 * np.sign(v), 0), xytext=(xs, 0), arrowprops=dict(arrowstyle="-|>", color=K.ORANGE, lw=1.8))
    for xs, st in [(-1, True), (0, False), (1, True)]:
        ax.plot(xs, 0, "o", ms=10, color=K.ACC2 if st else "white", mec=K.ACC2, mew=2, zorder=5)
    ax.set_xlabel("$x$"); ax.set_ylabel("$\\dot x = x - x^3$"); ax.set_title("the graph of $f$ decides everything")
    m = W.load_text(LINE)
    for x0 in [-1.5, -0.6, -0.15, 0.05, 0.3, 0.9, 1.5]:
        m.set(x=x0); tr = m.run(total=6)
        axs[1].plot(tr.t, tr["x"], color=K.ACC2 if abs(x0) > 0.2 else K.BLUE, lw=1.6)
    for y in (-1, 1):
        axs[1].axhline(y, color=K.GREY, lw=0.8, ls=":")
    axs[1].axhline(0, color=K.GREY, lw=0.8, ls="--")
    axs[1].set_xlabel("$t$"); axs[1].set_ylabel("$x(t)$"); axs[1].set_title("solutions slide to the stable points")
    fig.tight_layout()
    K.save(fig, "ch00_phaseline", wide=True)


def tracedet():
    fig = plt.figure(figsize=(13.4, 5.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.6, 1, 1, 0.001])
    ax = fig.add_subplot(gs[:, 0])
    tr = np.linspace(-4, 4, 400)
    ax.plot(tr, tr ** 2 / 4, color=K.INK, lw=1.6)
    ax.axhline(0, color=K.INK, lw=1.2); ax.axvline(0, color=K.INK, lw=1.2)
    ax.fill_between(tr, -4, 0, color=K.GREY, alpha=0.15)
    ax.text(0, -2, "saddles", ha="center", fontsize=12)
    ax.text(-3.2, 0.4, "stable\nnodes", ha="center", fontsize=11); ax.text(3.2, 0.4, "unstable\nnodes", ha="center", fontsize=11)
    ax.text(-1.2, 3.2, "stable\nfoci", ha="center", fontsize=11); ax.text(1.2, 3.2, "unstable\nfoci", ha="center", fontsize=11)
    ax.text(0.1, 4.5, "centres", fontsize=10, color=K.ACC2)
    ax.annotate("$\\Delta = \\tau^2/4$", xy=(3.2, 2.56), xytext=(2.2, 4.4), fontsize=11, arrowprops=dict(arrowstyle="->", color=K.INK))
    examples = [("stable node", (-1, 0, 0, -2), (-3, 2)), ("stable focus", (-0.3, -1, 1, -0.3), (-0.6, 1.09)),
                ("saddle", (1, 0, 0, -1), (0, -1)), ("centre", (0, -1, 1, 0), (0, 1))]
    for name, _, (t, d) in examples:
        ax.plot(t, d, "o", ms=9, color=K.ACC2)
    ax.set_xlim(-4, 4); ax.set_ylim(-3, 5); ax.set_xlabel("trace $\\tau = \\lambda_1 + \\lambda_2$")
    ax.set_ylabel("determinant $\\Delta = \\lambda_1\\lambda_2$"); ax.set_title("the trace–determinant plane")
    m = W.load_text(LIN2)
    for k, (name, (a, b, c, d), _) in enumerate(examples):
        axp = fig.add_subplot(gs[k // 2, 1 + k % 2])
        m.set(a=a, b=b, c=c, d=d)
        starts = [(1.2 * np.cos(a_), 1.2 * np.sin(a_)) for a_ in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
        if name == "saddle":
            starts = [(x_, y_) for x_ in (-0.4, -0.15, -0.03, 0.03, 0.15, 0.4) for y_ in (-1.5, 1.5)] + [(0, 1.5), (0, -1.5)]
        for x0, y0 in starts:
            m.set(x=x0, y=y0); trj = m.run(total=8 if name != "centre" else 6.3)
            X, Y = np.asarray(trj["x"]), np.asarray(trj["y"])
            ok = (np.abs(X) < 1.6) & (np.abs(Y) < 1.6)
            axp.plot(np.where(ok, X, np.nan), np.where(ok, Y, np.nan), color=K.ACC, lw=1.1)
        axp.plot(0, 0, "o", ms=6, color=K.ACC2)
        axp.set_xlim(-1.5, 1.5); axp.set_ylim(-1.5, 1.5); axp.set_aspect("equal"); axp.set_xticks([]); axp.set_yticks([])
        axp.set_title(name, fontsize=11)
    fig.tight_layout()
    K.save(fig, "ch00_tracedet", wide=True)


def bifurcations():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0))
    r = np.linspace(-1, 1, 400)
    ax = axs[0]
    rn = r[r <= 0]
    ax.plot(rn, -np.sqrt(-rn), color=K.ACC2, lw=2.2, label="stable")
    ax.plot(rn, np.sqrt(-rn), "--", color=K.ACC2, lw=1.6, label="unstable")
    ax.set_xlabel("$r$"); ax.set_ylabel("fixed points $x^*$"); ax.set_title("saddle-node: $\\dot x = r + x^2$"); ax.legend(fontsize=9)
    ax = axs[1]
    ax.plot(r, 0 * r, color=K.ACC2, lw=2.2); ax.plot(r[r > 0], 0 * r[r > 0], "--", color="white", lw=1.6)
    ax.plot(r[r > 0], np.sqrt(r[r > 0]), color=K.ACC2, lw=2.2); ax.plot(r[r > 0], -np.sqrt(r[r > 0]), color=K.ACC2, lw=2.2)
    ax.set_xlabel("$r$"); ax.set_ylabel("$x^*$"); ax.set_title("pitchfork: $\\dot x = rx - x^3$")
    ax = axs[2]
    m = W.load_text(HOPF)
    mus = np.linspace(-0.4, 0.4, 17)
    amp = []
    for mu in mus:
        m.set(mu=mu, x=0.6, y=0); tr = m.run(total=400)
        X = np.asarray(tr["x"]); amp.append(np.abs(X[len(X) // 2:]).max())
    ax.plot(mus, amp, "o", ms=6, color=K.ACC, label="XPPAUT: late amplitude")
    mm = np.linspace(0, 0.4, 100)
    ax.plot(mm, np.sqrt(mm), color=K.ACC2, lw=2, label="$\\sqrt{\\mu}$")
    ax.plot([-0.4, 0], [0, 0], color=K.INK, lw=1.6)
    ax.set_xlabel("$\\mu$"); ax.set_ylabel("oscillation amplitude"); ax.set_title("Hopf: a limit cycle grows like $\\sqrt{\\mu}$")
    ax.legend(fontsize=9)
    fig.tight_layout()
    K.save(fig, "ch00_bifurcations", wide=True)


def noise():
    m = W.load_text(WELL)
    tr = m.run(total=4000)
    t, x = np.asarray(tr.t), np.asarray(tr["x"])
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 3.8), gridspec_kw={"width_ratios": [2, 1]})
    axs[0].plot(t, x, color=K.ACC2, lw=0.4)
    axs[0].set_xlabel("$t$"); axs[0].set_ylabel("$x$"); axs[0].set_title("$\\dot x = x - x^3 + \\sqrt{D}\\,\\xi(t)$, $D = 0.25$: hops between the wells")
    xs = np.linspace(-2, 2, 300)
    V = xs ** 4 / 4 - xs ** 2 / 2
    p = np.exp(-2 * V / 0.25); p /= np.trapezoid(p, xs)
    axs[1].hist(x, bins=60, density=True, color=K.ACC, alpha=0.5, orientation="horizontal", label="XPPAUT, 4000 time units")
    axs[1].plot(p, xs, color=K.INK, lw=2, label="$\\propto e^{-2V(x)/D}$")
    axs[1].set_ylim(-2, 2); axs[1].set_xlabel("density"); axs[1].set_title("the stationary density"); axs[1].legend(fontsize=8)
    fig.tight_layout()
    K.save(fig, "ch00_noise", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["phaseline", "tracedet", "bifurcations", "noise"]
    for w in which:
        globals()[w]()
