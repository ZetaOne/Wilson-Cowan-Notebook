"""Addition (item 7, Book 2): escape from rest to the active state in Wilson and Cowan's three-steady-state E–I pair
(Figure 4 parameters of Chapter 6) with additive noise, for Chapter 15 (figure ch15_exitmap).

Langevin (Ito, noise variance D per unit time, as in (15.3)):  dE = F_E dt + sqrt(D) dW_E,  dI = F_I dt + sqrt(D) dW_I,
  F_E = -E + (k_E - E) S_E(c1 E - c2 I),  F_I = -I + (k_I - I) S_I(c3 E - c4 I)   (r = 1, P = Q = 0, tau = 1).
Mean exit time T: backward-Kolmogorov PDE  F . grad T + (D/2) Laplacian T = -1  on the box [-0.15, 0.62] x [-0.15, 0.45]
with a disc of radius 0.04 around the active state removed (T = 0 on its edge, absorbing) and reflecting box edges.
Quasi-potential: Phi = -D log p from the stationary Fokker–Planck density on the full box (no absorption).
FEM: P1, gmsh mesh refined at rest and saddle, flux-corrected matrix (scripts/simmcp/additions/fpfem.py), T >= 0.
Check: 200 Euler–Maruyama runs from rest per noise level; slope of log T against 1/D against the barrier of Phi.

Needs dolfinx (conda env simmcp):
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add07_wcexit.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve, brentq
import ufl
import figkit as K
import fpfem as P

Q = dict(c1=12, c2=4, c3=13, c4=11, ae=1.2, the=2.8, ai=1, thi=4)       # WC_HYST in wc_lib.py (their Figure 4)
KE = 1 - 1 / (1 + np.exp(Q["ae"] * Q["the"])); KI = 1 - 1 / (1 + np.exp(Q["ai"] * Q["thi"]))
BOX = (-0.15, 0.62, -0.15, 0.45)
RAB = 0.04
DS = [0.0015, 0.002, 0.003, 0.004]
DFIG = 0.002


def Sn(x, a, th):
    return 1 / (1 + np.exp(-a * (x - th))) - 1 / (1 + np.exp(a * th))


def Su(x, a, th):
    return 1 / (1 + ufl.exp(-a * (x - th))) - 1 / (1 + np.exp(a * th))


def Fn(E, I):
    return [-E + (KE - E) * Sn(Q["c1"] * E - Q["c2"] * I, Q["ae"], Q["the"]),
            -I + (KI - I) * Sn(Q["c3"] * E - Q["c4"] * I, Q["ai"], Q["thi"])]


def drift(X):
    return [-X[0] + (KE - X[0]) * Su(Q["c1"] * X[0] - Q["c2"] * X[1], Q["ae"], Q["the"]),
            -X[1] + (KI - X[1]) * Su(Q["c3"] * X[0] - Q["c4"] * X[1], Q["ai"], Q["thi"])]


REST = np.zeros(2)
SAD = fsolve(lambda z: Fn(*z), (0.19, 0.068), xtol=1e-13)
ACT = fsolve(lambda z: Fn(*z), (0.44, 0.226), xtol=1e-13)


def mesh(holes=True):
    return P.rect_mesh(BOX, 0.006, spots=[(0, 0, 0.002, 0.05, 0.2), (SAD[0], SAD[1], 0.002, 0.05, 0.2)],
                       holes=[(ACT[0], ACT[1], RAB)] if holes else ())[0]


def exit_map(D, msh):
    fp = P.FP(msh, drift, lambda X: [[D / 2, 0], [0, D / 2]])
    r = np.hypot(fp.xy[:, 0] - ACT[0], fp.xy[:, 1] - ACT[1])
    T = fp.exit_time(np.where(r < RAB + 1e-6)[0])
    at = lambda x: float(fp.on_grid(T, np.array([x[0]]), np.array([x[1]]))[0][0, 0])
    return fp, T, at(REST), at(SAD)


def rk4(x0, T, dt=0.005, sign=1):
    X = [np.array(x0, float)]
    f = lambda x: sign * np.array(Fn(*x))
    for _ in range(int(T / dt)):
        x = X[-1]
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        X.append(x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(X)


def langevin(D, n=200, dt=0.005, seed=3, W=6000, tmax=3e4):
    """Exit times from rest into the disc around the active state, and each run's escape segment: the part of the
    last W steps after the path last left a 0.03-disc around rest."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 2)); s = np.sqrt(D * dt)
    buf = np.zeros((W, n, 2)); texit = np.full(n, np.nan); segs = [None] * n
    alive = np.ones(n, bool); t, k = 0.0, 0
    while alive.any() and t < tmax:
        F = np.array(Fn(x[:, 0], x[:, 1])).T
        x = x + F * dt + s * rng.standard_normal((n, 2)) * alive[:, None]
        x = np.where(alive[:, None], x, buf[(k - 1) % W])
        buf[k % W] = x; k += 1; t += dt
        hit = alive & (np.hypot(x[:, 0] - ACT[0], x[:, 1] - ACT[1]) < RAB)
        for i in np.where(hit)[0]:
            texit[i] = t; alive[i] = False
            seg = np.roll(buf[:, i], -(k % W), axis=0)[-min(k, W):]
            near = np.where(np.hypot(seg[:, 0], seg[:, 1]) < 0.03)[0]
            segs[i] = seg[near[-1]:] if len(near) else seg
    return texit, [g for g in segs if g is not None]


def nullclines(E):
    def Sinv(y, a, th):
        z = y + 1 / (1 + np.exp(a * th))
        with np.errstate(divide="ignore", invalid="ignore"):
            return th - np.log(1 / z - 1) / a
    nE = (Q["c1"] * E - Sinv(E / (KE - E), Q["ae"], Q["the"])) / Q["c2"]
    nI = np.full_like(E, np.nan)
    for k, e in enumerate(E):
        g = lambda I: (KI - I) * Sn(Q["c3"] * e - Q["c4"] * I, Q["ai"], Q["thi"]) - I
        try:
            nI[k] = brentq(g, -0.2, 0.5)
        except ValueError:
            pass
    return nE, nI


def main():
    print(f"fixed points: rest (0, 0), saddle ({SAD[0]:.4f}, {SAD[1]:.4f}), active ({ACT[0]:.4f}, {ACT[1]:.4f})")
    Js = P.jacobian(Fn, SAD); ev, V = np.linalg.eig(Js)
    print(f"eigenvalues: rest {np.linalg.eigvals(P.jacobian(Fn, REST)).round(4)}, saddle {ev.round(4)}")
    msh = mesh()
    rows, out = [], {}
    for D in DS:
        fp, T, Tr, Ts = exit_map(D, msh)
        te, segs = langevin(D, n=200)
        ok = np.isfinite(te)
        Tl, se = te[ok].mean(), te[ok].std() / np.sqrt(ok.sum())
        rows.append((D, Tr, Ts, Tl, se))
        print(f"D = {D}: {len(T)} dofs; FEM T(rest) {Tr:.1f}, T(saddle) {Ts:.1f} (ratio {Ts / Tr:.2f}); "
              f"Langevin {Tl:.1f} ± {se:.1f} ({ok.sum()} runs); min T {T.min():.1e}")
        if D == DFIG:
            fpF, TF, segsF = fp, T, segs
    tab = np.array(rows); out["table"] = tab
    slope = np.polyfit(1 / tab[:2, 0], np.log(tab[:2, 1]), 1)[0]
    # stationary density on the full box: quasi-potential
    fq = P.FP(mesh(holes=False), drift, lambda X: [[DFIG / 2, 0], [0, DFIG / 2]])
    p = fq.stationary()
    print(f"stationary FP: mass {fq.m @ p:.10f}, min p / max p {p.min() / p.max():.1e}, flux-correction share {P.afc_weight(fq):.1e}")
    pos = np.maximum(p, 1e-300)
    phi_at = lambda x: -DFIG * np.log(float(fq.on_grid(pos, np.array([x[0]]), np.array([x[1]]))[0][0, 0]))
    dPhi = phi_at(SAD) - phi_at(REST)
    print(f"quasi-potential barrier Phi(saddle) - Phi(rest) = {dPhi:.4f} at D = {DFIG};  slope of log T vs 1/D "
          f"(two smallest D) = {slope:.4f}")
    out["dPhi"] = dPhi; out["slope"] = slope

    # ---------------------------------------------------------------- figure
    xs = np.linspace(BOX[0], BOX[1], 309); ys = np.linspace(BOX[2], BOX[3], 241)
    E = np.linspace(0.0005, 0.6, 500)
    nE, nI = nullclines(E)
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 9.2))

    def deco(ax, disc=True):
        ax.plot(E, nE, color=K.NULL_X, lw=1.4); ax.plot(E, nI, color=K.NULL_Y, lw=1.4)
        ax.plot(*REST, "o", color="white", mec=K.INK, ms=7); ax.plot(*SAD, "o", color="white", mec=K.INK, ms=7, mfc="none", mew=1.6)
        ax.plot(*ACT, "o", color=K.INK, ms=6)
        if disc:
            ax.add_patch(plt.Circle(ACT, RAB, fc="none", ec=K.ACC2, lw=2))
        ax.set_xlim(BOX[0], BOX[1]); ax.set_ylim(BOX[2], BOX[3]); ax.set_aspect("equal")
        ax.set_xlabel("$E$"); ax.set_ylabel("$I$")
    ax = axs[0, 0]
    Tg, _, _ = fpF.on_grid(TF, xs, ys)
    im = ax.imshow(Tg, origin="lower", extent=BOX, cmap="viridis")
    deco(ax)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("$T(E, I)$")
    ax.set_title(f"mean time to reach the active state ($D = {DFIG}$)")
    ax.text(ACT[0], ACT[1] + 0.06, "absorbing", color=K.ACC2, ha="center", fontsize=9, bbox=K.BOX)
    ax = axs[0, 1]
    Pg, _, _ = fq.on_grid(pos, xs, ys)
    Phi = -DFIG * np.log(np.maximum(Pg, 1e-300))
    Phi -= np.nanmin(Phi)
    im = ax.imshow(np.minimum(Phi, 0.12), origin="lower", extent=BOX, cmap="magma_r")
    ax.contour(xs, ys, Phi, levels=np.arange(0.01, 0.12, 0.01), colors="white", linewidths=0.5)
    deco(ax, disc=False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("$\\Phi = -D\\log p$")
    ax.set_title("quasi-potential from the stationary density")
    ax = axs[1, 0]
    deco(ax)
    H = np.zeros((len(ys) - 1, len(xs) - 1))
    for g in segsF:
        h, _, _ = np.histogram2d(g[:, 1], g[:, 0], bins=[ys, xs]); H += (h > 0)
    ax.contourf(0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1]), H / len(segsF), levels=[0.05, 0.2, 0.4, 1.01],
                colors=["#f3d9e6", "#e0a3c2", "#c45a8f"], alpha=0.9)
    for g in segsF[:12]:
        ax.plot(g[::4, 0], g[::4, 1], color=K.ACC2, lw=0.4, alpha=0.6)
    u = V[:, np.argmax(ev.real)].real
    u = u if (u @ (REST - SAD)) > 0 else -u
    down = rk4(SAD + 1e-4 * u, 25)                    # deterministic relaxation from the saddle to rest
    up = rk4(SAD - 1e-4 * u, 25)                      # and from the saddle to the active state
    ax.plot(down[:, 0], down[:, 1], "--", color=K.INK, lw=2, label="relaxation saddle $\\to$ rest (reversed: not the escape route)")
    ax.plot(up[:, 0], up[:, 1], color=K.INK, lw=1.2, label="saddle $\\to$ active")
    ax.plot([], [], color="#c45a8f", lw=6, label=f"Langevin escape paths ({len(segsF)} runs)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("escapes do not retrace the relaxation path")
    ax = axs[1, 1]
    inv = 1 / tab[:, 0]
    ax.semilogy(inv, tab[:, 1], "s", color=K.ACC, ms=8, mfc="none", mew=1.6, label="FEM $T$(rest)")
    ax.errorbar(inv, tab[:, 3], yerr=2 * tab[:, 4], fmt="o", ms=4, color=K.ORANGE, label="Langevin (200 runs, ±2 s.e.)")
    ii = np.linspace(inv.min() * 0.95, inv.max() * 1.03, 20)
    ax.semilogy(ii, tab[0, 1] * np.exp(dPhi * (ii - inv[0])), ":", color=K.ACC2, lw=1.4, label=f"slope $\\Delta\\Phi = {dPhi:.3f}$ from (b)")
    ax.set_xlabel("$1/D$"); ax.set_ylabel("mean escape time from rest")
    ax.set_title("Kramers-like law in a non-gradient system")
    ax.legend(fontsize=8.5, loc="upper left")
    out.update(xs=xs, ys=ys, T=Tg.astype(np.float32), Phi=Phi.astype(np.float32), down=down, up=up,
               segs=np.array([g[::10] for g in segsF[:30]], dtype=object))
    K.savedata("ch15_exitmap", **out)
    fig.tight_layout()
    K.save(fig, "ch15_exitmap", wide=True)


if __name__ == "__main__":
    main()
