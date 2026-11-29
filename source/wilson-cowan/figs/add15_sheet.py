"""Addition (item 15) for Chapter 9: bumps, fronts and waves on a sheet.

Amari's field (9.1), tau = 1, on a periodic square, FFT convolution (flat sheet; every pattern is kept well away from
the edges of the box, so the torus is the honest and simplest choice - FEniCSx would add nothing here).
Kernels:
  * fronts, pulses, spirals: the 2-D Helmholtz kernel w(r) = K_0(r)/(2 pi), w^(k) = 1/(1 + k^2). Its marginal along a
    line is the chapter's exp(-|x|)/2, so a planar front must move at exactly c = (1 - 2 theta)/(2 theta) (9.3).
  * bump: the 2-D Mexican hat of ch10_figs.py, w(r) = (A e^{-r^2} - (C/3) e^{-r^2/9})/sqrt(pi), whose line marginal is the
    chapter's A e^{-x^2} - C e^{-x^2/9} (A = 1.5, C = 0.6).
Checks:
  * planar front speed against (9.3);
  * critical nucleus of a disc: the input at the edge of an active disc of radius R is R I_1(R) K_0(R) (Helmholtz
    potential of a uniform disc), and a disc grows only if this exceeds theta;
  * expanding circular front speed against a quasi-steady edge condition, approaching c as 1/R -> 0;
  * radius of the radial bump from the 2-D Amari condition (edge input = theta, by quadrature).
Run:  flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add15_sheet.py [fronts bump waves]"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import i1e, k0e, k0
import scipy.fft as sfft
import figkit as K

A_MH, C_MH = 1.5, 0.6
PLOT = os.environ.get("NOFIG") is None     # NOFIG=1: compute and save the data only (no figkit manifest, no lock needed)


def grid(n, L):
    dx = L / n
    x = (np.arange(n) - n // 2) * dx
    ks = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    X, Y = np.meshgrid(x, x, indexing="ij")
    return x, X, Y, KX ** 2 + KY ** 2


def conv(F, What):
    return np.real(sfft.ifft2(sfft.fft2(F, workers=-1) * What, workers=-1))


def logistic(u, b, th):
    return 0.5 * (1 + np.tanh(0.5 * b * (u - th)))         # = 1/(1 + exp(-b (u - th))), overflow-safe


# ------------------------------------------------------------------------------------------------- theory
def disc_edge_input(R):
    """Input at the rim of an active disc of radius R for w^ = 1/(1 + k^2): R I_1(R) K_0(R) (-> 1/2 as R -> infinity)."""
    return R * i1e(R) * k0e(R)


def disc_input(Rp, r):
    """Input at radius r >= Rp from an active disc of radius Rp: Rp I_1(Rp) K_0(r)."""
    return Rp * i1e(Rp) * k0e(r) * np.exp(Rp - r)


def c_quasi(R, th):
    """Speed of an expanding circular front of radius R if it had always moved at that speed:
    th = int_0^{R/c} e^{-s} [input at R from the disc of radius R - c s] ds  (Heaviside firing, tau = 1)."""
    def g(c):
        val = quad(lambda s_: np.exp(-s_) * disc_input(R - c * s_, R), 0, min(R / c, 60.0), limit=200)[0]
        return val - th
    try:
        return brentq(g, 1e-3, 20)
    except ValueError:
        return np.nan


def w2_mh(r):
    return (A_MH * np.exp(-r ** 2) - C_MH / 3 * np.exp(-r ** 2 / 9)) / np.sqrt(np.pi)


def bump_edge_input(R):
    """2-D Amari condition: input at a rim point of an active disc of radius R, by quadrature in polar coordinates
    centred on the rim point: int over the disc of w(|y - x0|) dy = int_0^{2R} w(rho) rho * (angle of the chord) d rho."""
    def ang(rho):                       # angular measure of the circle of radius rho about the rim point inside the disc
        c = rho / (2 * R)
        return 2 * np.arccos(np.clip(c, -1, 1))
    return quad(lambda rho: w2_mh(rho) * rho * ang(rho), 0, 2 * R, limit=200)[0]


# ------------------------------------------------------------------------------------------------- fronts
def run_amari(u0, What, b, th, T, dt, rec=None, rec_every=None):
    u = u0.copy()
    snaps = []
    areas = []
    n = int(round(T / dt))
    for i in range(n):
        u = u + dt * (-u + conv(logistic(u, b, th), What))
        if rec_every and (i + 1) % rec_every == 0:
            areas.append((u > th).sum())
            if rec is not None and round((i + 1) * dt, 6) in rec:
                snaps.append(u.copy())
    return u, np.array(areas), snaps


def fronts():
    th, b, dt = 0.3, 200.0, 0.02
    c_th = (1 - 2 * th) / (2 * th)
    L, n = 80.0, 400
    x, X, Y, k2 = grid(n, L)
    dx = L / n
    W = 1 / (1 + k2)
    # (i) planar front: a strip switched on; follow its right edge
    u0 = np.where(np.abs(X) < 4, 1.0, 0.0)
    u = u0.copy(); pos = []; ts = []
    for i in range(int(30 / dt)):
        u = u + dt * (-u + conv(logistic(u, b, th), W))
        if (i + 1) % 25 == 0:
            row = u[:, n // 2]
            on = np.where(row > th)[0]
            j = on.max()                              # right edge, with linear interpolation across threshold
            xe = x[j] + dx * (row[j] - th) / (row[j] - row[j + 1])
            pos.append(xe); ts.append((i + 1) * dt)
    pos, ts = np.array(pos), np.array(ts)
    sel = ts > 8
    c_planar = np.polyfit(ts[sel], pos[sel], 1)[0]
    print(f"planar front: c = {c_planar:.4f}, theory (9.3) {c_th:.4f}, rel. error {abs(c_planar / c_th - 1):.1e}")
    # (ii) critical nucleus: R I1(R) K0(R) = theta
    Rc = brentq(lambda R: disc_edge_input(R) - th, 0.05, 50)
    fates = {}
    for R0 in (0.85 * Rc, 1.15 * Rc):
        u0 = np.where(np.hypot(X, Y) < R0, 1.0, 0.0)
        u, ar, _ = run_amari(u0, W, b, th, 15.0, dt, rec_every=50)
        fates[R0] = np.sqrt(ar * dx * dx / np.pi)
        print(f"disc R0 = {R0:.3f} ({R0 / Rc:.2f} R_c): final radius {fates[R0][-1]:.2f}")
    # (iii) expanding circular front from a disc of radius 1.3 R_c
    R0 = 1.3 * Rc
    u0 = np.where(np.hypot(X, Y) < R0, 1.0, 0.0)
    recs = (4.0, 12.0, 20.0, 28.0)
    u, ar, snaps = run_amari(u0, W, b, th, 30.0, dt, rec=recs, rec_every=25)
    tR = np.arange(1, len(ar) + 1) * 25 * dt
    Rt = np.sqrt(ar * dx * dx / np.pi)
    cR = np.gradient(Rt, tR)
    Rq = np.linspace(1.6 * Rc, 30, 40)
    cq = np.array([c_quasi(R, th) for R in Rq])
    sel = (Rt > 3) & (Rt < 30)
    print("circular front: R, measured c, quasi-steady c:")
    for Rv in (3, 5, 10, 20, 28):
        j = np.argmin(np.abs(Rt - Rv))
        print(f"   R = {Rt[j]:.2f}: c = {cR[j]:.3f}, quasi-steady {c_quasi(Rt[j], th):.3f}, planar {c_th:.3f}")
    # extrapolation in 1/R
    p = np.polyfit(1 / Rt[sel], cR[sel], 1)
    print(f"linear fit c(R) = {p[1]:.4f} - {-p[0]:.3f}/R; intercept vs planar {c_th:.4f}; critical nucleus R_c = {Rc:.3f}")
    K.savedata("ch09_sheetfront", ts=ts, pos=pos, c_planar=c_planar, Rc=Rc, tR=tR, Rt=Rt, cR=cR, Rq=Rq, cq=cq,
               snaps=np.array(snaps)[:, ::2, ::2], x=x[::2], fit=p, recs=np.array(recs), th=th, dt=dt,
               fate_lo=fates[0.85 * Rc], fate_hi=fates[1.15 * Rc])
    if PLOT:
        plot_fronts()


def plot_fronts():
    d = K.loaddata("ch09_sheetfront")
    x, snaps, recs, th, dt, Rc = d["x"], d["snaps"], d["recs"], float(d["th"]), float(d["dt"]), float(d["Rc"])
    Rt, cR, Rq, cq, c_planar = d["Rt"], d["cR"], d["Rq"], d["cq"], float(d["c_planar"])
    c_th = (1 - 2 * th) / (2 * th)
    dx = x[1] - x[0]
    fates = {0.85 * Rc: d["fate_lo"], 1.15 * Rc: d["fate_hi"]}
    sel = (Rt > 3) & (Rt < 30)
    fig = plt.figure(figsize=(13.6, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.05])
    ax = fig.add_subplot(gs[0])
    cols = [K.ACC2, K.ORANGE, K.BLUE, K.ACC]
    Xs, Ys = np.meshgrid(x, x, indexing="ij")
    for s_, t_, c_ in zip(snaps, recs, cols):
        ax.contour(Xs, Ys, s_, levels=[th], colors=[c_], linewidths=1.8)
        rr_ = np.sqrt((s_ > th).sum() * dx * dx / np.pi)
        ax.text(rr_ * 0.71 + 0.4, rr_ * 0.71 + 0.4, f"$t = {t_:g}$", color=c_, ha="left", va="bottom", fontsize=9.5)
    ax.set_aspect("equal"); ax.set_xlim(-16, 16); ax.set_ylim(-16, 16)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_title("an expanding circular front ($\\theta = 0.3$)")
    ax = fig.add_subplot(gs[1])
    tt = np.linspace(0, 15, 100)
    for R0, c_, lab in [(0.85 * Rc, K.GREY, "starts at $0.85\\,R_c$: dies"), (1.15 * Rc, K.ACC2, "starts at $1.15\\,R_c$: grows")]:
        ax.plot(np.arange(1, len(fates[R0]) + 1) * 50 * dt, fates[R0], color=c_, lw=2.2, label=lab)
    ax.axhline(Rc, color=K.ORANGE, ls="--", lw=1.3, label=f"critical radius $R_c = {Rc:.2f}$")
    ax.set_xlabel("time"); ax.set_ylabel("radius of the active disc"); ax.set_ylim(0, 5.5)
    ax.set_title("a disc must exceed $R_c$: $R_c I_1(R_c) K_0(R_c) = \\theta$"); ax.legend(fontsize=9, loc="upper left")
    ax = fig.add_subplot(gs[2])
    ax.plot(1 / Rt[sel], cR[sel], "o", ms=3.5, color=K.ACC2, label="simulation, $dR/dt$")
    ok = np.isfinite(cq)
    ax.plot(1 / Rq[ok], cq[ok], "-", color=K.INK, lw=1.6, label="quasi-steady edge condition")
    ax.plot(0, c_planar, "s", ms=8, color=K.ACC, mec="k", label=f"planar front: {c_planar:.3f}")
    ax.axhline(c_th, color=K.ORANGE, ls="--", lw=1.2, label=f"(9.3): $c = {c_th:.3f}$")
    ax.set_xlabel("curvature $1/R$"); ax.set_ylabel("front speed"); ax.set_xlim(-0.01, 0.36); ax.set_ylim(0, 0.8)
    ax.set_title("curved fronts are slower; $c \\to (1 - 2\\theta)/2\\theta$"); ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    K.save(fig, "ch09_sheetfront", wide=True)


def front_convergence():
    """The planar front is independent of y, so its speed on the sheet is the same computation as on a line: refine
    the grid and the time step and watch the speed converge to (9.3)."""
    th, b, L = 0.3, 200.0, 80.0
    for dx, dt in [(0.2, 0.02), (0.1, 0.01), (0.05, 0.005)]:
        n = int(L / dx); x = (np.arange(n) - n // 2) * dx
        W = 1 / (1 + (2 * np.pi * np.fft.fftfreq(n, dx)) ** 2)
        u = np.where(np.abs(x) < 4, 1.0, 0.0); P, T = [], []
        for i in range(int(30 / dt)):
            u = u + dt * (-u + np.real(np.fft.ifft(np.fft.fft(logistic(u, b, th)) * W)))
            if (i + 1) % int(round(0.5 / dt)) == 0:
                j = np.where(u > th)[0].max(); P.append(x[j] + dx * (u[j] - th) / (u[j] - u[j + 1])); T.append((i + 1) * dt)
        P, T = np.array(P), np.array(T)
        print(f"planar front, dx = {dx}, dt = {dt}: c = {np.polyfit(T[T > 8], P[T > 8], 1)[0]:.4f} (theory {(1 - 2 * th) / (2 * th):.4f})")


# ------------------------------------------------------------------------------------------------- bump
def bump():
    th, b, dt = 0.3, 50.0, 0.05
    Rr = np.linspace(0.05, 6, 300)
    Wr = np.array([bump_edge_input(R) for R in Rr])
    sgn = np.where(np.diff(np.sign(Wr - th)) != 0)[0]
    roots = [brentq(lambda R: bump_edge_input(R) - th, Rr[i], Rr[i + 1]) for i in sgn]
    print("2-D Amari condition: radii", np.round(roots, 3), "(1-D widths for comparison 0.x and 1.94 from ch09)")
    L, n = 32.0, 256
    x, X, Y, k2 = grid(n, L)
    dx = L / n
    w = w2_mh(np.hypot(X, Y)) * dx * dx
    W = sfft.fft2(np.fft.ifftshift(w))
    R = np.hypot(X, Y)
    res = {}
    for s_amp in (0.15, 1.0):
        u = np.zeros((n, n)); rad = []
        for i in range(int(40 / dt)):
            stim = s_amp * np.exp(-R ** 2) if i * dt < 5 else 0.0
            u = u + dt * (-u + conv(logistic(u, b, th), W) + stim)
            if (i + 1) % 10 == 0:
                rad.append(np.sqrt((u > th).sum() * dx * dx / np.pi))
        res[s_amp] = (u, np.array(rad))
        print(f"stimulus {s_amp}: final active radius {rad[-1]:.3f}; theory (stable root) {roots[-1]:.3f}")
    u = res[1.0][0]
    # roundness: radius of the threshold contour against angle
    ang = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    rr = np.linspace(0, 6, 600)
    from scipy.ndimage import map_coordinates
    radii = []
    for a in ang:
        px = (rr * np.cos(a) - x[0]) / dx; py = (rr * np.sin(a) - x[0]) / dx
        prof = map_coordinates(u, [px, py], order=1)
        j = np.where(prof < th)[0][0]
        radii.append(rr[j - 1] + (rr[j] - rr[j - 1]) * (prof[j - 1] - th) / (prof[j - 1] - prof[j]))
    radii = np.array(radii)
    print(f"bump contour radius: mean {radii.mean():.3f}, spread (max - min) {radii.max() - radii.min():.3f}")
    tt = np.arange(1, len(res[1.0][1]) + 1) * 10 * dt
    K.savedata("ch09_sheetbump", Rr=Rr, Wr=Wr, roots=np.array(roots), x=x, u=u, t=tt, rad_strong=res[1.0][1],
               rad_weak=res[0.15][1], contour_r=radii, th=th)
    if PLOT:
        plot_bump()


def plot_bump():
    d = K.loaddata("ch09_sheetbump")
    Rr, Wr, roots, x, u, tt, th = d["Rr"], d["Wr"], list(d["roots"]), d["x"], d["u"], d["t"], float(d["th"])
    res = {1.0: (None, d["rad_strong"]), 0.15: (None, d["rad_weak"])}
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.2), gridspec_kw={"width_ratios": [1.05, 0.95, 1.0]})
    ax = axs[0]
    ax.plot(Rr, Wr, color=K.INK, lw=2.2, label="input at the rim of a disc of radius $R$")
    ax.axhline(th, color=K.ORANGE, ls="--", lw=1.4, label=f"threshold $\\theta = {th}$")
    for r_, c_, lab, txy in zip(roots, [K.GREY, K.ACC2], ["unstable", "stable bump"], [(1.25, 0.1), (3.0, 0.33)]):
        ax.plot(r_, th, "o", ms=9, mfc="white" if c_ == K.GREY else c_, mec=K.INK, zorder=5)
        ax.annotate(f"{lab}\n$R = {r_:.2f}$", (r_, th), txy, fontsize=9.5, color=c_,
                    arrowprops=dict(arrowstyle="-", color=c_))
    ax.axhline(0, color=K.GREY, lw=0.8)
    ax.set_xlabel("disc radius $R$"); ax.set_ylabel("input at the rim"); ax.set_xlim(0, 6)
    ax.set_title("Amari's condition on a sheet"); ax.legend(fontsize=8.5, loc="upper right")
    ax = axs[1]
    im = ax.imshow(u.T, origin="lower", extent=[x[0], x[-1], x[0], x[-1]], cmap="magma", vmin=-0.3, vmax=0.8)
    ax.contour(x, x, u.T, levels=[th], colors=[K.ORANGE], linewidths=1.2)
    tq = np.linspace(0, 2 * np.pi, 200)
    ax.plot(roots[-1] * np.cos(tq), roots[-1] * np.sin(tq), ":", color="w", lw=1.4)
    ax.set_xlim(-6, 6); ax.set_ylim(-6, 6); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
    ax.set_title("the bump at $t = 40$ (dotted: theory)")
    plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="$u$")
    ax = axs[2]
    ax.plot(tt, res[1.0][1], color=K.ACC2, lw=2.2, label="strong stimulus")
    ax.plot(tt, res[0.15][1], color=K.GREY, lw=2.2, label="weak stimulus")
    ax.axhline(roots[-1], color=K.INK, ls="--", lw=1.2, label=f"theory $R = {roots[-1]:.2f}$")
    ax.axvline(5, color=K.ORANGE, ls=":", lw=1.2)
    ax.set_xlabel("time"); ax.set_ylabel("radius of the active region"); ax.set_ylim(0, 3)
    ax.set_title("a round bump outlives its stimulus"); ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    K.save(fig, "ch09_sheetbump", wide=True)


# ------------------------------------------------------------------------------------------------- waves
def neumann_grid(n, L):
    """Cell-centred grid on [0, L]^2 with no-flux edges: the Helmholtz kernel (1 - Lap)^{-1} is diagonal in the DCT-II
    basis, so the convolution is a cosine transform (a slice of tissue with reflecting edges)."""
    dx = L / n
    x = (np.arange(n) + 0.5) * dx
    km = np.pi * np.arange(n) / L
    KX, KY = np.meshgrid(km, km, indexing="ij")
    X, Y = np.meshgrid(x, x, indexing="ij")
    return x, X, Y, 1 / (1 + KX ** 2 + KY ** 2)


def conv_n(F, What):
    return sfft.idctn(sfft.dctn(F, type=2, norm="ortho", workers=-1) * What, type=2, norm="ortho", workers=-1)


WAVE = dict(th=0.2, b=100.0, eps=0.03, bet=5.0)      # ch09_figs.py pulse(): theta, steepness, epsilon, beta


def run_adapt(L, n, T, dt, u0, v0, stim=None, cut=None, rec_every=None, probes=()):
    """(9.4) on a no-flux square. stim(t) -> array or None; cut = (t_cut, mask): erase u and v on the mask once."""
    p = WAVE
    x, X, Y, W = neumann_grid(n, L)
    u, v = u0(X, Y), v0(X, Y)
    snaps, ts, pr = [], [], []
    for i in range(int(round(T / dt))):
        t = i * dt
        inp = conv_n(logistic(u, p["b"], p["th"]), W)
        if stim is not None:
            s_ = stim(t, X, Y)
            if s_ is not None:
                inp = inp + s_
        u, v = u + dt * (-u + inp - v), v + dt * p["eps"] * (p["bet"] * u - v)
        if cut is not None and abs(t + dt - cut[0]) < dt / 2:
            msk = cut[1](X, Y); u[msk] = 0.0; v[msk] = 0.0
        if probes:
            pr.append([u[a, b_] for a, b_ in probes])
        if rec_every and (i + 1) % rec_every == 0:
            snaps.append(u.astype(np.float32)); ts.append(t + dt)
    return x, np.array(ts), np.array(snaps), np.array(pr)


def waves():
    """Target waves from a pacemaker and a spiral from a broken pulse, (9.4) with the ch09 pulse parameters."""
    th = WAVE["th"]
    L, n, dt = 120.0, 400, 0.05
    dx = L / n
    zero = lambda X, Y: np.zeros_like(X)
    # (i) a solitary planar pulse launched from the left wall: speed (compare the 1-D pulse of ch09)
    x, ts, sn, pr = run_adapt(L, n, 60.0, dt, lambda X, Y: np.where(X < 4, 1.0, 0.0), zero, rec_every=20,
                              probes=[(int(n * f), n // 2) for f in (0.3, 0.6)])
    tt = np.arange(len(pr)) * dt + dt
    ta = [tt[np.where(pr[:, j] > th)[0][0]] for j in range(2)]
    c_pulse = (x[int(n * 0.6)] - x[int(n * 0.3)]) / (ta[1] - ta[0])
    print(f"solitary pulse speed {c_pulse:.3f}; front-only value (9.3) at theta = {th}: {(1 - 2 * th) / (2 * th):.3f}")
    # (ii) target waves: a pacemaker disc (radius 2) pulsed for 1 time unit every P
    P = 35.0
    stim = lambda t, X, Y: np.where(np.hypot(X - L / 2, Y - L / 2) < 2.0, 1.0, 0.0) if (t % P) < 1.0 else None
    x, tt1, sn1, _ = run_adapt(L, n, 200.0, dt, zero, zero, stim=stim, rec_every=40)
    # (iii) a spiral: a planar pulse from the left wall, its upper half erased at t_cut, leaving a free end at the centre
    tcut = 40.0
    cutmask = lambda X, Y: Y > L / 2
    probe = (int(0.8 * n), int(0.2 * n))
    x, tt2, sn2, pr2 = run_adapt(L, n, 400.0, dt, lambda X, Y: np.where(X < 4, 1.0, 0.0), zero,
                                 cut=(tcut, cutmask), rec_every=40, probes=[probe])
    tp = np.arange(len(pr2)) * dt + dt
    up = pr2[:, 0] > th
    onsets = tp[1:][up[1:] & ~up[:-1]]
    per = np.diff(onsets)
    print(f"spiral: activations at the probe at t = {np.round(onsets, 1)}; periods {np.round(per, 1)}")
    K.savedata("ch09_sheetwaves", x=x, t_target=tt1, target=sn1[:, ::2, ::2], t_spiral=tt2, spiral=sn2[:, ::2, ::2],
               c_pulse=c_pulse, onsets=onsets, P=P, tcut=tcut, L=L)
    if PLOT:
        plot_waves()


def plot_waves():
    d = K.loaddata("ch09_sheetwaves")
    tt1, sn1, tt2, sn2, tcut, L = d["t_target"], d["target"], d["t_spiral"], d["spiral"], float(d["tcut"]), float(d["L"])
    fig, axs = plt.subplots(2, 4, figsize=(13.6, 7.2))
    ext = [0, L, 0, L]
    for j, tq in enumerate((30.0, 80.0, 130.0, 200.0)):
        ax = axs[0, j]
        k = np.argmin(np.abs(tt1 - tq))
        im = ax.imshow(sn1[k].T, origin="lower", extent=ext, cmap="magma", vmin=-0.1, vmax=1.0)
        ax.set_title(f"pacemaker, $t = {tt1[k]:.0f}$", fontsize=11); ax.set_xticks([]); ax.set_yticks([])
    for j, tq in enumerate((tcut, 120.0, 250.0, 400.0)):
        ax = axs[1, j]
        k = np.argmin(np.abs(tt2 - tq))
        ax.imshow(sn2[k].T, origin="lower", extent=ext, cmap="magma", vmin=-0.1, vmax=1.0)
        ax.set_title(("broken pulse" if j == 0 else "spiral") + f", $t = {tt2[k]:.0f}$", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
    axs[1, 0].plot([0, L], [L / 2, L / 2], "--", color="w", lw=1)
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="activity $u$")
    K.save(fig, "ch09_sheetwaves", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["fronts", "bump", "waves"]
    for w in which:
        globals()[w]()
