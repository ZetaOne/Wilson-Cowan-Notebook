"""Addition (item 4) for Chapter 21: the delayed Wilson–Cowan field as a damped-wave PDE, and the same field on a sheet.

Identity (exact, zero history): psi = int K_E(x - y) E(y, t - |x - y|/v) dy with K_E = exp(-|x|/s)/(2 s) satisfies
    [(1 + d_t/gamma)^2 - s^2 d_xx] psi = (1 + d_t/gamma) E,   gamma = v/s,
because the Laplace-Fourier transform of the delayed kernel is (1 + p/gamma)/[(1 + p/gamma)^2 + s^2 k^2].
Written as two first-order equations (q = psi + psi_t/gamma - E):
    psi_t = gamma (-psi + q + E),   q_t = gamma (-q + s^2 Lap psi).
Each Fourier mode of (psi, q) is a damped oscillator; it is advanced exactly over one step (E held fixed), so the
scheme is stable for any wavenumber. Inhibition is local in time: K_I * I = I / (1 + s_I^2 k^2) (a Helmholtz solve).

(1) waves1d:  1-D check of the PDE against stoch_lib.field_1d (explicit delay sums), exact ch21 parameters.
(2) sheet:    the same field on a periodic 2-D sheet (FFT; flat, no boundaries reached in 40 ms - checked by
              doubling the box). Weak and strong 3 ms pulses on a disc of diameter 0.5 mm.
(3) corr2d:   pair correlations of the noisy linear field (21.2) on a sheet: K_0(d/xi), xi = s/sqrt(1 - G).
Run:  flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add04_wave2d.py [waves1d sheet corr2d]"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import k0
import scipy.fft as sfft
import figkit as K

FIELD = dict(tauE=3.0, tauI=1.5, wEE=6.0, wEI=12.0, wIE=12.0, wII=1.0, sE=1.0, sI=0.3, aE=4.0, thE=1.0, aI=4.0, thI=6.0, v=0.3)
T, DT, REC = 40.0, 0.02, 10           # ms; record every 0.2 ms (as ch21_figs.py)
PLOT = os.environ.get("NOFIG") is None     # NOFIG=1: compute and save data only (no figkit manifest, no lock needed)


def fE(u, p):
    return 1 / (1 + np.exp(-p["aE"] * (u - p["thE"]))) - 1 / (1 + np.exp(p["aE"] * p["thE"]))


def fI(u, p):
    return 1 / (1 + np.exp(-p["aI"] * (u - p["thI"]))) - 1 / (1 + np.exp(p["aI"] * p["thI"]))


def wave_propagator(k2, s, gam, dt):
    """Exact one-step map of  psi' = gam(-psi + q + E),  q' = gam(-q - s^2 k^2 psi)  with E constant:
    (psi, q) -> A (psi, q) + B E.  Returns the 2x2 entries of A and the 2 entries of B, arrays over k."""
    a = s * np.sqrt(k2)
    th = gam * dt * a
    e = np.exp(-gam * dt)
    c = np.cos(th)
    sa = np.where(a > 0, np.sin(th) / np.where(a > 0, a, 1.0), gam * dt)   # sin(a gam dt)/a -> gam dt at k = 0
    A11, A12, A21, A22 = e * c, e * sa, -e * a ** 2 * sa, e * c
    # B = M^{-1} (e^{M dt} - I) b with M = gam [[-1, 1], [-a^2, -1]], b = (gam, 0):  M^{-1} = [[-1, -1], [a^2, -1]] / (gam (1 + a^2))
    d1, d2 = A11 - 1, A21                 # (e^{M dt} - I) applied to (1, 0)
    B1 = (-d1 - d2) / (1 + a ** 2)
    B2 = (a ** 2 * d1 - d2) / (1 + a ** 2)
    return A11, A12, A21, A22, B1, B2


def run_field(shape, dx, amp, stim_r=0.25, t1=3.0, Tm=T, dt=DT, rec=REC, p=FIELD, delay=True, keep_I=False):
    """WC field (21.1) on a periodic grid (1-D if shape is (n,), 2-D if (n, n)), excitation through the damped-wave
    field psi_E (delay=True) or instantaneous Helmholtz kernel (delay=False). Stimulus on |x| < stim_r for t < t1,
    to both populations (as ch21: stimI = 1). Euler for E and I (as stoch_lib.field_1d), exact step for psi, q."""
    n = shape[0]
    ks = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    if len(shape) == 1:
        k2 = ks ** 2
        x = (np.arange(n) - n // 2) * dx
        R = np.abs(x)
        fft, ifft = np.fft.fft, np.fft.ifft
    else:
        KX, KY = np.meshgrid(ks, ks, indexing="ij")
        k2 = KX ** 2 + KY ** 2
        x = (np.arange(n) - n // 2) * dx
        X, Y = np.meshgrid(x, x, indexing="ij")
        R = np.hypot(X, Y)
        fft = lambda a: sfft.fft2(a, workers=-1)
        ifft = lambda a: sfft.ifft2(a, workers=-1)
    gam = p["v"] / p["sE"]
    A11, A12, A21, A22, B1, B2 = wave_propagator(k2, p["sE"], gam, dt)
    HE = 1 / (1 + p["sE"] ** 2 * k2)
    HI = 1 / (1 + p["sI"] ** 2 * k2)
    stim = np.where(R < stim_r, amp, 0.0)
    E = np.zeros(shape); I = np.zeros(shape)
    P = np.zeros(shape, complex); Q = np.zeros(shape, complex)
    nsteps = int(round(Tm / dt))
    RE, RI = [], []
    for nstep in range(nsteps):
        t = nstep * dt
        Ef = fft(E)
        if delay:
            psi = np.real(ifft(P))
        else:
            psi = np.real(ifft(Ef * HE))
        kI = np.real(ifft(fft(I) * HI))
        st = stim if t < t1 else 0.0
        inE = p["wEE"] * psi - p["wEI"] * kI + st
        inI = p["wIE"] * psi - p["wII"] * kI + st
        if delay:                          # advance psi, q with E at the old time (as the explicit delay sums do)
            P, Q = A11 * P + A12 * Q + B1 * Ef, A21 * P + A22 * Q + B2 * Ef
        E = E + dt / p["tauE"] * (-E + fE(inE, p))
        I = I + dt / p["tauI"] * (-I + fI(inI, p))
        if nstep % rec == 0:
            RE.append(E.copy())
            if keep_I:
                RI.append(I.copy())
    return x, np.array(RE), (np.array(RI) if keep_I else None)


# ---------------------------------------------------------------------------------------------- 1-D check
def field1d_numba(amp, nx=200, dx=0.05, dt=DT):
    import stoch_lib as S
    p = FIELD
    E, I = S.field_1d(nx, dx, T, dt, p["tauE"], p["tauI"], p["wEE"], p["wEI"], p["wIE"], p["wII"], p["sE"], p["sI"],
                      p["aE"], p["thE"], p["aI"], p["thI"], p["v"], amp, nx * dx / 2, 0.25, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1,
                      int(round(REC * DT / dt)))
    return E


def waves1d():
    """PDE (exact step) against the explicit delay-integral field of ch21 (stoch_lib.field_1d), weak and strong."""
    nx, dx = 200, 0.05
    out = {}
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    res = {}
    for amp in (3.0, 15.0):
        En = field1d_numba(amp)                                     # (time, space); stimulus centre at index nx//2
        x, Ep, _ = run_field((nx,), dx, amp)                        # space index nx//2 at x = 0
        En = En[:Ep.shape[0]]
        errs = [np.abs(En - Ep).max() / En.max()]
        # discretisation error: halve the time step in both codes (first order: the difference halves)
        for f in (2, 4):
            En2 = field1d_numba(amp, dt=DT / f)[:Ep.shape[0]]       # both grids have x = 0 at index nx//2
            _, Ep2, _ = run_field((nx,), dx, amp, dt=DT / f, rec=f * REC)
            errs.append(np.abs(En2 - Ep2).max() / En2.max())
        _, Ei, _ = run_field((nx,), dx, amp, delay=False)           # the same field without conduction delays
        errnd = np.abs(En - Ei).max() / En.max()
        res[amp] = dict(x=x, En=En, Ep=Ep)
        print(f"amp {amp}: max|E_delay - E_PDE| / max E = " + ", ".join(f"{e:.2e} (dt = {DT / f:g})" for e, f in zip(errs, (1, 2, 4)))
              + f";  without delays the difference is {errnd:.2f}")
        out[f"En{int(amp)}"] = En; out[f"Ep{int(amp)}"] = Ep
        out[f"err{int(amp)}"] = np.array(errs); out[f"errnodelay{int(amp)}"] = errnd
    t = np.arange(res[3.0]["Ep"].shape[0]) * DT * REC
    x = res[3.0]["x"]
    for ax, amp, col, lab in [(axs[0], 3.0, K.ACC, "weak pulse"), (axs[1], 15.0, K.ACC2, "strong pulse")]:
        r = res[amp]
        for j, xd in enumerate([0.0, 1.0, 2.0, 3.0]):
            i = np.argmin(np.abs(x - xd))
            sc = r["En"][:, i].max()
            ax.plot(t, r["En"][:, i] / sc + 0 * j, "-", color=col, lw=2.6, alpha=0.35 + 0.15 * j)
            ax.plot(t[::6], r["Ep"][::6, i] / sc, "o", ms=3.2, mfc="white", mec=K.INK, mew=0.8)
            ax.text(t[np.argmax(r["En"][:, i])], 1.03 + 0.08 * (j % 2), f"{xd:g} mm", fontsize=9, color=K.INK, ha="center")
        ax.set_xlim(0, 25); ax.set_ylim(-0.3 if amp > 5 else -0.05, 1.22)
        ax.set_xlabel("time (ms)"); ax.set_ylabel("$E(x, t)$ / its peak")
        ax.set_title(f"{lab}: delay sums (lines), wave PDE (dots)")
    ax = axs[2]
    for amp, col, lab in [(3.0, K.ACC, "weak"), (15.0, K.ACC2, "strong")]:
        r = res[amp]
        pk_n = r["En"].max(0); pk_p = r["Ep"].max(0)
        right = x >= 0
        ax.semilogy(x[right], pk_n[right] / pk_n[nx // 2], "-", color=col, lw=2.6, alpha=0.6, label=f"{lab}: delay sums")
        ax.semilogy(x[right][::3], pk_p[right][::3] / pk_p[nx // 2], "o", ms=3.5, mfc="white", mec=K.INK, mew=0.8)
    ax.plot([], [], "o", ms=3.5, mfc="white", mec=K.INK, label="wave PDE")
    ax.set_xlim(0, 4); ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel("distance from the stimulus (mm)"); ax.set_ylabel("peak $E$ / peak at centre")
    ax.set_title("amplitude against distance"); ax.legend(fontsize=9, loc="lower left")
    K.savedata("ch21_wavecheck", x=x, t=t, **out)
    fig.tight_layout()
    K.save(fig, "ch21_wavecheck", wide=True)




# ---------------------------------------------------------------------------------------------- 2-D sheet
def radial(F2, x, rmax, dr):
    """Average a 2-D array (centre at index n//2) over annuli of width dr."""
    X, Y = np.meshgrid(x, x, indexing="ij")
    R = np.hypot(X, Y)
    edges = np.arange(0, rmax + dr, dr)
    rc = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(R.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(rc))
    s = np.bincount(idx[ok], F2.ravel()[ok], minlength=len(rc))
    c = np.bincount(idx[ok], minlength=len(rc))
    return rc, s / np.maximum(c, 1)


def run_sheet(amp, n=256, dx=0.05):
    """Record peak value and time of peak at every point, plus snapshots (every 0.2 ms)."""
    x, E, _ = run_field((n, n), dx, amp)
    t = np.arange(E.shape[0]) * DT * REC
    return x, t, E


def sheet():
    """Compute the weak and strong responses on the sheet (saves ch21_sheet.npz), then plot (unless NOFIG=1)."""
    snaps = (3.0, 7.0, 11.0)
    d1 = K.loaddata("ch21_wavecheck")                     # 1-D field (delay sums) for comparison
    x1, t1 = d1["x"], d1["t"]
    out = {"snaps": np.array(snaps)}
    for amp in (3.0, 15.0):
        x, t, E = run_sheet(amp)
        n = len(x)
        if amp < 5:                                     # boundary check on the weak pulse (the one that reaches far)
            _, Eb, _ = run_field((2 * n, 2 * n), x[1] - x[0], amp)
            sub = Eb[:, n - n // 2:n + n // 2, n - n // 2:n + n // 2]
            bdiff = np.abs(sub - E).max() / E.max()
            del Eb, sub
        else:
            bdiff = np.nan
        pk = E.max(0); tp = t[E.argmax(0)]
        win = np.abs(x) <= 4.0                          # movie for the deck: |x|, |y| < 4 mm, every 0.4 ms up to 24 ms
        out[f"mov{int(amp)}"] = E[:121:2][:, win][:, :, win][:, ::2, ::2].astype(np.float32)
        out["tmov"] = t[:121:2]; out["xmov"] = x[win][::2]
        for ts in snaps:
            out[f"E{int(amp)}_{int(ts)}"] = E[int(round(ts / (DT * REC)))][win][:, win].astype(np.float32)
        out["xs"] = x[win]
        r, pr = radial(pk, x, 4.0, 0.1)
        _, tr = radial(tp, x, 4.0, 0.1)
        p0 = pk[n // 2, n // 2]
        pk1 = d1[f"En{int(amp)}"].max(0); tp1 = t1[d1[f"En{int(amp)}"].argmax(0)]
        lo = 0.5 if amp < 5 else 1.2
        sel = (r > lo) & (r < 3.5)
        kfit, _ = np.polyfit(r[sel], np.log(pr[sel] * np.sqrt(r[sel])), 1)
        kraw, _ = np.polyfit(r[sel], np.log(pr[sel]), 1)
        ksp, _ = np.polyfit(r[sel], tr[sel], 1)
        sel1 = (x1 > lo) & (x1 < 3.5)
        k1, _ = np.polyfit(x1[sel1], np.log(pk1[sel1]), 1)
        ks1, _ = np.polyfit(x1[sel1], tp1[sel1], 1)
        r05 = np.interp(0.5, r, pr) / p0; r05_1 = np.interp(0.5, x1, pk1) / pk1[len(x1) // 2]
        print(f"amp {amp}: 2-D decay length raw {-1 / kraw:.2f} mm, with sqrt(r) factored {-1 / kfit:.2f} mm; "
              f"1-D decay length {-1 / k1:.2f} mm; 2-D speed {1 / ksp:.3f} mm/ms, 1-D speed {1 / ks1:.3f}; "
              f"peak at 0.5 mm / centre: 2-D {r05:.4f}, 1-D {r05_1:.4f}; centre peak 2-D {p0:.3f}, 1-D {pk1[len(x1) // 2]:.3f}; "
              f"box-doubling difference {bdiff:.1e}")
        out["r"] = r; out[f"pk{int(amp)}"] = pr / p0; out[f"tp{int(amp)}"] = tr
        out[f"fit{int(amp)}"] = np.array([-1 / kraw, -1 / kfit, -1 / k1, 1 / ksp, 1 / ks1, bdiff, r05, r05_1])
    K.savedata("ch21_sheet", **out)
    if PLOT:
        plot_sheet()


def plot_sheet():
    d = K.loaddata("ch21_sheet")
    d1 = K.loaddata("ch21_wavecheck")
    x1, t1 = d1["x"], d1["t"]
    xs, r = d["xs"], d["r"]
    right = x1 > 0.2
    fig = plt.figure(figsize=(14.2, 7.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35])
    for row, (amp, lab, col) in enumerate([(3, "weak", K.ACC), (15, "strong", K.ACC2)]):
        for j, ts in enumerate(d["snaps"]):
            ax = fig.add_subplot(gs[row, j])
            im = ax.imshow(d[f"E{amp}_{int(ts)}"].T, origin="lower", extent=[xs[0], xs[-1], xs[0], xs[-1]], cmap="magma",
                           vmin=0, vmax=0.08)
            ax.set_title(f"{lab} pulse, $t = {ts:g}$ ms", fontsize=11)
            if j == 0:
                ax.set_ylabel("$y$ (mm)")
            if row == 1:
                ax.set_xlabel("$x$ (mm)")
    f3, f15 = d["fit3"], d["fit15"]
    ax = fig.add_subplot(gs[0, 3])
    pk1 = d1["En3"].max(0)
    ax.semilogy(r, d["pk3"], "o", ms=3.2, color=K.ACC, label="sheet: peak / centre")
    ax.semilogy(r, d["pk3"] * np.sqrt(r), "s", ms=3.2, mfc="white", mec=K.ACC, label=r"sheet $\times\sqrt{r}$")
    ax.semilogy(x1[right], pk1[right] / pk1[len(x1) // 2], "-", color=K.INK, lw=1.4, label="line (Figure 21.1)")
    ax.set_ylim(1e-4, 1.5); ax.set_xlim(0, 4)
    ax.set_xlabel("distance $r$ from the stimulus (mm)"); ax.set_ylabel("peak $E$ (relative)")
    ax.set_title(f"weak: decay length {f3[1]:.2f} mm once $r^{{-1/2}}$ is removed", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left")
    ax = fig.add_subplot(gs[1, 3])
    ax.plot(r, d["tp3"], "o", ms=3.2, color=K.ACC, label=f"weak, sheet: {f3[3]:.2f} mm/ms")
    ax.plot(x1[right], t1[d1["En3"].argmax(0)][right], "-", color=K.INK, lw=1.4, label=f"weak, line: {f3[4]:.2f} mm/ms")
    ax.plot(r, d["tp15"], "o", ms=3.2, color=K.ACC2, label=f"strong, sheet: {f15[3]:.2f} mm/ms")
    ax.set_xlim(0, 4); ax.set_xlabel("distance $r$ (mm)"); ax.set_ylabel("time of peak (ms)")
    ax.set_title("time to peak: the same speed as on the line", fontsize=11); ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    cax = fig.add_axes([0.06, 0.035, 0.22, 0.014])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("$E$ (colour capped at 0.08)")
    K.save(fig, "ch21_sheet", wide=True)


# ---------------------------------------------------------------------------------------------- 2-D correlations
def linear_sheet(G, s=1.0, tau=10.0, L=32.0, n=128, dt=0.5, Tm=20000.0, seed=1):
    """tau u' = -u + G (K * u) + noise on a periodic sheet, K the 2-D Helmholtz kernel (K^ = 1/(1 + s^2 k^2), i.e.
    K(r) = K_0(r/s)/(2 pi s^2), whose line marginal is the 1-D exponential of (21.2)). Euler, as ch21_figs.py."""
    rng = np.random.default_rng(seed)
    dx = L / n
    ks = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(ks, ks, indexing="ij")
    k2 = KX ** 2 + KY ** 2
    Kk = 1 / (1 + s ** 2 * k2)
    u = np.zeros((n, n))
    S = np.zeros((n, n)); cnt = 0
    for i in range(int(Tm / dt)):
        conv = np.real(np.fft.ifft2(np.fft.fft2(u) * Kk))
        u = u + dt / tau * (-u + G * conv) + np.sqrt(dt / tau) / dx * rng.normal(size=(n, n)) * 0.05
        if i > 2000 and i % 4 == 0:
            S += np.abs(np.fft.fft2(u)) ** 2; cnt += 1          # no mean subtraction: removing k = 0 would shift C(d) down
    C = np.real(np.fft.ifft2(S / cnt))
    # grid theory: each Fourier mode is an Euler-discretised OU process with rate lam = (1 - G K^)/tau
    lam = (1 - G * Kk) / tau
    Sth = 1 / (lam * (2 - lam * dt))
    Cth = np.real(np.fft.ifft2(Sth))
    x = np.arange(n) * dx
    x = np.minimum(x, L - x)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.hypot(X, Y), C, Cth


def corr2d():
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.3))
    s = 1.0
    out = {}
    for G, lab, col in [(0.95, "rest ($G = 0.95$)", K.ACC), (0.6, "driven ($G = 0.6$)", K.ACC2)]:
        R, C, Cth = linear_sheet(G, s)
        xi = s / np.sqrt(1 - G)
        dr = 0.25
        edges = np.arange(dr / 2, 12, dr)
        rc = 0.5 * (edges[1:] + edges[:-1])
        idx = np.digitize(R.ravel(), edges) - 1
        ok = (idx >= 0) & (idx < len(rc))
        cs = np.bincount(idx[ok], C.ravel()[ok], minlength=len(rc)) / np.maximum(np.bincount(idx[ok], minlength=len(rc)), 1)
        ct = np.bincount(idx[ok], Cth.ravel()[ok], minlength=len(rc)) / np.maximum(np.bincount(idx[ok], minlength=len(rc)), 1)
        i1 = np.argmin(np.abs(rc - 1.0))
        cs /= cs[i1]; ct /= ct[i1]
        d = np.linspace(0.2, 12, 300)
        K0n = k0(d / xi) / k0(1.0 / xi)
        exn = np.exp(-(d - 1.0) / xi)
        sel = (rc >= 0.5) & (rc <= 8)
        rms = np.sqrt(np.mean((cs[sel] - ct[sel]) ** 2))
        rmsK = np.sqrt(np.mean((cs[sel] - k0(rc[sel] / xi) / k0(1 / xi)) ** 2))
        rmsE = np.sqrt(np.mean((cs[sel] - np.exp(-(rc[sel] - 1) / xi)) ** 2))
        print(f"G = {G}: xi = {xi:.2f} mm; rms(sim - grid theory) = {rms:.3f}, rms(sim - K0) = {rmsK:.3f}, rms(sim - exp) = {rmsE:.3f} (0.5-8 mm, normalised at 1 mm)")
        out[f"C{G}"] = np.c_[rc, cs, ct]; out[f"rms{G}"] = np.array([rms, rmsK, rmsE])
        for ax in axs:
            ax.plot(rc[sel], cs[sel], "o", ms=3.5, color=col, label=f"{lab}: simulation")
            ax.plot(d, K0n, "-", color=K.INK, lw=1.3)
            ax.plot(d, exn, "--", color=K.GREY, lw=1.2)
    for ax in axs:
        ax.plot([], [], "-", color=K.INK, label=r"$K_0(d/\xi)$, $\xi = s/\sqrt{1 - G}$")
        ax.plot([], [], "--", color=K.GREY, label=r"$e^{-d/\xi}$ (the 1-D law), same $\xi$")
        ax.set_xlabel("separation $d$ (mm)"); ax.set_xlim(0, 8.2)
    axs[0].set_ylabel("pair correlation (1 at $d = 1$ mm)"); axs[0].set_ylim(0, 1.9)
    axs[0].set_title("noisy linear field on a 32 mm sheet"); axs[0].legend(fontsize=8.5)
    axs[1].set_yscale("log"); axs[1].set_ylim(1e-3, 3)
    axs[1].set_title(r"log scale: $K_0$ falls faster than $e^{-d/\xi}$ ($\propto d^{-1/2}e^{-d/\xi}$)")
    K.savedata("ch21_corr2d", **out)
    fig.tight_layout()
    K.save(fig, "ch21_corr2d", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["waves1d", "sheet", "corr2d"]
    for w in which:
        globals()[w]()
