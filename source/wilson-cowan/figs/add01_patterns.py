"""Addition 1, WC Chapters 17 and 21: cortical patterns pushed through volume conduction (series only, no FEM).
(1) headfilter (ch17_headfilter): the ch21 weak-pulse wave (as a radially symmetric patch), a ch10 stripe pattern
    (one length unit = 1 mm, the excitatory reach of ch21) and a synchronous 6 cm^2 patch, all as radial
    dipole-moment densities with the same peak, 2 mm below the brain surface of the four-shell head of add01_eeg.py.
    Scalp potentials from the series kernel K(gamma) = sum_l k_l P_l(cos gamma).  Plus scalp peak against patch radius.
(2) lfptest (ch21_lfptest), A SPECULATIVE TEST: how much could volume conduction stretch the ~1 mm decay length of the
    ch21 wave towards the ~3 mm reported for LFP waves?  Source density proportional to E(x, t); electrode in a sink
    sheet, return currents in a parallel sheet a distance d away, homogeneous tissue (sigma = 0.3 S/m):
      line geometry (E depends on x only):  K1(x) = ln(1 + d^2/x^2)
      point stimulus (E radially symmetric): K2(rho) = 1/rho - 1/sqrt(rho^2 + d^2)
    LFP = K * E, peak over time at each distance, decay length fitted on 0.5-3.5 mm as in ch21_figs.py.
Run:  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add01_patterns.py [headfilter] [lfptest]
(numpy/scipy/matplotlib only: the project .venv works too)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K
import add01_vclib as L

RADII = [0.080, 0.082, 0.087, 0.092]
SIGMA = [0.33, 1.79, 0.0042, 0.33]
R0 = 0.078
LMAX = 320


def kernel_table(r_eval=RADII[-1], n=6000):
    c = L.sphere_coeffs(RADII, SIGMA, R0, LMAX, r_eval)
    k = L.dipole_coeffs(c, R0)                      # radial dipole, potential per (A m)
    g = np.linspace(0, np.pi, n)
    return g, L.legendre_sum(k, np.cos(g))


def to_sphere(px, py, r):
    """inverse azimuthal-equidistant map around the north pole: arc lengths (m) -> unit vectors, area factor."""
    rho = np.hypot(px, py); th = rho / r; ph = np.arctan2(py, px)
    u = np.c_[np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
    jac = np.where(th > 1e-12, np.sin(th) / np.maximum(th, 1e-12), 1.0)   # dA_sphere = jac * dx dy
    return u, jac


def scalp_map(src_xy, src_m, dA, grid, gk):
    """potential on the scalp grid (arc-length coordinates, m) from radial dipole density src_m on pixels src_xy."""
    g, Kt = gk
    us, jac = to_sphere(src_xy[:, 0], src_xy[:, 1], R0)
    w = src_m * dA * jac
    ue, _ = to_sphere(grid[:, 0], grid[:, 1], RADII[-1])
    out = np.zeros(len(ue))
    for i in range(0, len(ue), 400):
        cg = np.clip(ue[i:i + 400] @ us.T, -1, 1)
        out[i:i + 400] = np.interp(np.arccos(cg), g, Kt) @ w
    return out


def sources():
    w = K.loaddata("ch21_waves"); s2 = K.loaddata("ch10_2d")
    x = w["x"][::2]; E = w["E3"]                     # (time, x) at 0.1 mm, 0.2 ms
    t = np.arange(E.shape[0]) * 0.2
    i1 = int(np.argmin(np.abs(x - 1.0)))
    it = int(np.argmax(E[:, i1]))                   # snapshot: when the wave peaks 1 mm from the stimulus
    prof_x = x[x >= 0]; prof = E[it, x >= 0]
    prof = prof / prof.max()
    a = 0.1e-3
    gx = np.arange(-5e-3 + a / 2, 5e-3, a)
    GX, GY = np.meshgrid(gx, gx)
    rr = np.hypot(GX, GY) * 1e3
    m_wave = np.interp(rr, prof_x, prof, right=0.0)
    u = s2["stripes"] - s2["stripes"].mean()
    u = u / np.abs(u).max()
    xs = s2["x"] * 1e-3; dxs = xs[1] - xs[0]; xs = xs - xs.mean()
    SX, SY = np.meshgrid(xs, xs)
    b = 0.5e-3
    px = np.arange(-16e-3 + b / 2, 16e-3, b)
    PX, PY = np.meshgrid(px, px)
    rdisc = np.sqrt(6e-4 / np.pi)                    # 6 cm^2
    m_disc = (np.hypot(PX, PY) <= rdisc).astype(float)
    return dict(wave=(np.c_[GX.ravel(), GY.ravel()], m_wave.ravel(), a * a, gx, m_wave, t[it]),
                stripes=(np.c_[SX.ravel(), SY.ravel()], u.ravel(), dxs * dxs, xs, u, None),
                disc=(np.c_[PX.ravel(), PY.ravel()], m_disc.ravel(), b * b, px, m_disc, rdisc))


def headfilter():
    gk = kernel_table()
    S = sources()
    sg = np.linspace(-0.07, 0.07, 113)
    GX, GY = np.meshgrid(sg, sg)
    grid = np.c_[GX.ravel(), GY.ravel()]
    maps, out = {}, {}
    for k, (xy, mm, dA, ax1, img, extra) in S.items():
        V = scalp_map(xy, mm, dA, grid, gk).reshape(GX.shape)
        maps[k] = V
        out[f"scalp_{k}"] = V; out[f"src_{k}"] = img; out[f"srcx_{k}"] = ax1
        print(f"headfilter {k}: integrated moment {np.sum(mm) * dA * 1e6:.2f} mm^2 x peak density; "
              f"scalp peak |V| = {np.abs(V).max():.3e} V per (A m / m^2)")
    ref = np.abs(maps["disc"]).max()
    for k in maps:
        print(f"headfilter ratio {k}/disc scalp peak = {np.abs(maps[k]).max() / ref:.2e}")
    # scalp peak against disc radius (zonal: V(pole) = 2 pi r0^2 int_{cos a}^1 K dx), and at the brain surface
    g, Kt = gk
    gb, Kb = kernel_table(r_eval=RADII[0])
    radii = np.geomspace(0.5e-3, 60e-3, 60)
    def cap(gg, KK, a):
        sel = gg <= a
        return 2 * np.pi * R0 ** 2 * np.trapz(KK[sel] * np.sin(gg[sel]), gg[sel])
    peak = np.array([cap(g, Kt, r / R0) for r in radii])
    peakb = np.array([cap(gb, Kb, r / R0) for r in radii])
    out.update(radii=radii, peak=peak, peak_brain=peakb, sg=sg)
    # equivalent disc for the wave (same integrated moment): where would it sit on the curve?
    xy, mm, dA = S["wave"][:3]
    req = np.sqrt(np.sum(mm) * dA / np.pi)
    print(f"headfilter: wave equivalent disc radius {req * 1e3:.2f} mm; curve at that radius / 6 cm2 disc = "
          f"{np.interp(req, radii, peak) / np.interp(S['disc'][5], radii, peak):.2e}")
    print(f"headfilter: disc radius where scalp peak reaches half of its maximum over radius: "
          f"{1e3 * radii[np.argmax(peak > 0.5 * peak.max())]:.1f} mm; maximum at {1e3 * radii[np.argmax(peak)]:.1f} mm")
    K.savedata("ch17_headfilter", **out)
    # ---- figure
    uV = 1e6 * 1e-3      # density 1 nA m / mm^2 = 1e-3 A m / m^2  -> potentials in uV
    fig = plt.figure(figsize=(13.6, 7.4))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25], hspace=0.38, wspace=0.62)
    titles = dict(wave="ch21 weak-pulse wave", stripes="ch10 stripes (5.8 mm)", disc="synchronous patch, 6 cm²")
    for j, k in enumerate(("wave", "stripes", "disc")):
        xy, mm, dA, ax1, img, extra = S[k]
        ax = fig.add_subplot(gs[0, j])
        e = ax1[[0, -1]] * 1e3
        ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1, extent=[e[0], e[1], e[0], e[1]])
        ax.set_xlim(-20, 20); ax.set_ylim(-20, 20)
        ax.set_xlabel("cortex (mm)"); ax.set_title("source: " + titles[k], fontsize=11)
        if j == 0:
            ax.set_ylabel("(mm)")
            ax.text(0.03, 0.04, f"snapshot at {extra:.1f} ms", transform=ax.transAxes, fontsize=8.5, bbox=K.BOX)
        ax = fig.add_subplot(gs[1, j])
        V = maps[k] * uV
        vmax = np.abs(V).max()
        im = ax.imshow(V, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, extent=[sg[0] * 100, sg[-1] * 100] * 2)
        ax.set_xlabel("scalp (cm)")
        if j == 0:
            ax.set_ylabel("(cm)")
        r = np.abs(maps[k]).max() / ref
        ax.set_title("scalp, own colour scale", fontsize=11)
        ax.text(0.03, 0.04, f"peak = {r:.1e} × the patch" if r < 0.5 else "peak = 1 (reference)", transform=ax.transAxes,
                fontsize=9, bbox=K.BOX)
        cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        if j == 2:
            cb.set_label("µV for 1 nA·m/mm²")
    ax = fig.add_subplot(gs[:, 3])
    ax.loglog(radii * 1e3, peakb * uV, color=K.GREY, lw=1.5, label="brain surface")
    ax.loglog(radii * 1e3, peak * uV, color=K.ACC, lw=2, label="scalp")
    ax.axvline(S["disc"][5] * 1e3, color=K.ACC2, ls=":", lw=1)
    ax.text(S["disc"][5] * 1e3 * 1.08, peak.min() * uV * 3, "6 cm²", color=K.ACC2, fontsize=9)
    ax.axvline(req * 1e3, color=K.ORANGE, ls=":", lw=1)
    ax.text(req * 1e3 * 1.08, peak.min() * uV * 3, "wave", color=K.ORANGE, fontsize=9)
    ax.set_xlabel("radius of a synchronous disc (mm)"); ax.set_ylabel("peak potential (µV for 1 nA·m/mm²)")
    ax.set_title("how big must a patch be?")
    ax.legend(fontsize=9, loc="lower right")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.94, bottom=0.08)
    K.save(fig, "ch17_headfilter", wide=True)


# ------------------------------------------------------------------------------------------- speculative test
def decay_length(x, pk, lo=0.5, hi=3.5):
    sel = (x > lo) & (x < hi)
    k, b = np.polyfit(x[sel], np.log(pk[sel]), 1)
    return -1 / k


def lfp_1d(E, x, d):
    a = x[1] - x[0]; n = len(x); Lr = n * a
    F = lambda s: s * np.log1p(d * d / np.maximum(s * s, 1e-30)) + 2 * d * np.arctan(s / d)
    j = np.arange(n); dist = np.minimum(j, n - j) * a
    Kc = np.zeros(n)
    for m in range(-4, 5):                    # periodic images around the 10 mm ring
        s = dist + m * Lr
        Kc += (F(s + a / 2) - F(s - a / 2)) / a
    return np.fft.irfft(np.fft.rfft(E, axis=1) * np.fft.rfft(Kc)[None], n, axis=1)


def lfp_2d(E, x, d, R=10.0):
    a = x[1] - x[0]
    g = np.arange(-R + a / 2, R, a)
    GX, GY = np.meshgrid(g, g); rr = np.hypot(GX, GY)
    n = len(g)
    kg = np.arange(-n + 1, n) * a                 # kernel on the doubled grid (linear convolution)
    KX, KY = np.meshgrid(kg, kg); kr = np.hypot(KX, KY)
    Kk = 1 / np.maximum(kr, 1e-12) - 1 / np.sqrt(kr ** 2 + d * d)
    c = n - 1
    Kk[c, c] = 4 * np.log(1 + np.sqrt(2)) / a - 1 / d       # pixel average of 1/rho at the centre
    N2 = 2 * n - 1 + n
    FK = np.fft.rfft2(Kk, s=(N2, N2))
    xpos = x[x >= 0]
    out = []
    ring = rr[n // 2, n // 2:]                    # distances along a ray from the centre
    for Et in E:
        prof = Et[x >= 0]
        img = np.interp(rr, xpos, prof, right=0.0)
        conv = np.fft.irfft2(np.fft.rfft2(img, s=(N2, N2)) * FK, s=(N2, N2))[c:c + n, c:c + n]
        out.append(conv[n // 2, n // 2:])
    return g[n // 2:], np.array(out)


def lfptest():
    w = K.loaddata("ch21_waves")
    x = w["x"][::2]; E = w["E3"]
    pkE = E.max(0)
    right = x > 0
    lam0 = decay_length(x[right], pkE[right] / pkE.max())
    print(f"lfptest: decay length of E itself (this sampling) = {lam0:.3f} mm")
    ds = np.array([0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
    lam1, lam2, curves = [], [], {}
    for d in ds:
        P1 = lfp_1d(E, x, d); pk1 = P1.max(0)
        lam1.append(decay_length(x[right], pk1[right] / pk1.max()))
        r2, P2 = lfp_2d(E, x, d); pk2 = P2.max(0)
        lam2.append(decay_length(r2, pk2 / pk2.max()))
        curves[f"pk1_{d}"] = pk1; curves[f"pk2_{d}"] = np.c_[r2, pk2]
        print(f"lfptest d = {d:.2f} mm: decay length, line geometry {lam1[-1]:.3f} mm, point stimulus {lam2[-1]:.3f} mm")
    lam1, lam2 = np.array(lam1), np.array(lam2)
    K.savedata("ch21_lfptest", x=x, pkE=pkE, ds=ds, lam1=lam1, lam2=lam2, lam0=lam0, **curves)
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.3))
    ax = axs[0]
    ax.semilogy(x[right], pkE[right] / pkE.max(), "o", ms=3, color=K.INK, label=f"$E$ itself: {lam0:.2f} mm")
    for d, col in ((0.3, K.ACC), (1.0, K.ORANGE), (2.0, K.ACC2)):
        pk1 = curves[f"pk1_{d}"]
        ax.semilogy(x[right], pk1[right] / pk1.max(), "-", color=col, lw=1.6,
                    label=f"LFP, $d = {d:g}$ mm: {lam1[np.isclose(ds, d)][0]:.2f} mm")
    ax.axvspan(0.5, 3.5, color=K.GREY, alpha=0.12, lw=0)
    ax.set_xlim(0, 4.5); ax.set_ylim(1e-3, 1.5)
    ax.set_xlabel("distance from the stimulus (mm)"); ax.set_ylabel("peak amplitude, relative")
    ax.set_title("test: the ch21 wave seen through an LFP kernel (line geometry)")
    ax.legend(fontsize=8.5, loc="lower left")
    ax = axs[1]
    ax.plot(ds, lam1, "o-", color=K.ACC, label="line geometry, $K = \\ln(1 + d^2/x^2)$")
    ax.plot(ds, lam2, "s-", color=K.ACC2, label="point stimulus, $K = 1/\\rho - 1/\\sqrt{\\rho^2 + d^2}$")
    ax.axhline(lam0, color=K.INK, ls="--", lw=1); ax.text(1.25, lam0 + 0.06, "model $E$ (ch21)", fontsize=9)
    ax.axhline(3.0, color=K.GREY, ls=":", lw=1.2); ax.text(0.12, 3.06, "reported for LFP waves, about 3 mm", fontsize=9)
    ax.set_ylim(0, 3.4); ax.set_xlim(0, 2.1)
    ax.set_xlabel("sink-to-return-current distance $d$ (mm)"); ax.set_ylabel("fitted decay length (mm)")
    ax.set_title("speculative test: decay length after volume conduction")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.85))
    fig.tight_layout()
    K.save(fig, "ch21_lfptest", wide=True)


if __name__ == "__main__":
    for wh in sys.argv[1:] or ["headfilter", "lfptest"]:
        globals()[wh]()
