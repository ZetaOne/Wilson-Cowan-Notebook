"""Addition 1(a), WC Chapter 17: what a planar electrode array under a cortical slice records.
A slice (sigma_t = 0.3 S/m, 400 um thick) lies on insulating glass carrying an 8 x 8 grid of electrodes (200 um pitch),
with saline (sigma_s = 1.5 S/m) above.  Volume conduction: -div(sigma grad phi) = sum_k I_k delta(x - x_k).
FEniCSx (P2, gmsh mesh with the sources as mesh vertices), checked against
  * the method of images in a homogeneous half-space (phi = 2I/(4 pi sigma r) on the glass), and
  * the image series for slab + saline (add01_vclib.image_series_slab).
Then (validated) image series give the correlation between electrodes produced by independent sources alone.
Run (simmcp env, under the figkit lock):
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add01_lfp.py fem          (FEM, ~3 min, cache in sim-runs/add01)
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add01_lfp.py plot"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import figkit as K
import add01_vclib as L

SIG_T, SIG_S, D = 0.3, 1.5, 400e-6         # slice, saline (S/m), slice thickness (m)
PITCH = 200e-6
EG = (np.arange(8) - 3.5) * PITCH          # electrode coordinates (m)
EX, EY = np.meshgrid(EG, EG)
ZC, HALF = 150e-6, 150e-6                  # dipole centre height; half pole separation (poles at y = +-150 um)
POLES = [(np.array([0, HALF, ZC]), 1.0), (np.array([0, -HALF, ZC]), -1.0)]   # source +I at +y, sink at -y
MONO = (np.array([0, 0, 100e-6]), 1.0)
YP = np.linspace(0.05e-3, 1.6e-3, 32)      # profile along the dipole axis on the glass


def series_dipole(x, y, sig_s):
    return sum(I * L.image_series_slab_xyz(x, y, p, sig_t=SIG_T, sig_s=sig_s, d=D) for p, I in POLES)


def fem():
    out = {}
    # 1) homogeneous half-space (saline = tissue): monopole and dipole, one matrix, two right-hand sides
    Rd = 12e-3
    g = L.slab_mesh(Rd, D, [MONO[0]] + [p for p, _ in POLES], h_plane=70e-6, h_src=20e-6, h_far=0.6e-3, plane_half=1.7e-3)
    (pm, pd), mesh, ft, info = L.fem_solve(g, {1: SIG_T, 2: SIG_T}, [[MONO], POLES], degree=2, robin_k=1 / Rd)
    pts = np.c_[YP, 0 * YP, 0 * YP + 1e-9]
    out["hom_mono"] = L.eval_points(pm, pts)
    out["hom_mono_th"] = 2 * MONO[1] / (4 * np.pi * SIG_T * np.hypot(YP, MONO[0][2]))   # 2I/(4 pi sigma r)
    pts = np.c_[0 * YP, YP, 0 * YP + 1e-9]
    out["hom_dip"] = L.eval_points(pd, pts)
    out["hom_dip_th"] = series_dipole(0 * YP, YP, SIG_T)                 # exact pair + images (W = 0)
    pvec = np.array([0, 2 * HALF, 0])                                     # point dipole p = I * 300 um along y
    rr = np.c_[0 * YP, YP, 0 * YP] - np.array([0, 0, ZC])
    out["hom_dip_point"] = 2 * (rr @ pvec) / (4 * np.pi * SIG_T * np.linalg.norm(rr, axis=1) ** 3)
    out["info_hom"] = np.array([info["cells"], info["dofs"], info["seconds"]])
    # 2) slab + saline: the dipole, on the array, along its axis, and in the y-z plane
    Rd = 10e-3
    g = L.slab_mesh(Rd, D, [p for p, _ in POLES], h_plane=60e-6, h_src=20e-6, h_far=0.6e-3, plane_half=1.7e-3)
    phi, mesh, ft, info = L.fem_solve(g, {1: SIG_T, 2: SIG_S}, POLES, degree=2, robin_k=2 / Rd)
    out["arr_fem"] = L.eval_points(phi, np.c_[EX.ravel(), EY.ravel(), 0 * EX.ravel() + 1e-9]).reshape(8, 8)
    out["arr_ser"] = series_dipole(EX, EY, SIG_S)
    out["slab_dip"] = L.eval_points(phi, np.c_[0 * YP, YP, 0 * YP + 1e-9])
    out["slab_dip_th"] = series_dipole(0 * YP, YP, SIG_S)
    ys = np.linspace(-1.6e-3, 1.6e-3, 161); zs = np.linspace(2e-6, 1.0e-3, 81)
    YY, ZZ = np.meshgrid(ys, zs)
    out["yz"] = L.eval_points(phi, np.c_[0 * YY.ravel(), YY.ravel(), ZZ.ravel()]).reshape(YY.shape)
    out["ys"], out["zs"] = ys, zs
    out["info_slab"] = np.array([info["cells"], info["dofs"], info["seconds"]])
    for k in ("hom_mono", "hom_dip", "slab_dip"):
        th = out[k + "_th"]; sel = YP >= 0.2e-3
        print(f"check {k}: max |FEM/theory - 1| for distance >= 0.2 mm: {np.max(np.abs(out[k][sel] / th[sel] - 1)):.4f}")
    e = np.abs(out["arr_fem"] - out["arr_ser"]).max() / np.abs(out["arr_ser"]).max()
    print(f"check array: max |FEM - series| / max |series| = {e:.4f}")
    sel = YP >= 0.8e-3
    print("check point-dipole far field (y >= 0.8 mm): max ratio error",
          np.max(np.abs(out["hom_dip_th"][sel] / out["hom_dip_point"][sel] - 1)))
    # 3) correlations produced by independent sources (validated image series)
    out.update(correlations())
    L.cache_save("ch17_lfp", **out)


def correlations(n=30000, seed=3):
    rng = np.random.default_rng(seed)
    half = 4e-3
    xs = rng.uniform(-half, half, n); ys = rng.uniform(-half, half, n); zs = rng.uniform(0.04e-3, D - 0.04e-3, n)
    res = {}
    for lab, ang in (("aligned", np.zeros(n)), ("random", rng.uniform(0, np.pi, n))):
        ux, uy = np.sin(ang), np.cos(ang)            # pole axis in the plane of the slice (apical dendrites)
        Gm = np.zeros((64, n))
        for sgn in (1, -1):
            px, py = xs + sgn * HALF * ux, ys + sgn * HALF * uy
            rho = np.hypot(EX.ravel()[:, None] - px[None], EY.ravel()[:, None] - py[None])
            Gm += sgn * L.image_series_slab(rho, zs[None], sig_t=SIG_T, sig_s=SIG_S, d=D, nmax=20)
        C = Gm @ Gm.T
        R = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
        dist = np.hypot(EX.ravel()[:, None] - EX.ravel()[None], EY.ravel()[:, None] - EY.ravel()[None])
        dx = np.abs(EX.ravel()[:, None] - EX.ravel()[None]); dy = np.abs(EY.ravel()[:, None] - EY.ravel()[None])
        ub = np.unique(np.round(dist / PITCH, 6))
        mean = np.array([R[np.isclose(dist / PITCH, u)].mean() for u in ub])
        res[f"corr_{lab}_d"] = ub * PITCH; res[f"corr_{lab}"] = mean
        # along and across the dipole axis (aligned case is anisotropic)
        res[f"corr_{lab}_along"] = np.array([R[(dx < 1e-9) & np.isclose(dy, k * PITCH)].mean() for k in range(8)])
        res[f"corr_{lab}_across"] = np.array([R[(dy < 1e-9) & np.isclose(dx, k * PITCH)].mean() for k in range(8)])
        print(f"corr {lab}: neighbours (200 um) {mean[1]:.3f}, 400 um {mean[np.isclose(ub, 2)][0]:.3f}, "
              f"along axis 200 um {res[f'corr_{lab}_along'][1]:.3f}, across {res[f'corr_{lab}_across'][1]:.3f}; "
              f"1 mm along {res[f'corr_{lab}_along'][5]:.3f}")
    return res


def plot():
    d = L.cache_load("ch17_lfp")
    K.savedata("ch17_lfp", **d)
    um = 1e6; kOhm = 1e-3      # phi per unit current in V/A = Ohm; 1 kOhm = 1 uV per nA
    fig = plt.figure(figsize=(13.6, 7.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1, 1], hspace=0.42, wspace=0.55)
    # (a) side view
    ax = fig.add_subplot(gs[0, 0])
    ys, zs, F = d["ys"] * 1e3, d["zs"] * 1e3, d["yz"] * kOhm
    lim = 30.0
    im = ax.pcolormesh(ys, zs, F, cmap="RdBu_r", norm=SymLogNorm(linthresh=0.3, vmin=-lim, vmax=lim), shading="auto")
    ax.contour(ys, zs, F, levels=[-10, -3, -1, -0.3, 0.3, 1, 3, 10], colors="k", linewidths=0.5, alpha=0.5)
    ax.axhline(D * 1e3, color=K.INK, lw=1, ls="--")
    ax.fill_between([ys[0], ys[-1]], -0.08, 0, color="#c9d3dc")
    ax.text(ys[0] + 0.05, -0.055, "glass with electrodes", fontsize=9, va="center")
    for x in EG * 1e3:
        ax.plot([x, x], [-0.02, 0], color=K.ORANGE, lw=2.5)
    ax.text(ys[0] + 0.05, D * 1e3 + 0.04, "saline  $\\sigma = 1.5$ S/m", fontsize=9)
    ax.text(ys[0] + 0.05, D * 1e3 - 0.1, "slice  $\\sigma = 0.3$ S/m", fontsize=9)
    for p, I in POLES:
        ax.plot(p[1] * 1e3, p[2] * 1e3, "o", ms=7, mfc="white" if I > 0 else K.INK, mec=K.INK)
    ax.set_xlim(ys[0], ys[-1]); ax.set_ylim(-0.08, zs[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("$y$ (mm), along the dendrites"); ax.set_ylabel("height $z$ (mm)")
    ax.set_title("one current dipole in a slice (FEM, P2)")
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("$\\phi/I$ (kΩ = µV per nA)")
    # (b) the array
    ax = fig.add_subplot(gs[0, 1])
    A = d["arr_fem"] * kOhm
    v = np.abs(A).max()
    im = ax.imshow(A, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, extent=[EG[0] * 1e3 - 0.1, EG[-1] * 1e3 + 0.1] * 2)
    ax.annotate("", xy=(0, HALF * 1e3), xytext=(0, -HALF * 1e3), arrowprops=dict(arrowstyle="-|>", color=K.INK, lw=1.6))
    ax.set_xlabel("$x$ (mm)"); ax.set_ylabel("$y$ (mm)")
    ax.set_title("what the 8 × 8 array sees")
    cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.set_label("$\\phi/I$ (kΩ)")
    e = np.abs(d["arr_fem"] - d["arr_ser"]).max() / np.abs(d["arr_ser"]).max()
    ax.text(0.03, 0.03, f"FEM vs images: {100 * e:.1f}% of peak", transform=ax.transAxes, fontsize=8.5, bbox=K.BOX)
    # (c) checks
    ax = fig.add_subplot(gs[0, 2])
    y = YP * 1e3
    ax.loglog(y, d["hom_mono_th"] * kOhm, "-", color=K.GREY, lw=1.4, label="monopole, homogeneous: $2I/4\\pi\\sigma r$")
    ax.loglog(y[::2], d["hom_mono"][::2] * kOhm, "o", ms=4, color=K.GREY)
    ax.loglog(y, np.abs(d["hom_dip_th"]) * kOhm, "-", color=K.ACC, lw=1.4, label="dipole, homogeneous: images")
    ax.loglog(y, np.abs(d["hom_dip_point"]) * kOhm, ":", color=K.ACC, lw=1.4, label="point dipole $2\\,\\vec p\\cdot\\hat r/4\\pi\\sigma r^2$")
    ax.loglog(y[::2], np.abs(d["hom_dip"][::2]) * kOhm, "o", ms=4, color=K.ACC)
    ax.loglog(y, np.abs(d["slab_dip_th"]) * kOhm, "-", color=K.ACC2, lw=1.4, label="dipole, slice + saline: image series")
    ax.loglog(y[::2], np.abs(d["slab_dip"][::2]) * kOhm, "o", ms=4, color=K.ACC2)
    ax.set_xlabel("distance on the glass (mm)"); ax.set_ylabel("$|\\phi|/I$ (kΩ)")
    ax.set_title("FEM (dots) against theory (lines)")
    ax.set_ylim(top=ax.get_ylim()[1] * 40)                       # headroom so the legend sits above the curves
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.9)
    # (d) correlations
    ax = fig.add_subplot(gs[1, 1:])
    for lab, col, name in (("aligned", K.ACC, "dipoles aligned (layered slice)"), ("random", K.ORANGE, "random orientations in the plane")):
        r = np.arange(8) * PITCH * 1e3
        if lab == "aligned":
            ax.plot(r, d["corr_aligned_along"], "o-", color=col, label=name + ", along the dendrites")
            ax.plot(r, d["corr_aligned_across"], "s--", color=col, mfc="white", label=name + ", across")
        else:
            ax.plot(d["corr_random_d"] * 1e3, d["corr_random"], "^-", color=col, ms=4, label=name)
    ax.axhline(0, color=K.GREY, lw=0.8)
    ax.set_xlabel("electrode separation (mm)"); ax.set_ylabel("correlation")
    ax.set_xlim(0, 1.45); ax.set_ylim(-0.25, 1.02)
    ax.set_title("correlation made by volume conduction alone: 30 000 independent sources")
    ax.legend(fontsize=8.5)
    # (e) schematic text panel: what sets the reach
    W = (SIG_T - SIG_S) / (SIG_T + SIG_S)
    at = fig.add_subplot(gs[1, 0]); at.axis("off")
    at.text(0.0, 1.0, "Method of images used as the check", fontsize=11.5, weight="bold", va="top", transform=at.transAxes)
    lines = ["glass (insulator): mirror every source, same sign",
             "slice | saline: mirror with factor",
             f"$W = (\\sigma_t - \\sigma_s)/(\\sigma_t + \\sigma_s) = {W:.2f}$",
             "both together: an infinite row of images"]
    for k, line in enumerate(lines):
        at.text(0.04 if k == 2 else 0.0, 0.84 - 0.13 * k, line, fontsize=10.5, va="top", transform=at.transAxes)
    at.text(0.0, 0.22, "$\\phi = \\dfrac{2I}{4\\pi\\sigma_t}\\sum_n \\dfrac{W^{|n|}}{\\sqrt{\\rho^2 + (h + 2nd)^2}}$",
            fontsize=12.5, va="center", transform=at.transAxes)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.08)
    K.save(fig, "ch17_lfp", wide=True, tight=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["fem", "plot"]
    for w in which:
        globals()[w]()
