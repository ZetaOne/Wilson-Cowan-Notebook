"""Addition (item 8, Book 2): landscapes rendered in Blender, with balls on computed trajectories, and the caveat.

(1) WC ch12: the Cohen–Grossberg / Hopfield energy L of the two-unit symmetric STM network (ch12_figs.energy2), with
    the ten XPP trajectories stored in ch12_energy.npz running downhill into the two winner-take-all valleys.
    Caveat panel: the oscillating E–I network of Chapter 7 in STM form (ch12_asym.npz). Its "energy" built from the
    symmetrised weights is drawn as a surface; the computed limit cycle climbs and descends on it every period.
(2) WC ch15: the quasi-potential Phi(a) (15.6) stretched along time, with the XPP Langevin trace for N = 40
    (ch15_switch.npz) drawn on it: the state rattles in a well and now and then crosses the ridge.

Checks printed: L recomputed equals ch12_energy.npz; valley bottoms = stable steady states of u = W f(u) + I;
L never increases along the ten XPP paths; along the asymmetric cycle the loop integral of dL is 0 while L rises by
a finite amount each period (so no function can decrease along it); Phi's wells and ridge = roots of F (15.2);
barrier recomputed vs the stored dPhi.

Run:  flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add08_landscapes.py [energy] [quasi]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts" / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
import figkit as K
import blendrun as BR

OUT = K.DATA / "blender"
LIGHT = dict(sun=[dict(rot=[40, 6, -35], strength=2.6, angle=10)],
             area=[dict(loc=[6, -8, 10], target=[0, 0, 0], power=700, size=10)])

# two-unit symmetric STM network of ch12_figs.py
B = 1.0
W2 = np.array([[0.0, -8.0], [-8.0, 0.0]])
I2 = np.array([4.0, 4.0])
f = lambda u: 1 / (1 + np.exp(-B * u))


def energy2(u1, u2):
    a1, a2 = f(u1), f(u2)
    ent = lambda a: (a * np.log(a) + (1 - a) * np.log(1 - a)) / B
    return -0.5 * (W2[0, 1] * a1 * a2 * 2) - I2[0] * a1 - I2[1] * a2 + ent(a1) + ent(a2)


def surface_mesh(X, Y, Z, cmap, vmin, vmax):
    nr, nc = Z.shape
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing="ij")
    F = np.stack([i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j], -1).reshape(-1, 4)
    return V, F, BR.cmap_lin(cmap, (Z.ravel() - vmin) / (vmax - vmin))


def compose_img(ax, img, box, bg):
    x0, x1, y0, y1 = box
    ax.imshow(BR.over(img[y0:y1, x0:x1], bg), interpolation="lanczos"); ax.set_axis_off()


# ---------------------------------------------------------------- (1) Cohen–Grossberg energy and the caveat
def energy():
    d = K.loaddata("ch12_energy")
    g, Eref, paths = d["g"], d["E"], d["paths"]
    U1, U2 = np.meshgrid(g, g)
    E = energy2(U1, U2)
    print(f"[check] L recomputed vs ch12_energy.npz: max diff {np.abs(E - Eref).max():.1e}")
    rhs = lambda u: -u + W2 @ f(u) + I2
    fps = []
    for u0 in [(-6, 6), (6, -6), (0, 0), (3, 3), (-3, 3)]:
        u = fsolve(rhs, u0, xtol=1e-13)
        if np.abs(rhs(u)).max() < 1e-9 and not any(np.allclose(u, p, atol=1e-6) for p in fps):
            fps.append(u)
    stab = []
    for u in fps:
        J = -np.eye(2) + W2 * (f(u) * (1 - f(u)))[None, :]
        stab.append(np.all(np.linalg.eigvals(J).real < 0))
    for u, s in zip(fps, stab):
        print(f"[check] steady state u = ({u[0]:.4f}, {u[1]:.4f}): {'stable' if s else 'saddle'}; L = {energy2(*u):.4f}")
    # valley bottoms on the grid (one per half-plane u1 > u2, u1 < u2)
    for name, msk in (("u1 > u2", U1 > U2), ("u1 < u2", U1 < U2)):
        Em = np.where(msk, E, np.inf); k = np.unravel_index(np.argmin(Em), E.shape)
        print(f"[check] grid minimum of L for {name}: ({U1[k]:.3f}, {U2[k]:.3f}) (grid step {g[1] - g[0]:.3f})")
    dL = [np.diff(energy2(p[:, 1], p[:, 2])).max() for p in paths]
    print(f"[check] largest increase of L between samples along the 10 XPP paths: {max(dL):.2e} (never increases)")
    ends = [p[-1, 1:] for p in paths]
    stable_fp = [u for u, s in zip(fps, stab) if s]
    err = max(min(np.hypot(*(e - u)) for u in stable_fp) for e in ends)
    print(f"[check] every path ends within {err:.1e} of a stable steady state")
    # --- render (a): symmetric
    SXY, SZ = 0.55, 0.9
    gg = np.linspace(-6, 6, 181)
    G1, G2 = np.meshgrid(gg, gg)
    Eg = energy2(G1, G2)
    lo, hi = Eg.min(), Eg.max()
    V, F, C = surface_mesh(G1 * SXY, G2 * SXY, (Eg - lo) * SZ, plt.get_cmap("Blues_r"), 0, (hi - lo) * SZ)
    A = dict(sv=V, sf=F, sc=C)
    tubes, spheres = [], []
    cols = plt.cm.autumn(np.linspace(0, 0.9, len(paths)))
    mats = dict(surf=dict(vcol=True, rough=0.45), axis=dict(color="#59626d", rough=0.6), fp=dict(color="#ffffff", rough=0.3))
    for k, p in enumerate(paths):
        key = f"p{k}"
        A[key] = np.c_[p[:, 1] * SXY, p[:, 2] * SXY, (energy2(p[:, 1], p[:, 2]) - lo) * SZ + 0.05]
        mats[key] = dict(color="#%02x%02x%02x" % tuple(int(255 * v) for v in cols[k][:3]), rough=0.35)
        tubes.append(dict(name=key, pts=key, radius=0.04, mat=key))
        spheres.append(dict(name=f"s{k}", at=A[key][0].tolist(), radius=0.09, mat=key))
    for j, u in enumerate(stable_fp):
        spheres.append(dict(name=f"fp{j}", at=[u[0] * SXY, u[1] * SXY, (energy2(*u) - lo) * SZ + 0.1], radius=0.11, mat="fp"))
    zf = -0.4
    A["ticks"] = np.array([[6 * SXY + 0.3, -6 * SXY, zf], [-6 * SXY, 6 * SXY + 0.3, zf]])
    A["fps"] = np.array([[u[0] * SXY, u[1] * SXY, (energy2(*u) - lo) * SZ] for u in stable_fp])
    A["start"] = np.array([A[f"p{k}"][0] for k in range(len(paths))])
    A["paths_px"] = np.vstack([A[f"p{k}"] for k in range(len(paths))])
    spec = dict(render=dict(w=1200, h=950, samples=28), camera=dict(loc=[-7.5, -8.5, 8.0], target=[0, 0, 0.6], lens=40),
                floor=zf, materials=mats, meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")],
                tubes=tubes, spheres=spheres, anchors=dict(ticks="ticks", fps="fps", start="start", paths_px="paths_px"), **LIGHT)
    imgA, ancA = BR.render(spec, A, "ch12_energy3d_sym")
    # --- render (b): the caveat, asymmetric E–I network in STM form
    da = K.loaddata("ch12_asym")
    t, ue, ui, Ltr = da["t"], da["ue"], da["ui"], da["L"]
    keep = t > 30
    t, ue, ui, Ltr = t[keep], ue[keep], ui[keep], Ltr[keep]
    S = lambda x, a, th: 1 / (1 + np.exp(-a * (x - th))) - 1 / (1 + np.exp(a * th))
    Wm = np.array([[16, -12], [15, -3]], float); Ws = 0.5 * (Wm + Wm.T)

    def Lsym(xe, xi):
        fe, fi = S(xe, 1.3, 4), S(xi, 2, 3.7)
        return -0.5 * (Ws[0, 0] * fe * fe + 2 * Ws[0, 1] * fe * fi + Ws[1, 1] * fi * fi) - 1.25 * fe
    print(f"[check] caveat: L_sym recomputed vs stored along the cycle: max diff {np.abs(Lsym(ue, ui) - Ltr).max():.1e}")
    # one period from successive maxima of ue
    pk = np.where((ue[1:-1] > ue[:-2]) & (ue[1:-1] >= ue[2:]))[0] + 1
    i0, i1 = pk[-3], pk[-2]
    Lc = Lsym(ue[i0:i1 + 1], ui[i0:i1 + 1])
    up = np.clip(np.diff(Lc), 0, None).sum()
    print(f"[check] caveat: period {t[i1] - t[i0]:.3f}; loop integral of dL = {Lc[-1] - Lc[0]:.1e}; L climbs {up:.3f} and falls "
          f"{up - (Lc[-1] - Lc[0]):.3f} each period (range {Lc.min():.3f} .. {Lc.max():.3f})")
    xe = np.linspace(0.3, 5.4, 161); xi_ = np.linspace(0.0, 5.3, 161)
    XE, XI = np.meshgrid(xe, xi_)
    Lg = Lsym(XE, XI)
    SX2, SZ2 = 0.75, 0.45
    c0 = np.array([2.85, 2.65])
    V, F, C = surface_mesh((XE - c0[0]) * SX2, (XI - c0[1]) * SX2, (Lg - Lg.min()) * SZ2, plt.get_cmap("Blues_r"), 0, (Lg.max() - Lg.min()) * SZ2)
    cyc = np.c_[(ue[i0:i1 + 1] - c0[0]) * SX2, (ui[i0:i1 + 1] - c0[1]) * SX2, (Lc - Lg.min()) * SZ2 + 0.05]
    dz = np.diff(cyc[:, 2])
    A2 = dict(sv=V, sf=F, sc=C)
    # split the loop into uphill (magenta) and downhill (teal) runs
    tubes2 = []
    sgn = np.sign(dz); start = 0
    for k in range(1, len(sgn) + 1):
        if k == len(sgn) or sgn[k] != sgn[start]:
            key = f"seg{len(tubes2)}"
            A2[key] = cyc[start:k + 1]
            tubes2.append(dict(name=key, pts=key, radius=0.05, mat="upm" if sgn[start] > 0 else "dnm"))
            start = k
    kb = int(np.argmax(np.where(dz > 0, dz, 0)))      # ball on the steepest uphill stretch
    A2["ballpt"] = cyc[kb:kb + 1]
    A2["cyc"] = cyc
    A2["ticks"] = np.array([[(5.4 - c0[0]) * SX2 + 0.3, (0 - c0[1]) * SX2, -0.3], [(0.3 - c0[0]) * SX2, (5.3 - c0[1]) * SX2 + 0.3, -0.3]])
    spec2 = dict(render=dict(w=1200, h=950, samples=28), camera=dict(loc=[-7.5, -8.5, 8.0], target=[0, 0, 0.6], lens=40),
                 floor=-0.3, materials=dict(surf=dict(vcol=True, rough=0.45), upm=dict(color=K.ACC2, rough=0.35),
                                            dnm=dict(color=K.ACC, rough=0.35), ball=dict(color=K.ORANGE, rough=0.25)),
                 meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")], tubes=tubes2,
                 spheres=[dict(name="ball", at=(cyc[kb] + np.array([0, 0, 0.13])).tolist(), radius=0.14, mat="ball")],
                 anchors=dict(ticks="ticks", ballpt="ballpt", cyc="cyc"), **LIGHT)
    imgB, ancB = BR.render(spec2, A2, "ch12_energy3d_asym")
    K.savedata("ch12_energy3d", paths_px=ancA["paths_px"], npath=np.array([len(p) for p in paths]), img_hw=np.array(imgA.shape[:2]),
               cyc_px=ancB["cyc"], cyc_L=Lc, cyc_t=t[i0:i1 + 1] - t[i0], up=np.array(up))
    boxA = BR.crop_box(imgA, pad=40); boxB = BR.crop_box(imgB, pad=40)

    def lab(ax, anc, box, names, ink):
        off = np.array([box[0], box[2]])
        a = anc["ticks"] - off
        ax.text(*a[0], names[0], color=ink, fontsize=11, ha="left", va="top")
        ax.text(*a[1], names[1], color=ink, fontsize=11, ha="left", va="bottom")
    fig, axs = plt.subplots(1, 2, figsize=(12.8, 5.6))
    compose_img(axs[0], imgA, boxA, BR.LIGHT_BG); lab(axs[0], ancA, boxA, ("$u_1$", "$u_2$"), K.INK)
    axs[0].set_title("symmetric weights: every path runs downhill (XPP)")
    compose_img(axs[1], imgB, boxB, BR.LIGHT_BG); lab(axs[1], ancB, boxB, ("$s_E$", "$s_I$"), K.INK)
    axs[1].set_title("asymmetric E–I loop: the cycle climbs (magenta) and falls (teal)")
    fig.tight_layout()
    K.save(fig, "ch12_energy3d", wide=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for img, anc, box, names, tag in ((imgA, ancA, boxA, ("$u_1$", "$u_2$"), "sym"), (imgB, ancB, boxB, ("$s_E$", "$s_I$"), "asym")):
        fig, ax = plt.subplots(figsize=(6.4, 6.4 * (box[3] - box[2]) / (box[1] - box[0])))
        fig.patch.set_facecolor(BR.DARK_BG)
        compose_img(ax, img, box, BR.DARK_BG); lab(ax, anc, box, names, "#e8e8e8")
        fig.savefig(OUT / f"ch12_energy3d_{tag}_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        BR.save_png(BR.over(img, BR.DARK_BG), OUT / f"ch12_energy3d_{tag}_dark_raw.png")


# ---------------------------------------------------------------- (2) quasi-potential stretched along time
def quasi():
    d = K.loaddata("ch15_switch")
    a, Phi, r, dPhi = d["a"], d["Phi"], d["roots"], float(d["dPhi"])
    t40, a40 = d["t40"], d["a40"]
    # stationary points of Phi are the roots of F: Phi' = -2 F/G
    dP = np.gradient(Phi, a)
    ext = a[np.where(np.diff(np.sign(dP)) != 0)[0]]
    print(f"[check] stationary points of Phi at a = {np.round(ext, 4)}; roots of F (15.2): {np.round(r, 4)}")
    i0, i1, i2 = (np.argmin(abs(a - x)) for x in r)
    print(f"[check] barrier Phi(saddle) - Phi(low well) = {Phi[i1] - Phi[i0]:.4f} (stored dPhi {dPhi:.4f}); "
          f"high well {Phi[i2] - Phi[i0]:+.4f} relative to the low well")
    hi = a40 > r[1]
    print(f"[check] N = 40 Langevin trace: fraction of time above the ridge {hi.mean():.3f} over t = 0..{t40[-1]:.0f}")
    amax = 0.6
    sel = a <= amax
    aa, PP = a[sel][::12], Phi[sel][::12]
    tt = np.linspace(0, 400, 241)
    SA, ST, SZ = 9.0, 0.022, 28.0
    AA, TT = np.meshgrid(aa, tt)
    Z = np.tile(PP, (len(tt), 1))
    zcap = 0.16
    Zc = np.minimum(Z, zcap)
    X, Y = (AA - 0.3) * SA, (TT - 200) * ST
    V, F, C = surface_mesh(X, Y, Zc * SZ, plt.get_cmap("Blues_r"), 0, zcap * SZ)
    A = dict(sv=V, sf=F, sc=C)
    k = np.arange(0, len(t40), 2)
    ph = np.interp(a40[k], a, Phi)
    A["tr"] = np.c_[(a40[k] - 0.3) * SA, (t40[k] - 200) * ST, np.minimum(ph, zcap) * SZ + 0.06]
    for j, x in enumerate(r):
        pz = np.interp(x, a, Phi) * SZ + 0.03
        A[f"r{j}"] = np.c_[np.full(2, (x - 0.3) * SA), [(0 - 200) * ST, (400 - 200) * ST], np.full(2, pz)]
    pz = lambda x: float(np.interp(x, a, Phi)) * SZ
    A["lab"] = np.array([[(r[0] - 0.3) * SA, -200 * ST, pz(r[0])], [(r[1] - 0.3) * SA, -200 * ST, pz(r[1]) + 0.5],
                         [(r[2] - 0.3) * SA, -200 * ST, pz(r[2])], [(amax - 0.3) * SA + 0.2, -200 * ST, pz(amax)],
                         [(0.0 - 0.3) * SA - 0.2, 0, pz(0.0)]])
    spec = dict(render=dict(w=1400, h=900, samples=28), camera=dict(loc=[-3.0, -12.5, 7.5], target=[0.2, 0.6, 0.5], lens=42),
                floor=-0.05, materials=dict(surf=dict(vcol=True, rough=0.45), tr=dict(color=K.ACC2, rough=0.35),
                                            well=dict(color=K.ACC, rough=0.4), ridge=dict(color="#555555", rough=0.4),
                                            ball=dict(color=K.ORANGE, rough=0.25)),
                meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")],
                tubes=[dict(name="tr", pts="tr", radius=0.025, mat="tr"), dict(name="r0", pts="r0", radius=0.03, mat="well"),
                       dict(name="r1", pts="r1", radius=0.03, mat="ridge"), dict(name="r2", pts="r2", radius=0.03, mat="well")],
                spheres=[dict(name="ball", at=(A["tr"][-1] + np.array([0, 0, 0.12])).tolist(), radius=0.13, mat="ball")],
                anchors=dict(lab="lab", tr="tr"), **LIGHT)
    img, anc = BR.render(spec, A, "ch15_quasi3d")
    box = BR.crop_box(img, pad=60); off = np.array([box[0], box[2]])

    def comp(dark):
        bg = BR.DARK_BG if dark else BR.LIGHT_BG; ink = "#e8e8e8" if dark else K.INK
        fig, ax = plt.subplots(figsize=(8.4, 8.4 * (box[3] - box[2]) / (box[1] - box[0])))
        fig.patch.set_facecolor(bg)
        compose_img(ax, img, box, bg)
        L = anc["lab"] - off
        bb = dict(boxstyle="round,pad=0.2", fc=bg, ec="none", alpha=0.8)
        ax.text(*L[0] + [0, 18], "low state", color=ink, fontsize=10.5, ha="center", va="top", bbox=bb)
        ax.text(*L[1], "ridge (saddle)", color=ink, fontsize=10.5, ha="center", va="bottom", bbox=bb)
        ax.text(*L[2] + [0, 18], "high state", color=ink, fontsize=10.5, ha="center", va="top", bbox=bb)
        ax.text(*L[3], "fraction active $a$", color=ink, fontsize=11, ha="left", va="center", bbox=bb)
        ax.text(*L[4], "time $t$ (0 to 400,\nfront to back)", color=ink, fontsize=11, ha="right", va="center", bbox=bb)
        return fig
    fig = comp(False)
    fig.axes[0].set_title("the quasi-potential $\\Phi(a)$ stretched along time, with the $N = 40$ Langevin path (XPP)")
    K.save(fig, "ch15_quasi3d")
    OUT.mkdir(parents=True, exist_ok=True)
    fig = comp(True); fig.savefig(OUT / "ch15_quasi3d_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.03); plt.close(fig)
    BR.save_png(BR.over(img, BR.DARK_BG), OUT / "ch15_quasi3d_dark_raw.png")
    K.savedata("ch15_quasi3d", tr_px=anc["tr"], img_hw=np.array(img.shape[:2]))


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["energy", "quasi"]):
        globals()[w]()
