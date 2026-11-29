"""Addition (item 3): the cusp surface of one population, rendered in Blender.

Steady states a* of  tau a' = -a + f(w a + I),  f logistic (beta = 1, theta = 5), over the (I, w) plane.
The surface is exact: for each (a, w), I(a, w) = theta + logit(a)/beta - w a (no simulation).
Stable where w beta a (1 - a) < 1; folds where w f'(w a + I) = 1, i.e. a = (1 +- sqrt(1 - 4/(w beta)))/2.
The fold curves are checked against the two-parameter AUTO continuation saved by ch03_figs.py (ch03_cusp.npz),
the hysteresis path is the XPP slow ramp at w = 10 (ch03_ramp.npz).

Run (Blender 4.5 headless is called from here; the figkit manifest is shared, so lock it):
    flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add03_cusp.py
Outputs: book figure ch03_cusp3d (.svg/.png), data ch03_cusp3d.npz (surface, folds, projected ramp path for the deck),
dark deck still rendered-anims/wilson-cowan/data/blender/ch03_cusp3d_dark.png.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts" / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K
import blendrun as BR

BETA, TH = 1.0, 5.0
IMIN, IMAX, WMIN, WMAX = -8.0, 7.0, 2.0, 12.0
SX, SY, SZ, I0, W0 = 0.6, 0.6, 3.6, -0.5, 7.0
ZFLOOR = -0.9
OUT = K.DATA / "blender"


def f(x):
    return 1 / (1 + np.exp(-BETA * (x - TH)))


def I_of(a, w):
    return TH + np.log(a / (1 - a)) / BETA - w * a


def I_of_z(z, w):          # z = logit(a)
    return TH + z / BETA - w / (1 + np.exp(-z))


def world(I, w, a):
    return np.stack([(np.asarray(I) - I0) * SX, (np.asarray(w) - W0) * SY, np.asarray(a) * SZ], -1)


def folds(w):
    """Fold activities a_-(w) <= a_+(w) (equal to 1/2 at the cusp, NaN below it)."""
    d = 1 - 4 / (w * BETA)
    s = np.sqrt(np.where(d >= 0, d, np.nan))
    return 0.5 * (1 - s), 0.5 * (1 + s)


def solve_z(target, w, zlo, zhi, increasing=True):
    """Bisection for I_of_z(z, w) = target on [zlo, zhi] (monotone there)."""
    for _ in range(80):
        zm = 0.5 * (zlo + zhi)
        up = I_of_z(zm, w) > target
        if up == increasing:
            zhi = zm
        else:
            zlo = zm
    return 0.5 * (zlo + zhi)


def sheets(nw=181, ns=240):
    """Three sheets (lower stable, middle unstable, upper stable) as vertex grids, cut exactly at the folds and at
    the I-window. Parametrised by logit(a) so that spacing in I is even near the window edges."""
    ws = np.linspace(WMIN, WMAX, nw)
    lo, mid, hi = [], [], []
    s = np.linspace(0, 1, ns)
    for w in ws:
        am, ap = folds(w)
        if np.isnan(am):
            am = ap = 0.5
        zm, zp = np.log(am / (1 - am)), np.log(ap / (1 - ap))
        # lower sheet: from I = IMIN up to the lower fold (I increasing in z there)
        z0 = solve_z(IMIN, w, -40, zm, True)
        zz = z0 + (zm - z0) * (1 - (1 - s) ** 1.6)          # cluster towards the fold
        lo.append(np.c_[I_of_z(zz, w), np.full(ns, w), 1 / (1 + np.exp(-zz))])
        # upper sheet: from the upper fold to I = IMAX
        z1 = solve_z(IMAX, w, zp, 40, True)
        zz = zp + (z1 - zp) * s ** 1.6
        hi.append(np.c_[I_of_z(zz, w), np.full(ns, w), 1 / (1 + np.exp(-zz))])
        zz = zm + (zp - zm) * s                                # middle sheet: between the folds
        mid.append(np.c_[I_of_z(zz, w), np.full(ns, w), 1 / (1 + np.exp(-zz))])
    return [np.array(x) for x in (lo, mid, hi)], ws


def grid_mesh(G):
    nr, nc, _ = G.shape
    V = world(G[..., 0], G[..., 1], G[..., 2]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing="ij")
    Fc = np.stack([i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j], -1).reshape(-1, 4)
    # drop degenerate quads (the middle sheet has zero width below the cusp)
    P = V[Fc]
    area = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1)
    return V, Fc[area > 1e-9]


def checks():
    d = K.loaddata("ch03_cusp")
    pts = d["pts"]
    sel = (pts[:, 1] <= WMAX + 2) & (pts[:, 1] >= 4.0)
    p = pts[sel]
    am, ap = folds(p[:, 1])
    err = np.minimum(abs(p[:, 0] - I_of(am, p[:, 1])), abs(p[:, 0] - I_of(ap, p[:, 1])))
    # analytic fold condition along the analytic fold curves
    wg = np.linspace(4.0001, WMAX, 400)
    res = []
    for a in folds(wg):
        I = I_of(a, wg)
        x = wg * a + I
        res.append(np.max(abs(wg * BETA * f(x) * (1 - f(x)) - 1)))
    print(f"[check] AUTO fold points with 4 <= w <= {WMAX + 2}: {len(p)}; max |I_AUTO - I_analytic| = {err.max():.2e}")
    print(f"[check] max |w f'(w a + I) - 1| on the analytic fold curves = {max(res):.2e}")
    print(f"[check] smallest w on the AUTO fold curve = {pts[:, 1].min():.4f} (cusp 4/beta = {4 / BETA}); "
          f"I there = {pts[np.argmin(pts[:, 1]), 0]:.4f} (theta - 2 = {TH - 2})")
    for w in (6.0, 10.0, 12.0):
        am, ap = folds(w)
        print(f"[check] w = {w}: folds at I = {I_of(am, w):.4f} (a = {am:.4f}) and I = {I_of(ap, w):.4f} (a = {ap:.4f})")
    return err.max(), max(res), pts[:, 1].min()


def build():
    errA, resF, wmin = checks()
    (lo, mid, hi), ws = sheets()
    A = {}
    for k, G in (("lo", lo), ("mid", mid), ("hi", hi)):
        A[f"{k}_v"], A[f"{k}_f"] = grid_mesh(G)
    # fold curves on the surface and their projection on the floor
    wf = np.linspace(4.0, WMAX, 300)
    am, ap = folds(wf)
    am[0] = ap[0] = 0.5
    Ifm, Ifp = I_of(am, wf), I_of(ap, wf)
    fold3 = np.r_[world(Ifm[::-1], wf[::-1], am[::-1]), world(Ifp, wf, ap)]
    proj = fold3.copy(); proj[:, 2] = ZFLOOR + 0.02
    A["fold"], A["proj"] = fold3 + np.array([0, 0, 0.01]), proj
    # wedge fill on the floor (bistable region)
    nwf = len(wf)
    Vw = np.r_[world(Ifm, wf, 0 * wf), world(Ifp, wf, 0 * wf)]; Vw[:, 2] = ZFLOOR + 0.008
    Fw = np.array([[k, k + 1, nwf + k + 1, nwf + k] for k in range(nwf - 1)])
    A["wedge_v"], A["wedge_f"] = Vw, Fw
    # hysteresis path: the XPP slow ramp at w = 10 (ch03_ramp.npz), up then down
    r = K.loaddata("ch03_ramp")
    I_, A_, t_ = r["I"], r["a"] if "a" in r else r["A"], r["t"]
    k = np.arange(0, len(I_), 10)
    path = world(I_[k], np.full(len(k), 10.0), A_[k]) + np.array([0, -0.04, 0.045])
    up = t_[k] < 500
    A["ramp_up"], A["ramp_dn"] = path[up], path[~up]
    # axis frame on the floor
    c00 = world(IMIN, WMIN, 0); c10 = world(IMAX, WMIN, 0); c01 = world(IMIN, WMAX, 0)
    for c in (c00, c10, c01):
        c[2] = ZFLOOR
    A["ax_I"] = np.array([c00, c10]); A["ax_w"] = np.array([c00, c01])
    top = c01.copy(); top[2] = SZ
    A["ax_a"] = np.array([c01, top])
    # anchors for labels
    A["tick_I"] = np.array([world(I, WMIN, 0) for I in (-8, -4, 0, 4)]) + np.array([0, 0, ZFLOOR])
    A["tick_w"] = np.array([world(IMIN, w, 0) for w in (2, 4, 8, 12)]) + np.array([0, 0, ZFLOOR])
    A["tick_a"] = np.array([[*world(IMIN, WMAX, 0)[:2], z * SZ] for z in (0, 0.5, 1)])
    A["cusp"] = world(3.0, 4.0, 0.5)[None]
    A["cuspfloor"] = np.array([[*world(3.0, 4.0, 0)[:2], ZFLOOR]])
    A["wedgemid"] = np.array([[*world(0.0, 10.5, 0)[:2], ZFLOOR]])
    A["path"] = path
    A["pathdir"] = path[::-1] if False else path
    labels = {"I": world(-0.5, WMIN, 0) + np.array([0, -1.5, ZFLOOR]),
              "w": world(IMIN, 7, 0) + np.array([-1.6, 0, ZFLOOR]),
              "a": world(IMIN, WMAX, 1.1)}
    A["lab"] = np.array([labels["I"], labels["w"], labels["a"]])
    spec = dict(
        render=dict(w=1250, h=900, samples=16),
        camera=dict(loc=[-8.0, -13.0, 11.0], target=[0.2, 0.3, 0.6], lens=46),
        sun=[dict(rot=[38, 8, -35], strength=2.6, angle=10)],
        area=[dict(loc=[6, -8, 10], target=[0, 0, 0], power=900, size=10)],
        floor=ZFLOOR - 0.01,
        materials=dict(lo=dict(color="#7fa8d8", alpha=0.62, rough=0.42), hi=dict(color="#f2b36b", rough=0.42),
                       mid=dict(color="#c9ced6", alpha=0.42, rough=0.3), fold=dict(color=K.ACC2, rough=0.35),
                       wedge=dict(color="#e7a3c3", rough=0.9), path=dict(color=K.ACC, rough=0.3, emission=0.25),
                       axis=dict(color="#59626d", rough=0.6)),
        meshes=[dict(name="lo", verts="lo_v", faces="lo_f", mat="lo"), dict(name="hi", verts="hi_v", faces="hi_f", mat="hi"),
                dict(name="mid", verts="mid_v", faces="mid_f", mat="mid"),
                dict(name="wedge", verts="wedge_v", faces="wedge_f", mat="wedge", smooth=False)],
        tubes=[dict(name="fold", pts="fold", radius=0.045, mat="fold"), dict(name="proj", pts="proj", radius=0.035, mat="fold"),
               dict(name="up", pts="ramp_up", radius=0.035, mat="path"), dict(name="dn", pts="ramp_dn", radius=0.035, mat="path"),
               dict(name="axI", pts="ax_I", radius=0.018, mat="axis"), dict(name="axw", pts="ax_w", radius=0.018, mat="axis"),
               dict(name="axa", pts="ax_a", radius=0.018, mat="axis")],
        spheres=[dict(name="cusp", at=A["cusp"][0].tolist(), radius=0.09, mat="fold")],
        anchors=dict(tick_I="tick_I", tick_w="tick_w", tick_a="tick_a", cusp="cusp", cuspfloor="cuspfloor", wedgemid="wedgemid", lab="lab", path="path"),
    )
    img, anc = BR.render(spec, A, "ch03_cusp3d")
    return img, anc, (errA, resF, wmin), A


def compose(img, anc, dark=False):
    bg = BR.DARK_BG if dark else BR.LIGHT_BG
    ink = "#e8e8e8" if dark else K.INK
    x0, x1, y0, y1 = BR.crop_box(img, pad=90)
    sub = img[y0:y1, x0:x1]
    fig, ax = plt.subplots(figsize=(7.6, 7.6 * (y1 - y0) / (x1 - x0)))
    fig.patch.set_facecolor(bg)
    ax.imshow(BR.over(sub, bg), interpolation="lanczos")
    ax.set_axis_off(); ax.set_facecolor(bg)
    P = lambda k: anc[k] - np.array([x0, y0])
    fs = 11
    for (x, y), lab in zip(P("tick_I"), ("$-8$", "$-4$", "$0$", "$4$")):
        ax.text(x, y + 28, lab, color=ink, fontsize=fs - 1, ha="center", va="top")
    for (x, y), lab in zip(P("tick_w"), ("2", "4", "8", "12")):
        ax.text(x - 22, y + 4, lab, color=ink, fontsize=fs - 1, ha="right", va="center")
    for (x, y), lab in zip(P("tick_a"), ("0", "0.5", "1")):
        ax.text(x - 16, y, lab, color=ink, fontsize=fs - 1, ha="right", va="center")
    (xI, yI), (xw, yw), (xa, ya) = P("lab")
    ax.text(xI, yI, "input $I$", color=ink, fontsize=fs + 1, ha="center", va="center")
    tw = P("tick_w")
    ang = np.degrees(np.arctan2(-(tw[-1, 1] - tw[0, 1]), tw[-1, 0] - tw[0, 0]))
    ang = (ang + 90) % 180 - 90
    ax.text(xw, yw, "recurrent weight $w$", color=ink, fontsize=fs + 1, ha="center", va="center", rotation=ang)
    ax.text(xa, ya, "steady state $a^*$", color=ink, fontsize=fs + 1, ha="center", va="bottom")
    cx, cy = P("cusp")[0]
    # label in the empty upper-right corner, off the bright surface (readable in light and dark themes)
    ax.annotate("cusp $w = 4/\\beta$, $I = \\theta - 2$", xy=(cx, cy), xytext=(0.80, 0.94), textcoords="axes fraction",
                ha="center", va="top", color=ink, fontsize=fs, arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
    fx, fy = P("wedgemid")[0]
    ax.annotate("bistable wedge of Fig. 3.5\n(the folds projected)", xy=(fx, fy), xytext=(fx + 330, fy + 150), color=K.ACC2 if not dark else "#e0559a",
                fontsize=fs, arrowprops=dict(arrowstyle="-", color=K.ACC2 if not dark else "#e0559a", lw=0.8))
    pth = P("path")
    col = K.ACC if not dark else "#2ec4c9"
    nn = len(pth)
    for fr in (0.12, 0.36, 0.62, 0.86):
        q = int(fr * nn)
        ax.annotate("", xy=pth[q + 3], xytext=pth[q - 3], arrowprops=dict(arrowstyle="-|>", color=col, lw=0, mutation_scale=16))
    j = len(pth) // 2 - 30
    ax.annotate("XPP slow ramp, $w = 10$", xy=pth[int(0.18 * len(pth))], xytext=(pth[int(0.18 * len(pth))][0] - 330, pth[int(0.18 * len(pth))][1] + 120),
                color=K.ACC if not dark else "#2ec4c9", fontsize=fs, arrowprops=dict(arrowstyle="-", color=K.ACC if not dark else "#2ec4c9", lw=0.8))
    return fig, ax


def main():
    img, anc, chk, A = build()
    fig, ax = compose(img, anc)
    ax.set_title("the cusp surface: steady states over the $(I, w)$ plane", color=K.INK)
    K.save(fig, "ch03_cusp3d")
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = compose(img, anc, dark=True)
    fig.savefig(OUT / "ch03_cusp3d_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    BR.save_png(BR.over(img, BR.DARK_BG), OUT / "ch03_cusp3d_dark_raw.png")
    K.savedata("ch03_cusp3d", path_px=anc["path"], img_hw=np.array(img.shape[:2]), checks=np.array(chk),
               fold=A["fold"], ramp_up=A["ramp_up"], ramp_dn=A["ramp_dn"])


if __name__ == "__main__":
    main()
