"""Addition (item 9): the asymptotic phase of the Wilson–Cowan oscillator lifted to a height: a screw surface
(helicoid) whose axis is the unstable focus. Rendered in Blender from the 161 x 161 XPP phase grid of ch07_phase.

The phase theta in [0, 1) is multivalued once lifted: the surface is the union of the sheets z = (theta + n) H.
Built on a polar grid about the focus: theta is interpolated through (cos 2 pi theta, sin 2 pi theta), each quad is
unwrapped locally (neighbouring values differ by < 1/2 everywhere outside a small disc round the focus, checked), and
emitted at heights n = 0 .. NSHEET-1, which glues the sheets into one continuous screw.

Checks printed: (1) horizontal slices of the lifted surface at z = (c + n) H lie on the isochrons of ch07_phase
(distance to the matplotlib isochron curves); (2) the lifted limit cycle climbs exactly one period per turn round the
axis; (3) the PRC read off the surface, d theta/dE and d theta/dI on the cycle, matches the XPP adjoint PRC.

Run:  flock /tmp/figkit-wc.lock .venv/bin/python scripts/wilson-cowan/figs/add09_helicoid.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts" / "simmcp" / "additions"))
sys.path.append(str(ROOT / "scripts" / "isochron"))   # iso_lib only (it has its own figkit: keep it last)
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
import figkit as K
import blendrun as BR

S, H, NSHEET = 22.0, 1.6, 2           # plane scale, height per period, turns of the screw drawn
DRIB = 0.40                           # ribbon half-width, in periods of phase, about the lifted cycle
R0, RMAX = 0.014, 0.19                # excluded disc round the focus, outer radius (data units)
OUT = K.DATA / "blender"
wrap = lambda x: (x + 0.5) % 1 - 0.5


def load():
    d = K.loaddata("ch07_phase")
    c = K.loaddata("ch07_cycle")
    return d, c["eq"]


def interp_phase(d):
    xs, ys, th = d["xs"], d["ys"], d["th"]
    C = RegularGridInterpolator((ys, xs), np.cos(2 * np.pi * th))
    Sn = RegularGridInterpolator((ys, xs), np.sin(2 * np.pi * th))
    return lambda E, I: (np.arctan2(Sn(np.c_[I, E]), C(np.c_[I, E])) / (2 * np.pi)) % 1


def polar_grid(d, eq, nr=150, nphi=360):
    """Points (E, I) on a polar grid round the focus, radius limited by RMAX and by the data box [0, 0.5]^2."""
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    u = np.c_[np.cos(phi), np.sin(phi)]
    lo, hi = d["xs"][0] + 1e-9, d["xs"][-1] - 1e-9
    rmax = np.full(nphi, RMAX)
    for k in range(2):
        with np.errstate(divide="ignore"):
            t1 = np.where(u[:, k] < 0, (lo - eq[k]) / u[:, k], np.inf)
            t2 = np.where(u[:, k] > 0, (hi - eq[k]) / u[:, k], np.inf)
        rmax = np.minimum(rmax, np.minimum(t1, t2))
    s = np.linspace(0, 1, nr)[:, None]
    r = R0 + (rmax[None, :] - R0) * s ** 1.15
    E = eq[0] + r * u[None, :, 0]
    I = eq[1] + r * u[None, :, 1]
    return E, I


def lift(E, I, th):
    """Quads of the periodic polar grid, unwrapped locally and stacked NSHEET times -> (V, F, phase per vertex)."""
    nr, nphi = E.shape
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nphi), indexing="ij")
    jn = (j + 1) % nphi
    q = np.stack([i * nphi + j, i * nphi + jn, (i + 1) * nphi + jn, (i + 1) * nphi + j], -1).reshape(-1, 4)
    T = th.ravel()[q]
    loc = T[:, :1] + np.c_[np.zeros(len(T)), wrap(T[:, 1:] - T[:, :1])]
    bad = np.abs(wrap(np.diff(np.c_[loc, loc[:, :1]], axis=1))).max(1) > 0.45
    xy = np.c_[E.ravel(), I.ravel()][q]
    V, F, P = [], [], []
    base = 0
    for n in range(NSHEET):
        z = (loc + n) * H
        keep = (~bad) & (z.min(1) >= 0) & (z.max(1) <= NSHEET * H)
        # also keep quads that straddle the top/bottom by clipping heights (tiny slivers)
        keep = (~bad)
        v = np.c_[xy[keep].reshape(-1, 2), z[keep].reshape(-1, 1)]
        V.append(v); P.append((loc[keep] + n).reshape(-1))
        F.append(np.arange(len(v)).reshape(-1, 4) + base)
        base += len(v)
    V, F, P = np.vstack(V), np.vstack(F), np.concatenate(P)
    # merge duplicate vertices (same grid point and same lifted height)
    key = np.round(np.c_[V[:, :2] * 1e6, P * 1e5]).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return V[idx], inv.ravel()[F], P[idx], bad.sum()


def ribbon(d, eq, ph, nr=280, nphi=480):
    """The screw surface near the cycle. On a polar grid round the focus the phase is unwrapped along each ray,
    starting from the cycle, and the cycle's own phase is unwrapped along the polar angle; points whose lifted phase
    is within DRIB periods of the cycle's are kept. Returns E, I, lifted phase (nr, nphi+1; last column = first
    column one turn on), the keep mask, the cycle's lifted phase per column and the climb per turn (+-1)."""
    X = d["X"]
    ang_c = np.arctan2(X[:, 1] - eq[1], X[:, 0] - eq[0]); rad_c = np.hypot(X[:, 0] - eq[0], X[:, 1] - eq[1])
    o = np.argsort(ang_c)
    phi = np.linspace(-np.pi, np.pi, nphi, endpoint=False)
    rc = np.interp(phi, ang_c[o], rad_c[o], period=2 * np.pi)
    E, I = polar_grid(d, eq, nr=nr, nphi=nphi)          # polar_grid uses phi in [0, 2 pi): rebuild for this phi
    u = np.c_[np.cos(phi), np.sin(phi)]
    lo, hi = d["xs"][0] + 1e-9, d["xs"][-1] - 1e-9
    rmax = np.full(nphi, RMAX)
    for k in range(2):
        with np.errstate(divide="ignore"):
            t1 = np.where(u[:, k] < 0, (lo - eq[k]) / u[:, k], np.inf)
            t2 = np.where(u[:, k] > 0, (hi - eq[k]) / u[:, k], np.inf)
        rmax = np.minimum(rmax, np.minimum(t1, t2))
    r = R0 + (rmax[None, :] - R0) * np.linspace(0, 1, nr)[:, None]
    E = eq[0] + r * u[None, :, 0]; I = eq[1] + r * u[None, :, 1]
    th = ph(E.ravel(), I.ravel()).reshape(E.shape)
    thc = ph(eq[0] + rc * u[:, 0], eq[1] + rc * u[:, 1])
    base = thc[0] + np.r_[0, np.cumsum(wrap(np.diff(thc)))]
    turn = base[-1] + wrap(thc[0] - thc[-1]) - base[0]        # +-1: phase gained over one turn of the angle
    L = np.empty_like(th)
    for j in range(nphi):
        ic = int(np.argmin(abs(r[:, j] - rc[j])))
        col = th[ic, j] + np.r_[0, np.cumsum(wrap(np.diff(th[:, j])))]
        col -= col[ic] - th[ic, j]
        col += np.round(base[j] - th[ic, j])
        L[:, j] = col
    E = np.c_[E, E[:, :1]]; I = np.c_[I, I[:, :1]]; L = np.c_[L, L[:, :1] + turn]; base = np.r_[base, base[0] + turn]
    keep = np.abs(L - base[None, :]) <= DRIB
    return E, I, L, keep, base, turn


def to_world(E, I, z, eq):
    return np.c_[(np.asarray(E) - eq[0]) * S, (np.asarray(I) - eq[1]) * S, z]


def checks(d, eq, ph):
    import iso_lib as IL
    xs, ys, th, X, T = d["xs"], d["ys"], d["th"], d["X"], float(d["T"])
    n = len(X)
    # (2) the lifted cycle: one period per turn
    thc = ph(X[:, 0], X[:, 1])
    un = np.unwrap(2 * np.pi * np.r_[thc, thc[:1]]) / (2 * np.pi)
    climb = un[-1] - un[0]
    ang = np.unwrap(np.arctan2(np.r_[X[:, 1], X[:1, 1]] - eq[1], np.r_[X[:, 0], X[:1, 0]] - eq[0]))
    turns = (ang[-1] - ang[0]) / (2 * np.pi)
    lag = np.max(np.abs(wrap(thc - np.arange(n) / n)))
    print(f"[check] lifted cycle: phase climbs {climb:.4f} periods while turning {turns:.4f} times round the focus;"
          f" max |theta(X_j) - j/n| = {lag:.4f}")
    # (1) slices: contour of the lifted polar surface vs the Cartesian isochron curves of ch07_phase
    curves = IL.isochron_curves(xs, ys, th, np.arange(8) / 8)
    E, I = polar_grid(d, eq, nr=150, nphi=360)
    thp = ph(E.ravel(), I.ravel()).reshape(E.shape)
    dmax, dmed = [], []
    fig, ax = plt.subplots()
    for c, segs in curves.items():
        ref = np.vstack(segs)
        s_ = np.sin(2 * np.pi * (thp - c)); co = np.cos(2 * np.pi * (thp - c))
        cs = ax.contour(E, I, s_, levels=[0.0])
        pts = []
        for p in cs.allsegs[0]:
            if len(p) < 2:
                continue
            ok = np.cos(2 * np.pi * (ph(p[:, 0], p[:, 1]) - c)) > 0
            r = np.hypot(p[:, 0] - eq[0], p[:, 1] - eq[1])
            pts.append(p[ok & (r > 0.03)])
        pts = np.vstack(pts)
        dd = np.min(np.hypot(pts[:, None, 0] - ref[None, ::2, 0], pts[:, None, 1] - ref[None, ::2, 1]), axis=1)
        dmax.append(np.percentile(dd, 99)); dmed.append(np.median(dd))
    plt.close(fig)
    h = xs[1] - xs[0]
    print(f"[check] slices vs isochrons (r > 0.03): median distance {np.median(dmed):.2e}, 99th pct {max(dmax):.2e} "
          f"(grid spacing {h:.2e})")
    # (3) PRC from the surface slope on the cycle, vs the XPP adjoint
    gy, gx = np.gradient(np.unwrap(np.unwrap(2 * np.pi * th, axis=1), axis=0) / (2 * np.pi), ys, xs)
    # np.unwrap along both axes is not globally valid; use local wrapped differences instead
    dx = wrap(th[:, 2:] - th[:, :-2]) / (2 * h); dy = wrap(th[2:, :] - th[:-2, :]) / (2 * h)
    GX = RegularGridInterpolator((ys, xs[1:-1]), dx); GY = RegularGridInterpolator((ys[1:-1], xs), dy)
    ZE_s, ZI_s = GX(np.c_[X[:, 1], X[:, 0]]), GY(np.c_[X[:, 1], X[:, 0]])
    tz, ZE, ZI = d["tz"], d["ZE"], d["ZI"]
    ph_c = np.arange(n) / n
    ZEa, ZIa = np.interp(ph_c, tz, ZE), np.interp(ph_c, tz, ZI)
    rel = lambda a, b: np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2))
    print(f"[check] PRC from surface slope vs XPP adjoint: rel. rms error E {rel(ZE_s, ZEa):.3f}, I {rel(ZI_s, ZIa):.3f};"
          f" peaks surface {ZE_s.max():.2f}/{ZE_s.min():.2f}, adjoint {ZEa.max():.2f}/{ZEa.min():.2f}")
    return dict(climb=climb, turns=turns, lag=lag, slice_med=np.median(dmed), slice_p99=max(dmax),
                prcE=rel(ZE_s, ZEa), prcI=rel(ZI_s, ZIa), ZE_s=ZE_s, ZI_s=ZI_s, ZEa=ZEa, ZIa=ZIa, curves=curves)


def floor_texture(d, path, dark=False):
    """The 2-D figure on the floor: phase colour and the 8 isochrons, as a square image of [0, 0.5]^2."""
    import iso_lib as IL
    xs, ys, th, X = d["xs"], d["ys"], d["th"], d["X"]
    fig = plt.figure(figsize=(6, 6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.pcolormesh(xs, ys, th, cmap=K.CYCLIC, shading="auto", alpha=0.45)
    for c, segs in IL.isochron_curves(xs, ys, th, np.arange(8) / 8).items():
        for sg in segs:
            ax.plot(sg[:, 0], sg[:, 1], color=K.PHASE_CMAP(c), lw=1.6)
    ax.plot(X[:, 0], X[:, 1], color="k", lw=2.5)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(ys[0], ys[-1]); ax.set_axis_off()
    fig.savefig(path, facecolor="white"); plt.close(fig)


def build(chk_only=False):
    d, eq = load()
    ph = interp_phase(d)
    chk = checks(d, eq, ph)
    if chk_only:
        return chk
    E, I, Lf, keep, base, turn = ribbon(d, eq, ph)
    print(f"ribbon: phase gained per turn of the polar angle = {turn:+.0f}")
    zsgn = np.sign(turn)                       # draw the screw climbing upwards
    Z0 = (-base.min() if zsgn > 0 else base.max()) + DRIB + 0.15
    zf = lambda L: (zsgn * L + Z0)             # height in periods
    nr, nc = Lf.shape
    Vs, Fs, Ps = [], [], []
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing="ij")
    q = np.stack([i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j], -1).reshape(-1, 4)
    q = q[keep.ravel()[q].all(1)]
    for k in range(NSHEET):
        Lk = Lf + k * turn
        Vs.append(to_world(E.ravel(), I.ravel(), zf(Lk).ravel() * H, eq)); Ps.append(Lk.ravel())
        Fs.append(q + k * nr * nc)
    A = dict(sv=np.vstack(Vs), sf=np.vstack(Fs), sc=BR.cmap_lin(K.CYCLIC, np.concatenate(Ps) % 1))
    print(f"surface: {len(A['sv'])} vertices, {len(A['sf'])} quads")
    # isochrons = horizontal slices of the ribbon: contours of the lifted phase at c + k
    tubes = []
    fig_, ax_ = plt.subplots()
    Lm = np.where(keep, Lf, np.nan)
    for k in range(NSHEET):
        Lk = Lm + k * turn
        levs = np.arange(np.floor(np.nanmin(Lk) * 4), np.ceil(np.nanmax(Lk) * 4) + 1) / 4
        cs = ax_.contour(E, I, Lk, levels=levs)
        for lev, segs in zip(cs.levels, cs.allsegs):
            for m_, sg in enumerate(segs):
                if len(sg) < 3:
                    continue
                key = f"iso_{k}_{lev:.3f}_{m_}"
                A[key] = to_world(sg[:, 0], sg[:, 1], np.full(len(sg), zf(lev) * H + 0.015), eq)
                tubes.append(dict(name=key, pts=key, radius=0.04, mat=f"iso{int(round((lev % 1) * 8)) % 8}"))
    plt.close(fig_)
    # the lifted limit cycle: a helix climbing one period per turn (two turns shown, from z = 0.5 H)
    X = d["X"]; n = len(X)
    j = np.arange(2 * n + 1)
    thX = ph(X[:, 0], X[:, 1])
    Lx = thX[0] + np.r_[0, np.cumsum(wrap(np.diff(thX[j % n])))]       # lifted phase along two turns
    # put it on the ribbon: match the ribbon's lift at the first cycle point
    k0 = int(np.argmin(np.hypot(E - X[0, 0], I - X[0, 1])))
    Lx += np.round(Lf.ravel()[k0] - Lx[0])
    lo_, hi_ = min(base.min(), base.max() + (NSHEET - 1) * turn), max(base.min(), base.max() + (NSHEET - 1) * turn)
    on = (Lx >= lo_) & (Lx <= hi_)                                          # the part of the helix lying on the ribbon
    j = j[on]; Lx = Lx[on]
    hel = to_world(X[j % n, 0], X[j % n, 1], zf(Lx) * H + 0.03, eq)
    A["helix"] = hel
    A["axis"] = np.array([[0, 0, -0.35], [0, 0, (NSHEET + 1) * H + 0.5]])
    flo = to_world(X[:, 0], X[:, 1], np.full(n, -0.33), eq)
    A["cycfloor"] = np.r_[flo, flo[:1]]
    tex = str(BR.SCRATCH / "ch07_floor.png")
    floor_texture(d, tex)
    x0, y0 = (d["xs"][0] - eq[0]) * S, (d["ys"][0] - eq[1]) * S
    x1, y1 = (d["xs"][-1] - eq[0]) * S, (d["ys"][-1] - eq[1]) * S
    A["lab"] = np.array([[(x0 + x1) / 2, y0 - 0.8, -0.35], [x0 - 0.8, (y0 + y1) / 2, -0.35], [0, 0, (NSHEET + 1) * H + 0.55],
                         [hel[int(0.62 * len(hel)), 0], hel[int(0.62 * len(hel)), 1], hel[int(0.62 * len(hel)), 2]]])
    A["zt"] = np.array([[x0, y1, k * H] for k in range(NSHEET + 2)])
    mats = {f"iso{k}": dict(color="#%02x%02x%02x" % tuple(int(255 * v) for v in K.PHASE_CMAP(k / 8)[:3]), rough=0.4)
            for k in range(8)}
    mats.update(surf=dict(vcol=True, rough=0.5), helix=dict(color="#111111", rough=0.3),
                axis=dict(color="#59626d", rough=0.5), zax=dict(color="#59626d", rough=0.6))
    A["zaxis"] = np.array([[x0, y1, -0.33], [x0, y1, (NSHEET + 1) * H]])
    spec = dict(
        render=dict(w=1250, h=1100, samples=16),
        camera=dict(loc=[-10.0, -14.5, 8.5], target=[-0.3, 0.3, 2.3], lens=46),
        sun=[dict(rot=[35, 5, -40], strength=2.4, angle=10)],
        area=[dict(loc=[8, -6, 12], target=[0, 0, 1], power=700, size=10)],
        floor=-0.36,
        materials=mats,
        meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")],
        tubes=tubes + [dict(name="helix", pts="helix", radius=0.05, mat="helix"),
                       dict(name="axis", pts="axis", radius=0.035, mat="axis"),
                       dict(name="cycfloor", pts="cycfloor", radius=0.03, mat="helix"),
                       dict(name="zaxis", pts="zaxis", radius=0.015, mat="zax")],
        planes=[dict(name="floorimg", x0=x0, x1=x1, y0=y0, y1=y1, z=-0.34, image=tex)],
        anchors=dict(lab="lab", zt="zt", helix="helix"),
    )
    img, anc = BR.render(spec, A, "ch07_helicoid")
    return img, anc, chk


def compose(img, anc, chk, dark=False):
    bg = BR.DARK_BG if dark else BR.LIGHT_BG
    ink = "#e8e8e8" if dark else K.INK
    x0, x1, y0, y1 = BR.crop_box(img, pad=80)
    sub = img[y0:y1, x0:x1]
    off = np.array([x0, y0])
    if dark:
        fig, ax = plt.subplots(figsize=(7.4, 7.4 * (y1 - y0) / (x1 - x0)))
        axs = [ax]
    else:
        fig, axs = plt.subplots(1, 2, figsize=(12.6, 6.0), gridspec_kw={"width_ratios": [1.25, 1]})
        ax = axs[0]
    fig.patch.set_facecolor(bg)
    ax.imshow(BR.over(sub, bg), interpolation="lanczos"); ax.set_axis_off()
    (a, b), (c, e), (g, h), (hx, hy) = anc["lab"] - off
    ax.text(a, b, "$E$", color=ink, fontsize=13, ha="center")
    ax.text(c, e, "$I$", color=ink, fontsize=13, ha="center")
    ax.text(g, h - 10, "unstable focus:\nthe phaseless axis", color=ink, fontsize=10.5, ha="center", va="bottom")
    ax.annotate("limit cycle, lifted:\none period per turn", xy=(hx, hy), xytext=(hx + 190, hy + 40), color=ink, fontsize=10.5,
                arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
    for k, (zx, zy) in enumerate(anc["zt"] - off):
        ax.text(zx - 14, zy, f"{k}" + (" period" if k == 1 else (" periods" if k else "")), color=ink, fontsize=9.5, ha="right", va="center")
    if not dark:
        ax.set_title("the phase as a height: a screw surface round the focus")
        ax2 = axs[1]
        n = len(chk["ZE_s"]); p = np.arange(n) / n
        ax2.plot(p, chk["ZEa"], color=K.ACC2, lw=2.4, alpha=0.45, label="kick to $E$: XPP adjoint")
        ax2.plot(p, chk["ZE_s"], "--", color=K.ACC2, lw=1.4, label="slope $\\partial\\vartheta/\\partial E$ of the surface")
        ax2.plot(p, chk["ZIa"], color=K.BLUE, lw=2.4, alpha=0.45, label="kick to $I$: XPP adjoint")
        ax2.plot(p, chk["ZI_s"], "--", color=K.BLUE, lw=1.4, label="slope $\\partial\\vartheta/\\partial I$ of the surface")
        ax2.axhline(0, color=K.GREY, lw=0.8)
        ax2.set_xlabel("phase $\\vartheta$ on the cycle"); ax2.set_ylabel("phase shift per unit kick")
        ax2.set_title("the PRC is the slope of the surface on the cycle"); ax2.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.tight_layout()
    return fig


def main():
    img, anc, chk = build()
    K.save(compose(img, anc, chk), "ch07_helicoid", wide=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig = compose(img, anc, chk, dark=True)
    fig.savefig(OUT / "ch07_helicoid_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    BR.save_png(BR.over(img, BR.DARK_BG), OUT / "ch07_helicoid_dark_raw.png")
    K.savedata("ch07_helicoid", helix_px=anc["helix"], img_hw=np.array(img.shape[:2]),
               checks=np.array([chk[k] for k in ("climb", "turns", "lag", "slice_med", "slice_p99", "prcE", "prcI")]),
               ZE_s=chk["ZE_s"], ZI_s=chk["ZI_s"])


if __name__ == "__main__":
    if "--checks" in sys.argv:
        build(chk_only=True)
    else:
        main()
