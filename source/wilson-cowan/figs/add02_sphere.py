"""Item 2 (WC ch10): Turing patterns of the book's neural field on a sphere (FEniCSx + gmsh, Blender render).

Steps (each can be run alone):
  compute  - [simmcp env]  Laplace-Beltrami eigenproblem on gmsh spheres (SLEPc); onset checks; patterns grown
             from noise with the book's Mexican hat applied through the heat semigroup
             w * f = sqrt(pi) (A e^{Delta/4} - 3C e^{9 Delta/4}) f.  Saves data ch10_sphere_modes, ch10_sphere_patterns.
  blender  - [any env]    renders the four final patterns with Blender (headless, Cycles CPU) into RENDER_DIR.
  figs     - [any env]    figures ch10_sphere_modes and ch10_sphere_patterns through figkit.

Regenerate (from the project root):
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add02_sphere.py compute
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add02_sphere.py blender
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add02_sphere.py figs
"""
import os
import sys
import subprocess
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K

RENDER_DIR = Path(os.environ.get("ADD_RENDER_DIR", K.DATA / "renders"))
BLENDER = os.environ.get("BLENDER", str(Path.home() / ".local/bin/blender"))
A, C = 1.5, 0.6


def what(k2):
    return np.sqrt(np.pi) * (A * np.exp(-np.asarray(k2, float) / 4) - 3 * C * np.exp(-9 * np.asarray(k2, float) / 4))


def gamma_c_sphere(R, lmax=600):
    """Analytic onset on a sphere: gamma_c = 1 / max_l hat w(l(l+1)/R^2); returns (l_c, gamma_c, l_2, gamma_2)."""
    l = np.arange(lmax)
    w = what(l * (l + 1) / R ** 2)
    o = np.argsort(-w)
    return int(o[0]), 1 / w[o[0]], int(o[1]), 1 / w[o[1]]


# ------------------------------------------------------------------------------------------------ compute
def shells(mu):
    """Split sorted sphere eigenvalues into l-shells by their known sizes 2l+1; returns list of index arrays."""
    out, i, l = [], 0, 0
    while i + 2 * l + 1 <= len(mu):
        out.append(np.arange(i, i + 2 * l + 1)); i += 2 * l + 1; l += 1
    return out


def latlon(xyz, u, nth=60, nph=120):
    """Field on a latitude-longitude grid (inverse-distance weights of the 3 nearest nodes), for the deck."""
    from scipy.spatial import cKDTree
    R = np.linalg.norm(xyz[0])
    th = np.linspace(0, np.pi, nth); ph = np.linspace(-np.pi, np.pi, nph)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    P = R * np.column_stack([(np.sin(TH) * np.cos(PH)).ravel(), (np.sin(TH) * np.sin(PH)).ravel(), np.cos(TH).ravel()])
    d, idx = cKDTree(xyz).query(P, k=3)
    wgt = 1 / np.maximum(d, 1e-9); wgt /= wgt.sum(1, keepdims=True)
    return (u[..., idx] * wgt).sum(-1).reshape(u.shape[:-1] + (nth, nph))


def compute():
    import add02_femlib as F
    kc, gc_flat = F.flat_critical()
    print(f"flat sheet: k_c = {kc:.5f}, gamma_c = {gc_flat:.5f}")
    out = dict(kc=kc, gc_flat=gc_flat)

    # (1) eigenvalue ladder on R = 5 and the O(h^2) convergence of the l = 5 shell
    R = 5.0
    msh = F.sphere_mesh(R, 0.25)
    Km, Mm, xyz, V = F.assemble(msh)
    mu, X = F.eigs(Km, Mm, 144)
    sh = shells(mu)
    print(f"R = 5, h = 0.25: {len(xyz)} nodes, area {Mm.sum():.3f} (exact {4 * np.pi * R ** 2:.3f})")
    lad = []
    for l, g in enumerate(sh):
        ex = l * (l + 1) / R ** 2
        spread = (mu[g].max() - mu[g].min()) / max(ex, 1e-12)
        gap = (mu[g[-1] + 1] - mu[g[-1]]) / max(ex, 1e-12) if g[-1] + 1 < len(mu) else np.nan
        lad.append((l, len(g), mu[g].mean(), ex))
        print(f"  l={l:2d} mult {len(g):2d}  FEM mean {mu[g].mean():.5f}  exact {ex:.5f}  rel.err {(mu[g].mean() - ex) / max(ex, 1e-12):+.2e}"
              f"  within-shell spread {spread:.1e}  gap to next {gap:.2f}")
    out.update(R5_mu=mu, R5_ladder=np.array(lad))
    conv = []
    for h in (0.8, 0.56, 0.4, 0.28, 0.2):
        m_ = F.sphere_mesh(R, h); k_, mm_, x_, _ = F.assemble(m_)
        mu_, _ = F.eigs(k_, mm_, 36)
        conv.append((h, len(x_), mu_[25:36].mean()))
        print(f"  convergence h={h:.2f} n={len(x_)}  l=5 shell mean {mu_[25:36].mean():.6f} (exact 1.2)")
    conv = np.array(conv)
    p = np.polyfit(np.log(conv[:, 0]), np.log(np.abs(conv[:, 2] - 1.2)), 1)[0]
    print(f"  observed order of convergence for the l=5 shell: {p:.2f} (P1 theory: 2)")
    out.update(conv=conv, conv_order=p)

    # (2) onset: analytic vs FEM, for several radii
    rows = []
    for Rr, h in ((3.0, 0.2), (5.0, 0.25), (7.5, 0.3), (10.0, 0.35)):
        lc, g1, l2, g2 = gamma_c_sphere(Rr)
        if Rr == 5.0:
            muR = mu
        else:
            m_ = F.sphere_mesh(Rr, h); k_, mm_, _, _ = F.assemble(m_)
            muR, _ = F.eigs(k_, mm_, (l2 + 3) ** 2 if l2 > lc else (lc + 3) ** 2)
        shR = shells(muR)
        wl = np.array([what(muR[g].mean()) for g in shR])
        o = np.argsort(-wl)
        rows.append((Rr, lc, g1, l2, g2, o[0], 1 / wl[o[0]], o[1], 1 / wl[o[1]]))
        print(f"R={Rr:4.1f}: analytic l_c={lc} gamma_c={g1:.5f} (next l={l2}: {g2:.5f}) | FEM l_c={o[0]} gamma_c={1 / wl[o[0]]:.5f} (next l={o[1]}: {1 / wl[o[1]]:.5f})")
    out["onset"] = np.array(rows, float)

    # (3) patterns grown from noise, gain 1.3 gamma_c(R), the book's logistic, two thresholds, R = 5 and 10
    runs = {}
    for Rr, h, bias, T in ((5.0, 0.25, 0.0, 150.0), (5.0, 0.25, 0.25, 150.0), (10.0, 0.35, 0.0, 150.0), (10.0, 0.35, 0.25, 150.0)):
        t0 = time.time()
        m_ = F.sphere_mesh(Rr, h); k_, mm_, x_, V_ = F.assemble(m_)
        lc, g1, _, _ = gamma_c_sphere(Rr)
        lmax = lc + 5
        muR, XR = F.eigs(k_, mm_, (lmax + 1) ** 2)
        shR = shells(muR)
        W = F.mexican_hat(k_, mm_, N=10)
        gain = 1.3 * g1
        u, tt, snaps = F.grow(W, len(x_), gain, bias=bias, T=T, dt=0.2, seed=2, record=5)
        coef = (XR.T @ (mm_ @ snaps.T))                     # modal amplitudes, (modes, times)
        P = np.array([np.sum(coef[g] ** 2, axis=0) for g in shR])      # shell power P_l(t)
        # slope of the logistic at the uniform state u0 = 0: b f (1 - f) = gain only when the threshold sits at u0
        f0 = 1 / (1 + np.exp(4 * gain * bias))
        g_eff = 4 * gain * f0 * (1 - f0)
        lam_th = -1 + g_eff * what(np.array([muR[g].mean() for g in shR]))
        # linear-regime growth rate of the fastest shell: fit log P_l over the window where it is still < 1e-3 of final
        lf = int(np.argmax(lam_th))
        win = (P[lf] < 1e-3 * P[lf, -1]) & (tt > 5)
        rate = np.polyfit(tt[win], 0.5 * np.log(P[lf, win]), 1)[0] if win.sum() > 3 else np.nan
        dom = 1 + int(np.argmax(P[1:, -1]))
        tri = V_.dofmap.list.copy()
        key = f"R{int(Rr)}_b{int(round(100 * bias))}"
        frac = P[dom, -1] / P[1:, -1].sum()
        print(f"{key}: n={len(x_)}  slope f'(u0)={g_eff:.4f} ({g_eff / g1:.3f} gamma_c)  fastest l={lf}: lambda theory {lam_th[lf]:.4f}"
              f" (Euler dt=0.2: {np.log(1 + 0.2 * lam_th[lf]) / 0.2:.4f}), measured {rate:.4f}"
              f"  | final dominant l={dom} ({100 * frac:.0f}% of non-uniform power)  [{time.time() - t0:.0f} s]")
        runs[key] = dict(xyz=x_.astype(np.float32), tri=tri.astype(np.int32), u=u.astype(np.float32), t=tt, P=P,
                         lam=lam_th, rate=rate, g_eff=g_eff, dom=dom, frac=frac, R=Rr, bias=bias, gain=gain)
        if Rr == 5.0:
            sel = np.linspace(0, len(tt) - 1, 46).astype(int)
            runs[key]["grid"] = latlon(x_, snaps[sel]).astype(np.float32)
            runs[key]["grid_t"] = tt[sel]
    K.savedata("ch10_sphere_modes", **out)
    flat = {}
    for key, r in runs.items():
        for k, v in r.items():
            flat[f"{key}__{k}"] = v
    K.savedata("ch10_sphere_patterns", keys=np.array(list(runs)), **flat)


# ------------------------------------------------------------------------------------------------ blender
def blender():
    import matplotlib
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    d = K.loaddata("ch10_sphere_patterns")
    cm = matplotlib.colormaps["RdBu_r"]
    for key in d["keys"]:
        u = d[f"{key}__u"]; s = np.abs(u).max()
        rgb = cm(0.5 + 0.5 * u / s)[:, :3]
        npz = RENDER_DIR / f"sphere_{key}.npz"
        np.savez(npz, V=d[f"{key}__xyz"], T=d[f"{key}__tri"], RGB=rgb)
        png = RENDER_DIR / f"sphere_{key}.png"
        t0 = time.time()
        subprocess.run([BLENDER, "-b", "--python", str(HERE / "add02_blender.py"), "--", str(npz), str(png),
                        "--res", "800", "--samples", "48", "--az", "35", "--el", "22"], check=True,
                       stdout=subprocess.DEVNULL)
        print("rendered", png, f"{time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ figures
def fig_modes():
    d = K.loaddata("ch10_sphere_modes")
    kc, gcf = float(d["kc"]), float(d["gc_flat"])
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2))
    ax = axs[0]
    mu = d["R5_mu"]; R = 5.0
    n = np.arange(len(mu))
    ax.plot(n, mu, "o", ms=2.6, color=K.ACC, label="FEM eigenvalues (P1, 6k nodes)")
    i = 0
    for l in range(12):
        ex = l * (l + 1) / R ** 2
        ax.hlines(ex, i - 0.5, i + 2 * l + 0.5, color=K.ACC2, lw=1.4, label="$\\ell(\\ell+1)/R^2$" if l == 0 else None)
        if l >= 1 and l % 2 == 1:
            ax.text(i + l, ex + 0.12, f"$2\\ell+1={2 * l + 1}$", ha="center", fontsize=8.5, color=K.INK)
        i += 2 * l + 1
    ax.set_xlabel("eigenvalue number"); ax.set_ylabel("$\\mu$ (Laplace–Beltrami)")
    ax.set_title("a staircase: rung $\\ell$ holds $2\\ell+1$ modes ($R=5$)")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlim(-2, len(mu) + 2); ax.set_ylim(-0.2, 5.9)

    ax = axs[1]
    k = np.linspace(0, 2.6, 400)
    ax.plot(k, -1 + gcf * what(k ** 2), color=K.INK, lw=1.8, label="flat sheet, $\\gamma = \\gamma_c$")
    ax.axhline(0, color=K.GREY, lw=0.8)
    for Rr, col, mk in ((5.0, K.ACC2, "o"), (10.0, K.BLUE, "s")):
        l = np.arange(0, int(2.6 * Rr))
        kl = np.sqrt(l * (l + 1)) / Rr
        lc, g1, _, _ = gamma_c_sphere(Rr)
        ax.plot(kl, -1 + g1 * what(kl ** 2), mk, ms=5 if Rr == 5 else 3.6, color=col, mfc="white" if Rr == 10 else col,
                label=f"sphere $R={Rr:g}$: $\\ell_c={lc}$, $\\gamma_c={g1:.4f}$")
    ax.set_xlabel("wavenumber $k$  (sphere: $k_\\ell = \\sqrt{\\ell(\\ell+1)}/R$)")
    ax.set_ylabel("growth rate $\\lambda$ at its own $\\gamma_c$")
    ax.set_title("only a ladder of wavenumbers fits on a sphere")
    ax.set_ylim(-1.6, 0.35); ax.legend(fontsize=8.5, loc="lower center")

    ax = axs[2]
    Rs = np.linspace(2.2, 40, 1500)
    g = np.array([gamma_c_sphere(r)[1] for r in Rs])
    ax.plot(Rs, g, color=K.ACC, lw=1.4, label="analytic $1/\\max_\\ell \\hat w(\\ell(\\ell+1)/R^2)$")
    ax.axhline(gcf, color=K.ORANGE, ls="--", lw=1.2, label=f"flat sheet $\\gamma_c = {gcf:.4f}$")
    on = d["onset"]
    ax.plot(on[:, 0], on[:, 6], "o", color=K.ACC2, ms=5, label="FEM eigenvalues")
    for r_ in on:
        ax.annotate(f"$\\ell={int(r_[5])}$", (r_[0], r_[6]), textcoords="offset points", xytext=(4, 6), fontsize=9, color=K.ACC2)
    ax.set_xscale("log"); ax.set_xticks([3, 5, 10, 20, 40]); ax.set_xticklabels(["3", "5", "10", "20", "40"])
    ax.set_xlabel("sphere radius $R$"); ax.set_ylabel("critical gain $\\gamma_c(R)$")
    ax.set_title("$R \\to \\infty$: the flat sheet is recovered")
    ax.set_ylim(gcf - 0.002, 0.59); ax.legend(fontsize=8.5, loc="upper right")
    fig.tight_layout()
    K.save(fig, "ch10_sphere_modes", wide=True)


def fig_patterns():
    d = K.loaddata("ch10_sphere_patterns")
    keys = ["R5_b0", "R5_b25", "R10_b0", "R10_b25"]
    ttl = {"R5_b0": "$R=5$, symmetric gain", "R5_b25": "$R=5$, threshold raised",
           "R10_b0": "$R=10$, symmetric gain", "R10_b25": "$R=10$, threshold raised"}
    fig = plt.figure(figsize=(13.6, 5.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[3.1, 1.0], hspace=0.32, wspace=0.12)
    for j, key in enumerate(keys):
        ax = fig.add_subplot(gs[0, j])
        img = plt.imread(RENDER_DIR / f"sphere_{key}.png")
        ax.imshow(img); ax.set_axis_off()
        dom, frac = int(d[f"{key}__dom"]), float(d[f"{key}__frac"])
        ax.set_title(ttl[key] + f"\ndominant $\\ell = {dom}$ ({100 * frac:.0f}% of power)", fontsize=11)
        ax2 = fig.add_subplot(gs[1, j])
        P = d[f"{key}__P"][:, -1]
        lc = gamma_c_sphere(float(d[f"{key}__R"]))[0]
        ls = np.arange(len(P))
        cols = [K.ACC2 if l == lc else K.GREY for l in ls]
        ax2.bar(ls[1:], P[1:] / P[1:].sum(), color=cols[1:], width=0.75)
        ax2.set_xlabel("degree $\\ell$", fontsize=10); ax2.set_ylim(0, 1)
        ax2.set_xticks(ls[1::2] if len(ls) > 12 else ls[1:])
        ax2.tick_params(labelsize=8.5)
        if j == 0:
            ax2.set_ylabel("power share", fontsize=10)
        else:
            ax2.set_yticklabels([])
    K.save(fig, "ch10_sphere_patterns", wide=True, labels=False)


def figs():
    fig_modes()
    fig_patterns()


if __name__ == "__main__":
    for w in sys.argv[1:] or ["compute", "blender", "figs"]:
        globals()[w]()
