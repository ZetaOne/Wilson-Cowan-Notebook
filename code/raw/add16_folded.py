"""Item 16 (WC ch10 box): Laplace-Beltrami eigenmodes and Turing patterns on synthetic folded sheets
(no real cortical meshes).  An L x L sheet with free (Neumann) edges, lifted to
  (i)  a corrugated sheet z = h sin(2 pi x / Lam)                   - developable: intrinsically flat;
  (ii) an egg-crate z = h sin(2 pi x / Lam) sin(2 pi y / Lam)        - curved in two directions (Gaussian curvature != 0).
Checks: (i) eigenvalues equal the flat Neumann values of the *unrolled* sheet, pi^2 (m^2/Ls^2 + n^2/L^2), Ls = arc length;
(ii) h -> 0 recovers the flat sheet, and the eigenvalue count obeys two-term Weyl N(mu) ~ (Area mu + Perimeter sqrt(mu))/4 pi.

  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add16_folded.py compute
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add16_folded.py blender
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add16_folded.py figs
"""
import os
import sys
import time
import subprocess
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K
from add02_sphere import RENDER_DIR, BLENDER, what

L, LAM = 24.0, 8.0
H_MAIN = 2.0


def corrugated(h):
    return lambda x, y: h * np.sin(2 * np.pi * x / LAM)


def eggcrate(h):
    return lambda x, y: h * np.sin(2 * np.pi * x / LAM) * np.sin(2 * np.pi * y / LAM)


def arclength(h, n=200001):
    x = np.linspace(0, L, n)
    return np.trapz(np.sqrt(1 + (h * 2 * np.pi / LAM * np.cos(2 * np.pi * x / LAM)) ** 2), x)


def flat_modes(L1, L2, nmax=40):
    m, n = np.meshgrid(np.arange(nmax), np.arange(nmax), indexing="ij")
    return np.sort((np.pi ** 2 * (m ** 2 / L1 ** 2 + n ** 2 / L2 ** 2)).ravel())


def compute():
    import add02_femlib as F
    out = {}
    hmesh = 0.2
    # (i) corrugated: compare with the unrolled flat sheet
    Ls = arclength(H_MAIN)
    msh = F.lifted_mesh(L, L, hmesh, corrugated(H_MAIN))
    Km, Mm, xyz, V = F.assemble(msh)
    mu, X = F.eigs(Km, Mm, 60)
    ex_unrolled = flat_modes(Ls, L)[:60]
    ex_projected = flat_modes(L, L)[:60]
    rel = (mu[1:] - ex_unrolled[1:]) / ex_unrolled[1:]
    m0 = F.lifted_mesh(L, L, hmesh, lambda x, y: 0 * x)
    k0, mm0, _, _ = F.assemble(m0)
    mu0, _ = F.eigs(k0, mm0, 60)
    rel0 = (mu0[1:] - ex_projected[1:]) / ex_projected[1:]
    print(f"corrugated h={H_MAIN}, Lam={LAM}: area {Mm.sum():.2f} (= Ls*L = {Ls * L:.2f}), Ls = {Ls:.4f}")
    print(f"  first 60 eigenvalues vs unrolled flat sheet: max rel.err {np.abs(rel).max():.2e}"
          f" (same mesh, flat sheet vs exact: {np.abs(rel0).max():.2e});  vs the projected L x L sheet: up to {np.abs((mu[1:] - ex_projected[1:]) / ex_projected[1:]).max():.2f}")
    out.update(c_mu=mu, c_unrolled=ex_unrolled, c_projected=ex_projected, c_Ls=Ls, c_area=Mm.sum())
    # (ii) egg-crate: h -> 0 and Weyl
    stair = {}
    for h in (0.0, 0.5, 1.0, H_MAIN):
        msh = F.lifted_mesh(L, L, hmesh, eggcrate(h))
        k_, m_, x_, V_ = F.assemble(msh)
        mu_, X_ = F.eigs(k_, m_, 160)
        area = m_.sum(); per = 4 * L                 # the edges lie in z = 0 (sin vanishes there), so the perimeter is 4L
        weyl = (area * mu_[-1] + per * np.sqrt(mu_[-1])) / (4 * np.pi)
        exf = flat_modes(L, L)[:160]
        print(f"egg-crate h={h}: area {area:.2f}; 160 eigenvalues up to mu={mu_[-1]:.4f}; Weyl two-term estimate {weyl:.1f};"
              f" first 10 rel. to flat: {np.round(mu_[1:11] / exf[1:11], 3)}")
        stair[h] = (mu_, area)
        if h == H_MAIN:
            Ke, Me, xe, Ve, mue, Xe = k_, m_, x_, V_, mu_, X_
    out.update(e_h=np.array(list(stair)), **{f"e_mu_{i}": v[0] for i, v in enumerate(stair.values())},
               e_area=np.array([v[1] for v in stair.values()]))
    K.savedata("ch10_folded", **out)


def pattern(tag, hmesh=0.25):
    """Spots grown from noise on one sheet (gain 1.3 x the sheet's own FEM gamma_c, threshold raised by 0.25)."""
    import add02_femlib as F
    surf = {"egg": eggcrate(H_MAIN), "cor": corrugated(H_MAIN), "flat": lambda x, y: 0 * x}[tag]
    k_, m_, x_, V_ = F.assemble(F.lifted_mesh(L, L, hmesh, surf))
    mu_, _ = F.eigs(k_, m_, 160)
    out = {}
    gc = 1 / what(mu_).max()
    W = F.mexican_hat(k_, m_, N=10)
    t0 = time.time()
    u, _, _ = F.grow(W, len(x_), 1.3 * gc, bias=0.25, T=150.0, dt=0.2, seed=5)
    print(f"  pattern on {tag}: gamma_c(FEM) = {gc:.5f}  [{time.time() - t0:.0f} s]")
    out[f"p_{tag}_xyz"] = x_.astype(np.float32); out[f"p_{tag}_tri"] = V_.dofmap.list.copy().astype(np.int32)
    out[f"p_{tag}_u"] = u.astype(np.float32); out[f"p_{tag}_gc"] = gc
    if tag == "egg":
        # where do the spots sit?  correlate activity with height (crests/troughs) and with Gaussian curvature
        x, y = x_[:, 0], x_[:, 1]
        kx = 2 * np.pi / LAM
        zx = H_MAIN * kx * np.cos(kx * x) * np.sin(kx * y); zy = H_MAIN * kx * np.sin(kx * x) * np.cos(kx * y)
        zxx = -H_MAIN * kx ** 2 * np.sin(kx * x) * np.sin(kx * y); zyy = zxx
        zxy = H_MAIN * kx ** 2 * np.cos(kx * x) * np.cos(kx * y)
        Kg = (zxx * zyy - zxy ** 2) / (1 + zx ** 2 + zy ** 2) ** 2
        act = (u > 0).astype(float)
        out["p_egg_Kg"] = Kg.astype(np.float32)
        print(f"  egg-crate: corr(active, Gaussian curvature) = {np.corrcoef(act, Kg)[0, 1]:+.3f};"
              f" fraction of active area at K>0: {np.sum(m_ @ (act * (Kg > 0))) / np.sum(m_ @ act):.3f}"
              f" (sheet: {np.sum(m_ @ (Kg > 0).astype(float)) / m_.sum():.3f})")
    K.savedata(f"ch10_folded_{tag}", **out)



def blender():
    import matplotlib
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    d = K.loaddata("ch10_folded")
    for t in ("egg", "cor", "flat"):
        d.update(K.loaddata(f"ch10_folded_{t}"))
    cm = matplotlib.colormaps["RdBu_r"]
    for tag in ("egg", "cor", "flat"):
        xyz = d[f"p_{tag}_xyz"].copy()
        if tag != "flat":
            f = eggcrate(H_MAIN) if tag == "egg" else corrugated(H_MAIN)
            xyz[:, 2] = f(xyz[:, 0], xyz[:, 1])
        u = d[f"p_{tag}_u"]; s = np.abs(u).max()
        npz = RENDER_DIR / f"sheet_{tag}.npz"
        np.savez(npz, V=xyz, T=d[f"p_{tag}_tri"], RGB=cm(0.5 + 0.5 * u / s)[:, :3])
        png = RENDER_DIR / f"sheet_{tag}.png"
        t0 = time.time()
        subprocess.run([BLENDER, "-b", "--python", str(HERE / "add02_blender.py"), "--", str(npz), str(png),
                        "--res", "900", "--samples", "48", "--az", "-60", "--el", "38", "--zoom", "1.25", "--aspect", "1.35"],
                       check=True, stdout=subprocess.DEVNULL)
        print("rendered", png, f"{time.time() - t0:.0f} s")


def figs():
    d = K.loaddata("ch10_folded")
    for t in ("egg", "cor", "flat"):
        d.update(K.loaddata(f"ch10_folded_{t}"))
    fig = plt.figure(figsize=(13.8, 7.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.15], hspace=0.3, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    mu = d["c_mu"]; n = np.arange(1, len(mu))
    ax.plot(n, d["c_projected"][1:] / mu[1:], "s", ms=3.4, color=K.GREY, label="flat sheet as seen from above ($L\\times L$)")
    ax.plot(n, d["c_unrolled"][1:] / mu[1:], "o", ms=3.4, color=K.ACC2, label=f"unrolled sheet ($L_s \\times L$, $L_s = {float(d['c_Ls']):.2f}$)")
    ax.axhline(1, color=K.INK, lw=0.8)
    ax.set_xlabel("eigenvalue number"); ax.set_ylabel("exact / FEM eigenvalue")
    ax.set_title("corrugated sheet: only its arc length matters"); ax.legend(fontsize=8.5, loc="upper right")
    ax.set_ylim(0.9, 2.0)
    ax = fig.add_subplot(gs[0, 1])
    cols = [K.GREY, K.BLUE, K.ORANGE, K.ACC2]
    for i, h in enumerate(d["e_h"]):
        mu_ = d[f"e_mu_{i}"]; area = d["e_area"][i]
        ax.step(mu_, np.arange(1, len(mu_) + 1), where="post", color=cols[i], lw=1.4, label=f"$h = {h:g}$ (area {area:.0f})")
        mm = np.linspace(0, mu_[-1], 100)
        ax.plot(mm, (area * mm + 4 * L * np.sqrt(mm)) / (4 * np.pi), ls=":", color=cols[i], lw=1.2)
    ax.set_xlabel("$\\mu$"); ax.set_ylabel("number of eigenvalues $N(\\mu)$")
    ax.set_title("egg-crate: Weyl's law (dotted) holds"); ax.legend(fontsize=8.5, loc="upper left")
    ax = fig.add_subplot(gs[0, 2])
    kk = np.linspace(0, 1.6, 300)
    ax.plot(kk, what(kk ** 2), color=K.GREY, lw=1.2)
    for i, h in enumerate(d["e_h"]):
        mu_ = d[f"e_mu_{i}"]; mu_ = mu_[mu_ < 2.4]
        ax.plot(np.sqrt(mu_), what(mu_) + 0 * i, "o", ms=3, color=cols[i], label=f"$h = {h:g}$")
    ax.set_xlabel("$\\sqrt{\\mu}$"); ax.set_ylabel("$\\hat w(\\mu)$"); ax.set_ylim(1.2, 1.8); ax.set_xlim(0.6, 1.55)
    ax.set_title("more area: a denser ladder near $k_c$"); ax.legend(fontsize=8.5, loc="lower center", ncol=2)
    for j, (tag, ttl) in enumerate([("flat", "flat sheet"), ("cor", f"corrugated, $h = {H_MAIN:g}$"), ("egg", f"egg-crate, $h = {H_MAIN:g}$")]):
        ax = fig.add_subplot(gs[1, j])
        png = RENDER_DIR / f"sheet_{tag}.png"
        if png.exists():
            ax.imshow(plt.imread(png)); ax.set_axis_off()
        else:                                    # no Blender render yet: top view of the same field
            import matplotlib.tri as mtri
            xyz, u = d[f"p_{tag}_xyz"], d[f"p_{tag}_u"]; s_ = np.abs(u).max()
            ax.tripcolor(mtri.Triangulation(xyz[:, 0], xyz[:, 1], d[f"p_{tag}_tri"]), u, cmap="RdBu_r", vmin=-s_, vmax=s_,
                         shading="gouraud", rasterized=True)
            ax.set_aspect("equal"); ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
        ax.set_title(ttl + ("" if png.exists() else " (top view)"), fontsize=11)
    K.save(fig, "ch10_folded", wide=True)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["compute", "pattern:egg", "pattern:cor", "pattern:flat", "blender", "figs"]:
        name, *arg = w.split(":")
        globals()[name](*arg)
