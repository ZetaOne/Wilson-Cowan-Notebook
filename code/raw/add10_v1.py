"""Item 10 (WC ch10): the book's neural field in a *bounded* V1 with Neumann (no-flux) edges.

(1) A rectangle L1 x L2 that is the conformal (log-polar) image of a half annulus of one visual hemifield:
    the Neumann modes are cos(m pi x1/L1) cos(n pi x2/L2), mu = pi^2 (m^2/L1^2 + n^2/L2^2), so the onset
    gain is exactly gamma_c = 1 / max_{m,n} hat w(mu_mn).  FEM (gmsh + dolfinx, SLEPc) is checked against that list.
(2) A V1 outline: the image of a whole hemifield disc |z| <= r_max under Schwartz's map w = S log(z + a).
Patterns are grown from noise (gain 1.3 gamma_c, the book's Mexican hat through the heat semigroup, which on a
bounded domain with Neumann edges is the kernel reflected at the boundary) and mapped back to the visual field.

  compute [simmcp env] -> data ch10_bounded ;  figs [any env] -> figure ch10_bounded
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add10_v1.py compute
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add10_v1.py figs
"""
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import figkit as K

A, C = 1.5, 0.6
S = 5.0                          # cortical units per log unit (same scale for both domains)
L1, L2 = 4.0 * S, np.pi * S      # rectangle = image of r0 <= r <= e^4 r0, -pi/2 <= phi <= pi/2
A_DIP, RMAX = 1.0, 54.0          # V1 outline: w = S log(z + a), |z| <= RMAX, Re z >= 0  (log(55/1) ~ 4.0)


def what(k2):
    k2 = np.asarray(k2, float)
    return np.sqrt(np.pi) * (A * np.exp(-k2 / 4) - 3 * C * np.exp(-9 * k2 / 4))


def rect_modes(mmax=40):
    m, n = np.meshgrid(np.arange(mmax), np.arange(mmax), indexing="ij")
    mu = np.pi ** 2 * (m ** 2 / L1 ** 2 + n ** 2 / L2 ** 2)
    return m.ravel(), n.ravel(), mu.ravel()


def v1_outline(npts=160):
    """Boundary of the image of the right half disc: vertical meridian (bottom to top), then the outer arc back."""
    s = np.linspace(-1, 1, npts)
    y = RMAX * np.sign(s) * (np.expm1(4 * np.abs(s)) / np.expm1(4))          # dense near the fovea
    z1 = 1j * y
    ph = np.linspace(np.pi / 2, -np.pi / 2, npts)[1:-1]
    z2 = RMAX * np.exp(1j * ph)
    w = S * np.log(np.concatenate([z1, z2]) + A_DIP)
    w = w - S * np.log(A_DIP)                                             # fovea at the origin
    return np.column_stack([w.real, w.imag])


def compute():
    import add02_femlib as F
    out = {}
    # ---- rectangle
    m, n, mu_ex = rect_modes()
    o = np.argsort(mu_ex)
    msh = F.rect_mesh(L1, L2, 0.25)
    Km, Mm, xyz, V = F.assemble(msh)
    nev = 80
    mu, X = F.eigs(Km, Mm, nev)
    ex = mu_ex[o][:nev]
    rel = (mu[1:] - ex[1:]) / ex[1:]
    print(f"rectangle {L1:.2f} x {L2:.2f}: {len(xyz)} nodes; first {nev} Neumann eigenvalues, max rel. error {np.abs(rel).max():.2e} (P1, h = 0.25)")
    wv = what(mu_ex)
    top = np.argsort(-wv)[:6]
    print("  ranking of hat w(mu_mn):", ", ".join(f"({m[i]},{n[i]}) gamma={1 / wv[i]:.5f}" for i in top))
    gc = 1 / wv[top[0]]
    mc, nc = m[top[0]], n[top[0]]
    gc_fem = 1 / what(mu).max()
    print(f"  exact gamma_c = {gc:.5f} at (m,n) = ({mc},{nc});  FEM gamma_c = {gc_fem:.5f}")
    W = F.mexican_hat(Km, Mm, N=10)
    gain = 1.3 * gc
    t0 = time.time()
    u, tt, snaps = F.grow(W, len(xyz), gain, T=150.0, dt=0.2, seed=4, record=5)
    # project on the exact cosine modes (sampled at the nodes, M-normalised)
    def mode(mm, nn):
        f = np.cos(mm * np.pi * xyz[:, 0] / L1) * np.cos(nn * np.pi * xyz[:, 1] / L2)
        return f / np.sqrt(f @ (Mm @ f))
    lead = [(m[i], n[i]) for i in top[:4]]
    amps = np.array([[mode(*mn) @ (Mm @ s) for s in snaps] for mn in lead])
    win = (np.abs(amps[0]) < 1e-2 * np.abs(amps[0]).max()) & (tt > 5)
    rate = np.polyfit(tt[win], np.log(np.abs(amps[0, win])), 1)[0]
    lam = -1 + gain * what(mu_ex[top[0]])
    print(f"  growth of mode ({mc},{nc}): measured {rate:.4f}, theory lambda = {lam:.4f}   [{time.time() - t0:.0f} s]")
    # final pattern content
    coefs = X.T @ (Mm @ u)
    share = coefs ** 2 / np.sum(coefs[1:] ** 2)
    print("  final pattern: top FEM modes", [(round(float(mu[i]), 4), round(float(share[i]), 3)) for i in np.argsort(-share)[:4]])
    out.update(r_xyz=xyz[:, :2], r_tri=V.dofmap.list.copy(), r_u=u, r_mu=mu, r_ex=ex, r_m=m, r_n=n, r_muex=mu_ex,
               r_gc=gc, r_mc=mc, r_nc=nc, r_rate=rate, r_lam=lam, r_amps=amps, r_t=tt, r_lead=np.array(lead))
    # ---- V1 outline
    xy = v1_outline()
    msh = F.polygon_mesh(xy, 0.25)
    Km, Mm, xyz, V = F.assemble(msh)
    mu, X = F.eigs(Km, Mm, 60)
    wv = what(mu)
    i0 = int(np.argmax(wv))
    gcv = 1 / wv[i0]
    print(f"V1 outline: {len(xyz)} nodes, area {Mm.sum():.2f}; FEM gamma_c = {gcv:.5f} (mode {i0}, mu = {mu[i0]:.4f}, k = {np.sqrt(mu[i0]):.4f});"
          f" next modes gamma = {np.sort(1 / wv[wv > 0])[1:4].round(5)}")
    # Weyl check for the V1 outline (Neumann): N(mu) ~ A mu/4pi + P sqrt(mu)/4pi
    P_ = np.sum(np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T))
    Nw = Mm.sum() * mu[-1] / (4 * np.pi) + P_ * np.sqrt(mu[-1]) / (4 * np.pi)
    print(f"  Weyl: {len(mu)} eigenvalues below {mu[-1]:.4f}; two-term Weyl estimate {Nw:.1f}")
    W = F.mexican_hat(Km, Mm, N=10)
    gainv = 1.3 * gcv
    u, tt, snaps = F.grow(W, len(xyz), gainv, T=150.0, dt=0.2, seed=4, record=25)
    lamv = -1 + gainv * wv[i0]
    a0 = np.array([X[:, i0] @ (Mm @ s) for s in snaps])
    print(f"  final pattern: share of the first unstable mode {float((X[:, i0] @ (Mm @ u)) ** 2 / np.sum((X.T @ (Mm @ u))[1:] ** 2)):.3f}")
    out.update(v_xyz=xyz[:, :2], v_tri=V.dofmap.list.copy(), v_u=u, v_mu=mu, v_mode=X[:, i0], v_gc=gcv, v_outline=xy,
               v_lam=lamv)
    K.savedata("ch10_bounded", **out)


# ---------------------------------------------------------------------------------------------- figure
def _seen(tri_obj, u, fwd, n=420, rmax=RMAX, rmin=0.0):
    """Image in the visual field (right hemifield): pixel z -> cortex w = fwd(z) -> interpolated u."""
    interp = mtri.LinearTriInterpolator(tri_obj, u)
    xs = np.linspace(0, rmax, n // 2); ys = np.linspace(-rmax, rmax, n)
    Xg, Yg = np.meshgrid(xs, ys)
    Z = Xg + 1j * Yg
    w = fwd(Z)
    img = np.ma.filled(interp(w.real, w.imag), np.nan)
    img[(np.abs(Z) > rmax) | (np.abs(Z) < rmin)] = np.nan
    return img, [0, rmax, -rmax, rmax]


def figs():
    d = K.loaddata("ch10_bounded")
    fig = plt.figure(figsize=(13.8, 7.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.05, 1.15, 1.15, 0.62], wspace=0.3, hspace=0.42)
    # (a) Neumann ladder check
    ax = fig.add_subplot(gs[0, 0])
    ex, mu = d["r_ex"], d["r_mu"]
    ax.plot(np.arange(len(mu)), ex, "-", color=K.ACC2, lw=1.4, drawstyle="steps-mid", label="exact $\\pi^2(m^2/L_1^2 + n^2/L_2^2)$")
    ax.plot(np.arange(len(mu)), mu, "o", ms=2.6, color=K.ACC, label="FEM (Neumann edges)")
    ax.set_xlabel("eigenvalue number"); ax.set_ylabel("$\\mu$")
    ax.set_title("rectangle: Neumann modes"); ax.legend(fontsize=8.5, loc="upper left")
    # (b) which (m, n) goes first
    ax = fig.add_subplot(gs[0, 1])
    m, n, mue = d["r_m"], d["r_n"], d["r_muex"]
    sel = mue < 3.2
    kk = np.linspace(0, np.sqrt(3.2), 300)
    ax.plot(kk, what(kk ** 2), color=K.GREY, lw=1.2)
    cols = np.where(n[sel] == 0, K.ORANGE, np.where(m[sel] == 0, K.BLUE, K.INK))
    ax.scatter(np.sqrt(mue[sel]), what(mue[sel]), s=9, c=list(cols), zorder=3)
    mc, nc, gc = int(d["r_mc"]), int(d["r_nc"]), float(d["r_gc"])
    ax.plot(np.sqrt(mue[(m == mc) & (n == nc)]), 1 / gc, "o", ms=11, mfc="none", mec=K.ACC2, mew=1.8)
    ax.annotate(f"first unstable $(m,n) = ({mc},{nc})$\n$\\gamma_c = {gc:.4f}$", (np.sqrt(mue[(m == mc) & (n == nc)][0]), 1 / gc),
                xytext=(0, -125), textcoords="offset points", fontsize=9.5, ha="center", color=K.ACC2,
                arrowprops=dict(arrowstyle="-", color=K.ACC2, lw=0.8))
    ax.scatter([], [], s=9, c=K.ORANGE, label="$n = 0$: vertical stripes (tunnel)")
    ax.scatter([], [], s=9, c=K.BLUE, label="$m = 0$: horizontal stripes (funnel)")
    ax.scatter([], [], s=9, c=K.INK, label="both nonzero: checkerboard")
    ax.set_xlabel("$\\sqrt{\\mu_{mn}}$"); ax.set_ylabel("$\\hat w(\\mu_{mn})$")
    ax.set_ylim(-0.6, 2.25); ax.legend(fontsize=8, loc="upper right", handletextpad=0.2)
    ax.set_title("only a discrete set of modes fits")
    # (c) pattern on the rectangle and (d) seen
    tri = mtri.Triangulation(d["r_xyz"][:, 0], d["r_xyz"][:, 1], d["r_tri"])
    ax = fig.add_subplot(gs[0, 2])
    s = np.abs(d["r_u"]).max()
    ax.tripcolor(tri, d["r_u"], cmap="RdBu_r", vmin=-s, vmax=s, shading="gouraud", rasterized=True)
    ax.set_aspect("equal"); ax.set_xlabel("$x_1$ (log eccentricity)"); ax.set_ylabel("$x_2$ (polar angle)")
    ax.set_title(f"grown from noise at $1.3\\,\\gamma_c$")
    ax = fig.add_subplot(gs[0, 3])
    r0 = 1.0
    fwd = lambda z: S * np.log(np.abs(z) / r0) + 1j * (S * np.angle(z) + L2 / 2)
    img, ext = _seen(tri, d["r_u"], fwd, rmax=r0 * np.exp(L1 / S), rmin=r0)
    ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", vmin=-s, vmax=s)
    ax.set_axis_off(); ax.set_title("   seen (right half-field)", fontsize=11)
    # (e) the V1 outline and its first unstable mode
    trv = mtri.Triangulation(d["v_xyz"][:, 0], d["v_xyz"][:, 1], d["v_tri"])
    ax = fig.add_subplot(gs[1, 0])
    q = d["v_mode"]; q = q / np.abs(q).max() * np.sign(q[np.argmax(np.abs(q))])
    ax.tripcolor(trv, q, cmap="PuOr_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
    ax.plot(*np.vstack([d["v_outline"], d["v_outline"][:1]]).T, color=K.INK, lw=0.8)
    ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("V1 outline: first unstable mode")
    ax.text(0.03, 0.03, f"$\\gamma_c = {float(d['v_gc']):.4f}$", transform=ax.transAxes, fontsize=10)
    # (f) the map
    ax = fig.add_subplot(gs[1, 1])
    for r in (1, 3, 9, 27, 54):
        ph = np.linspace(-np.pi / 2, np.pi / 2, 200)
        w = S * np.log(r * np.exp(1j * ph) + A_DIP) - S * np.log(A_DIP)
        ax.plot(w.real, w.imag, color=K.ORANGE, lw=0.9)
    for ph in np.linspace(-np.pi / 2, np.pi / 2, 9):
        r = np.linspace(0, RMAX, 300)
        w = S * np.log(r * np.exp(1j * ph) + A_DIP) - S * np.log(A_DIP)
        ax.plot(w.real, w.imag, color=K.BLUE, lw=0.9)
    ax.plot(*np.vstack([d["v_outline"], d["v_outline"][:1]]).T, color=K.INK, lw=1.2)
    ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("the map $w = S\\log(z + a)$")
    # (g) pattern on V1 and (h) seen
    ax = fig.add_subplot(gs[1, 2])
    s = np.abs(d["v_u"]).max()
    ax.tripcolor(trv, d["v_u"], cmap="RdBu_r", vmin=-s, vmax=s, shading="gouraud", rasterized=True)
    ax.set_aspect("equal"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_title("V1 outline: grown from noise")
    ax = fig.add_subplot(gs[1, 3])
    fwd = lambda z: S * np.log(z + A_DIP) - S * np.log(A_DIP)
    img, ext = _seen(trv, d["v_u"], fwd)
    ax.imshow(img, origin="lower", extent=ext, cmap="RdBu_r", vmin=-s, vmax=s)
    ax.set_axis_off(); ax.set_title("   seen (right half-field)", fontsize=11)
    K.save(fig, "ch10_bounded", wide=True)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["compute", "figs"]:
        globals()[w]()
