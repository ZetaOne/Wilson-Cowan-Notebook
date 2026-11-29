"""Addition (item 5), part 2 of 2: the stationary 2-D Fokker–Planck density of the Benayoun et al. (2010) E–I
network (Chapter 19), solved with FEniCSx on [0, 1]^2 with zero-flux edges, against the Lyapunov (linear-noise)
Gaussian and against long Gillespie runs (data/ch19_fpcloud_gill.npz from add05_fpcloud_gillespie.py).

Model (Kramers–Moyal truncation of the master equation, the 2-D version of (19.2)):
  F_E = -alpha E + (1 - E) f(s),  F_I = -alpha I + (1 - I) f(s),  s = wE E - wI I + h,  f = tanh for s > 0, else 0
  FP diffusion D = diag(alpha E + (1 - E) f(s), alpha I + (1 - I) f(s)) / (2N)
Scheme: P1 elements on a graded gmsh mesh (size 0.001 at the fixed point, along the diagonal and along the edges
E = 0, I = 0; 0.03 elsewhere); algebraic flux correction (discrete upwinding)
keeps the density positive and the scheme conservative (see scripts/simmcp/additions/fpfem.py).

Needs dolfinx (conda env simmcp):
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add05_fpcloud.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import brentq
import ufl
import figkit as K
import fpfem as P

ALPHA, H, W0, NN = 0.1, 0.001, 0.2, 800
SUMS = [0.8, 1.8, 13.8]
COLS = [K.BLUE, K.ACC, K.ACC2]
CLOUD = LinearSegmentedColormap.from_list("cloud", ["#ffffff", "#cfe8ea", "#5fb3ba", "#0e7c86", "#173f5f", "#1d232b"])


def fnum(s):
    return np.where(s > 0, np.tanh(np.maximum(s, 0)), 0.0)


def model(tot, N=NN):
    wE, wI = (tot + W0) / 2, (tot - W0) / 2

    def fu(s):
        return ufl.conditional(ufl.gt(s, 0), ufl.tanh(s), 0.0)

    def drift(X):
        f = fu(wE * X[0] - wI * X[1] + H)
        return [-ALPHA * X[0] + (1 - X[0]) * f, -ALPHA * X[1] + (1 - X[1]) * f]

    def diff(X):
        f = fu(wE * X[0] - wI * X[1] + H)
        return [[(ALPHA * X[0] + (1 - X[0]) * f) / (2 * N), 0], [0, (ALPHA * X[1] + (1 - X[1]) * f) / (2 * N)]]

    def Fn(E, I):
        f = fnum(wE * E - wI * I + H)
        return [-ALPHA * E + (1 - E) * f, -ALPHA * I + (1 - I) * f]

    def Dn(E, I):
        f = fnum(wE * E - wI * I + H)
        return np.minimum(ALPHA * E + (1 - E) * f, ALPHA * I + (1 - I) * f) / (2 * N)
    return drift, diff, Fn, Dn


def sigma0():
    return brentq(lambda x: -ALPHA * x + (1 - x) * np.tanh(W0 * x + H), 1e-6, 0.999)


def lna(tot, N=NN):
    """Jacobian at the fixed point, noise covariance Q = diag(B, B)/N, and the Lyapunov covariance."""
    s0 = sigma0()
    Fn = model(tot, N)[2]
    A = P.jacobian(Fn, (s0, s0))
    B = ALPHA * s0 + (1 - s0) * np.tanh(W0 * s0 + H)
    Q = np.diag([B, B]) / N
    return A, Q, P.lyapunov_gauss(A, Q), s0


def solve(tot, N=NN, hb=0.001, verbose=True):
    """Graded gmsh mesh (Delaunay quality, so the P1 matrix is nearly an M-matrix and the flux correction stays
    small where the probability is): size hb near the fixed point, along the diagonal band where the cloud
    stretches, and along the two edges E = 0 and I = 0 where the bursts' silent phase piles up; 0.03 elsewhere."""
    drift, diff, Fn, Dn = model(tot, N)
    s0 = sigma0()
    if N == NN:
        msh, _ = P.rect_mesh((0, 1, 0, 1), 0.03, spots=[(s0, s0, hb, 0.04, 0.2)],
                             seg=[(0, 0, 0.75, 0.75, hb, 0.03, 0.2), (0, 0, 0, 0.6, hb, 0.01, 0.1), (0, 0, 0.6, 0, hb, 0.01, 0.1)])
    else:                                            # small-noise check: a disc around the fixed point scaled with 1/sqrt(N)
        k = np.sqrt(NN / N)
        msh, _ = P.rect_mesh((0, 1, 0, 1), 0.03, spots=[(s0, s0, 0.0025 * k, 0.15 * k, 0.15 * k + 0.1)])
    fp = P.FP(msh, drift, diff)
    fp.stationary()
    fp.afc_w = P.afc_weight(fp)
    if verbose:
        print(f"  {len(fp.p)} dofs; density-weighted share of flux correction {fp.afc_w:.1e}")
    return fp


def moments(fp):
    p = np.maximum(fp.p, 0.0)
    w = fp.m * p
    x = fp.xy
    mu = w @ x
    C = np.einsum("n,ni,nj->ij", w, x - mu, x - mu)
    return mu, C


def marginal(fp, u, edges):
    """Density of u . x from lumped nodal weights."""
    w = fp.m * np.maximum(fp.p, 0.0)
    h, _ = np.histogram(fp.xy @ u, bins=edges, weights=w)
    return h / np.diff(edges)


def nullclines(tot, E):
    wE, wI = (tot + W0) / 2, (tot - W0) / 2
    out = []
    for target in ("E", "I"):
        I = np.full_like(E, np.nan)
        for k, e in enumerate(E):
            if target == "E":
                F = lambda i: -ALPHA * e + (1 - e) * fnum(wE * e - wI * i + H)
            else:
                F = lambda i: -ALPHA * i + (1 - i) * fnum(wE * e - wI * i + H)
            try:
                I[k] = brentq(F, 0, 1)
            except ValueError:
                pass
        out.append(I)
    return out


def main():
    G = K.loaddata("ch19_fpcloud_gill")
    us, ud = np.array([0.5, 0.5]), np.array([0.5, -0.5])
    gx = np.linspace(0, 1, 301)
    out, rows = {}, []
    fps = {}
    for tot in SUMS:
        print(f"w_E + w_I = {tot}")
        fp = solve(tot)
        fps[tot] = fp
        mu, C = moments(fp)
        A, Q, CL, s0 = lna(tot)
        ev = np.linalg.eigvals(A)
        vS, vD = us @ C @ us, ud @ C @ ud
        lS, lD = us @ CL @ us, ud @ CL @ ud
        gS, gD = float(np.var(G[f"S{tot}"])), float(np.var(G[f"D{tot}"]))
        gm = G[f"mean{tot}"]
        # probability within 0.02 of the E = 0 edge (the burst-free, nearly silent state)
        edge_fem = (fp.m * np.maximum(fp.p, 0))[fp.xy[:, 0] < 0.02].sum()
        Hh, edges = G[f"H{tot}"], G["edges"]
        de = edges[1] - edges[0]
        edge_g = Hh[:, edges[:-1] < 0.0199].sum() * de * de
        rows.append((tot, mu, gm, vS, gS, lS, vD, gD, lD, edge_fem, edge_g))
        print(f"  eigenvalues of A: {ev.real.round(4)}; dofs {len(fp.p)}; mass {fp.m @ fp.p:.12f}; "
              f"min p / max p = {fp.p.min() / fp.p.max():.1e}; residual {fp.residual:.1e}; "
              f"flux-correction share {fp.afc_w:.1e}")
        print(f"  mean  FEM ({mu[0]:.4f}, {mu[1]:.4f})   Gillespie ({gm[0]:.4f}, {gm[1]:.4f})   fixed point {s0:.4f}")
        print(f"  Var Sigma  FEM {vS:.3e}  Gillespie {gS:.3e}  Lyapunov {lS:.3e}")
        print(f"  Var Delta  FEM {vD:.3e}  Gillespie {gD:.3e}  Lyapunov {lD:.3e}")
        print(f"  ratio      FEM {vS / vD:.1f}  Gillespie {gS / gD:.1f}  Lyapunov {lS / lD:.1f}")
        print(f"  P(E < 0.02)  FEM {edge_fem:.3f}  Gillespie {edge_g:.3f}")
        Z, _, _ = fp.on_grid(np.maximum(fp.p, 0), gx, gx)
        out[f"grid{tot}"] = Z.astype(np.float32)
        out[f"C{tot}"] = C; out[f"CL{tot}"] = CL; out[f"mu{tot}"] = mu
    out["gx"] = gx
    out["table"] = np.array([[r[0], r[3], r[4], r[5], r[6], r[7], r[8]] for r in rows])

    # ---- convergence of FEM to the linear-noise Gaussian as N grows (w_E + w_I = 0.8): N C should tend to N C_L
    conv = []
    for N in (800, 8000, 80000):
        fp = solve(0.8, N=N, verbose=False)
        mu, C = moments(fp)
        CL = lna(0.8, N)[2]
        conv.append((N, N * C[0, 0], N * CL[0, 0], N * C[0, 1], N * CL[0, 1], np.abs(C - CL).max() / np.abs(CL).max()))
        print(f"  N = {N}: N C_EE FEM {N * C[0, 0]:.4f}  LNA {N * CL[0, 0]:.4f};  N C_EI FEM {N * C[0, 1]:.4f}  LNA {N * CL[0, 1]:.4f};"
              f"  max rel. diff {conv[-1][-1]:.3f}")
    out["conv"] = np.array(conv)

    # ---- Galerkin without flux correction, to show why the correction is needed (w_E + w_I = 1.8, coarse mesh)
    drift, diff, Fn, Dn = model(1.8)
    msh, _ = P.rect_mesh((0, 1, 0, 1), 0.04, spots=[(sigma0(), sigma0(), 0.004, 0.03, 0.25)],
                         seg=[(0, 0, 0.9, 0.9, 0.006, 0.03, 0.3)])
    fpg = P.FP(msh, drift, diff)
    pg = fpg.stationary(low=False)
    pa = fpg.stationary(low=True)
    print(f"  plain Galerkin on the starting mesh ({len(pg)} dofs): min p / max p = {pg.min() / pg.max():.3f}; "
          f"with flux correction: {pa.min() / pa.max():.1e}")
    out["galerkin_minratio"] = pg.min() / pg.max()

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(13.4, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1], hspace=0.32, wspace=0.28)
    E = np.linspace(0.001, 0.999, 300)
    lev = np.arange(-1, 5.01, 1.0)
    for j, (tot, col) in enumerate(zip(SUMS, COLS)):
        ax = fig.add_subplot(gs[0, j])
        Z = out[f"grid{tot}"]
        L = np.log10(np.maximum(Z, 1e-30))
        im = ax.imshow(np.clip(L, -1, 4.5), origin="lower", extent=(0, 1, 0, 1), cmap=CLOUD, vmin=-1, vmax=4.5)
        nE, nI = nullclines(tot, E)
        ax.plot(E, nE, color=K.ACC2, lw=1.3, label="$\\dot E = 0$")
        ax.plot(E, nI, color=K.BLUE, lw=1.3, ls="--", label="$\\dot I = 0$")
        Hh, edges = G[f"H{tot}"], G["edges"]
        c = 0.5 * (edges[1:] + edges[:-1])
        Hs = Hh.copy()
        for _ in range(2):                          # light 5-point smoothing of the histogram before contouring
            Hs[1:-1, 1:-1] = (4 * Hs[1:-1, 1:-1] + Hs[:-2, 1:-1] + Hs[2:, 1:-1] + Hs[1:-1, :-2] + Hs[1:-1, 2:]) / 8
        cs = ax.contour(c, c, np.log10(np.maximum(Hs, 1e-30)), levels=[0, 1, 2], colors=[K.ORANGE], linewidths=1.0)
        ax.plot(rows[j][2][0], rows[j][2][1], "+", color=K.ORANGE, ms=9, mew=1.6)
        ax.plot(sigma0(), sigma0(), "o", ms=7, color="#f2c14e", mec=K.INK, zorder=6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xlabel("$E$"); ax.set_ylabel("$I$")
        ax.set_title(f"$w_E + w_I = {tot}$")
        if j == 0:
            ax.plot([], [], color=K.ORANGE, lw=1.0, label="Gillespie, $\\log_{10}p = 0, 1, 2$")
            ax.legend(fontsize=8, loc="upper left")
    cax = fig.add_axes([0.92, 0.555, 0.010, 0.30], label="<colorbar>")
    cb = fig.colorbar(im, cax=cax); cb.set_label("$\\log_{10} p(E, I)$ (FEM)", fontsize=10)

    # marginals of Sigma (log scale) and Delta
    axS = fig.add_subplot(gs[1, 0]); axD = fig.add_subplot(gs[1, 1]); axR = fig.add_subplot(gs[1, 2])
    eS = np.linspace(0, 1, 201); eD = np.linspace(-0.08, 0.08, 161)
    for j, (tot, col) in enumerate(zip(SUMS, COLS)):
        fp = fps[tot]
        CL = out[f"CL{tot}"]; s0 = sigma0()
        cS = 0.5 * (eS[1:] + eS[:-1]); cD = 0.5 * (eD[1:] + eD[:-1])
        mS = marginal(fp, us, eS); mD = marginal(fp, ud, eD)
        hS, _ = np.histogram(G[f"S{tot}"], bins=eS, density=True)
        hD, _ = np.histogram(G[f"D{tot}"], bins=eD, density=True)
        vS, vD = us @ CL @ us, ud @ CL @ ud
        axS.semilogy(cS, mS, color=col, lw=1.8, label=f"{tot}")
        axS.semilogy(cS[::3], np.where(hS > 0, hS, np.nan)[::3], "o", ms=2.6, color=col, alpha=0.6)
        axS.semilogy(cS, np.exp(-(cS - s0) ** 2 / (2 * vS)) / np.sqrt(2 * np.pi * vS), color=col, lw=1.0, ls=":")
        axD.plot(cD, mD, color=col, lw=1.8)
        axD.plot(cD[::3], hD[::3], "o", ms=2.6, color=col, alpha=0.6)
        axD.plot(cD, np.exp(-cD ** 2 / (2 * vD)) / np.sqrt(2 * np.pi * vD), color=col, lw=1.0, ls=":")
        out[f"mS{tot}"] = mS; out[f"mD{tot}"] = mD
    axS.set_ylim(1e-2, 60); axS.set_xlim(0, 1)
    axS.set_xlabel("$\\Sigma = (E + I)/2$"); axS.set_ylabel("marginal density")
    axS.set_title("sum: long tails towards silence")
    axS.plot([], [], color=K.INK, lw=1.8, label="FEM"); axS.plot([], [], "o", color=K.INK, ms=3, label="Gillespie")
    axS.plot([], [], color=K.INK, lw=1.0, ls=":", label="Lyapunov Gaussian")
    axS.legend(fontsize=8, ncol=2, title="$w_E + w_I$", title_fontsize=8, loc="upper left")
    axD.set_xlabel("$\\Delta = (E - I)/2$"); axD.set_ylabel("marginal density")
    axD.set_title("difference: narrow, nearly Gaussian")
    # variance ratio
    tab = out["table"]
    x = np.arange(3)
    for k, (lab, iS, iD, mk, colr) in enumerate([("FEM", 1, 4, "s", K.ACC), ("Gillespie", 2, 5, "o", K.ORANGE), ("Lyapunov (LNA)", 3, 6, "D", K.INK)]):
        axR.semilogy(x + (k - 1) * 0.12, tab[:, iS] / tab[:, iD], mk, ms=7, color=colr, mfc="white" if k == 2 else colr, label=lab)
    axR.set_xticks(x, [str(s) for s in SUMS]); axR.set_xlabel("$w_E + w_I$")
    axR.set_ylabel("$\\mathrm{Var}\\,\\Sigma / \\mathrm{Var}\\,\\Delta$")
    axR.set_title("stretch of the cloud along the diagonal")
    axR.set_xlim(-0.5, 2.5); axR.legend(fontsize=8.5, loc="upper left")
    K.savedata("ch19_fpcloud", **out)
    fig.subplots_adjust(left=0.06, right=0.9, top=0.95, bottom=0.07)
    K.save(fig, "ch19_fpcloud", wide=True)


if __name__ == "__main__":
    main()
