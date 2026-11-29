"""Addition 12 (WC ch13): why the response kernel kappa has a rise time -- a passive dendrite.

Passive cable on a Y-shaped tree, solved with FEniCSx (P1 elements on a 1-D interval mesh embedded in 2-D;
the branch point is a vertex shared by three cells). In the weak form
    sum_branches  int [ d c dV/dT v + d^2 dV/dX dv/dX + d V v ] dX  =  q(T) v(X_syn)
(X in units of the parent's length constant lambda_0, T in units of tau = R_m C_m, d = diameter / d_0)
the axial term automatically enforces continuity and current conservation (Kirchhoff) at the branch point,
and sealed ends are the natural boundary condition. Time stepping: Crank-Nicolson with the matrices handed to scipy.

NEURON and Arbor (both open source) are the standard tools for this; FEM is used here only because it is installed.

Checks printed: infinite-cable Green's function, finite-cable cosh steady state, Rall's 3/2 equivalence
(matched tree = equivalent cylinder = eigenfunction series; mismatched trees differ).

Run (conda env with dolfinx 0.9):
    flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add12_cable.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse.linalg as sla
from mpi4py import MPI
import ufl
import basix.ufl
from dolfinx import fem, mesh
import figkit as K

# physical parameters (textbook passive values)
RM, CM, RA = 20e3, 1.0, 100.0          # ohm cm^2, uF/cm^2, ohm cm
TAU = RM * CM * 1e-3                   # ms (20 ms)
D0 = 2.0                               # parent diameter, um
LAM0 = np.sqrt(D0 * 1e-4 * RM / (4 * RA)) * 1e4      # um (1000 um)
RINF = 4 * RA * LAM0 * 1e-4 / (np.pi * (D0 * 1e-4) ** 2) / 1e6   # Mohm, input resistance of a semi-infinite parent
TS = 0.5 / TAU                          # alpha-synapse time constant 0.5 ms, in units of tau
IMAX = 0.05                             # nA, peak synaptic current


def alpha(T, ts=TS):
    return np.where(T > 0, (T / ts) * np.exp(1 - T / ts), 0.0)


# ---------------------------------------------------------------------------------------------------------
# meshes
def tree_mesh(branches, h=0.005):
    """branches: list of (parent_branch or None, length_in_lambda0, rel_diameter, direction angle in rad).
    Returns dolfinx mesh, DG0 diameter function, and per-branch arrays of vertex indices (in mesh order) / arc length."""
    X, cells, diam, ends, info = [np.zeros(2)], [], [], {}, []
    for b, (par, Lb, d, ang) in enumerate(branches):
        start = 0 if par is None else ends[par]
        p0 = X[start]
        n = max(2, int(round(Lb / h)))
        u = np.array([np.cos(ang), np.sin(ang)])
        idx = [start]
        for k in range(1, n + 1):
            X.append(p0 + u * Lb * k / n); idx.append(len(X) - 1)
        cells += [[idx[k], idx[k + 1]] for k in range(n)]
        diam += [d] * n
        ends[b] = idx[-1]
        info.append((np.array(idx), np.linspace(0, Lb, n + 1)))
    X = np.array(X); cells = np.array(cells, dtype=np.int64)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "interval", 1, shape=(2,)))
    msh = mesh.create_mesh(MPI.COMM_SELF, cells, X, dom)
    # cell diameters: map original cell order -> dolfinx cell order via midpoints
    Q = fem.functionspace(msh, ("DG", 0))
    dfun = fem.Function(Q)
    oi = msh.topology.original_cell_index
    diam = np.array(diam)
    for c in range(len(oi)):
        dfun.x.array[Q.dofmap.cell_dofs(c)[0]] = diam[oi[c]]
    return msh, dfun, X, info


def matrices(msh, dfun):
    V = fem.functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    d = dfun
    M = fem.assemble_matrix(fem.form(d * u * v * ufl.dx)).to_scipy().tocsc()
    S = fem.assemble_matrix(fem.form(d * d * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + d * u * v * ufl.dx)).to_scipy().tocsc()
    xd = V.tabulate_dof_coordinates()[:, :2]
    return V, M, S, xd


def dof_at(xd, p):
    i = int(np.argmin(np.linalg.norm(xd - np.asarray(p), axis=1)))
    assert np.linalg.norm(xd[i] - p) < 1e-9, "no vertex at the requested point"
    return i


def run(M, S, src, q, T_end, dt, rec, V0=None):
    """Crank-Nicolson for M V' + S V = q(T) e_src; returns times and V at the recording dofs."""
    n = M.shape[0]
    A = (M / dt + 0.5 * S).tocsc(); B = (M / dt - 0.5 * S).tocsc()
    lu = sla.splu(A)
    Vv = np.zeros(n) if V0 is None else V0.copy()
    nt = int(round(T_end / dt))
    out = np.empty((nt + 1, len(rec))); out[0] = Vv[rec]
    b = np.zeros(n)
    for k in range(nt):
        b[:] = 0.0
        if src is not None:
            b[src] = q((k + 0.5) * dt)
        Vv = lu.solve(B @ Vv + b)
        out[k + 1] = Vv[rec]
    return np.arange(nt + 1) * dt, out, Vv


# ---------------------------------------------------------------------------------------------------------
# geometry of the trees (X in parent lambda units)
LP, LD = 0.2, 0.8                      # electrotonic lengths of parent and daughters
ANG = 0.45


def daughter_len(d_rel, Lelec):
    """physical length (in lambda_0) of a branch of relative diameter d_rel with electrotonic length Lelec"""
    return Lelec * np.sqrt(d_rel)


def make_tree(d1, d2, L1=LD, L2=LD, h=0.004):
    return [(None, LP, 1.0, 0.0), (0, daughter_len(d1, L1), d1, ANG), (0, daughter_len(d2, L2), d2, -ANG)]


D_EQ = 0.5 ** (2 / 3)                   # equal daughters with d1^1.5 + d2^1.5 = 1
D_A, D_B = 0.75, (1 - 0.75 ** 1.5) ** (2 / 3)   # unequal daughters, still matched


def series_alpha(Xs, T, L=LP + LD, nmax=4000, ts=TS):
    """Eigenfunction series for the sealed cylinder of length L: somatic V(0, T) for an alpha current injected at Xs.
    Mode n has decay rate a_n = 1 + (n pi / L)^2 and weight w_n = (2 - [n = 0]) cos(n pi Xs / L) / L; each mode is
    convolved with the alpha function in closed form:
        int_0^T e^{-a (T-s)} (s/ts) e^{1 - s/ts} ds = (e/ts) [e^{-T/ts} (c T - 1) + e^{-a T}] / c^2,  c = a - 1/ts."""
    T = np.asarray(T, float)[None, :]
    n = np.arange(0, nmax + 1)[:, None]
    a = 1 + (n * np.pi / L) ** 2
    w = np.where(n == 0, 1.0, 2.0) * np.cos(n * np.pi * Xs / L) / L
    c = a - 1 / ts
    modes = (np.e / ts) * (np.exp(-T / ts) * (c * T - 1) + np.exp(-a * T)) / c ** 2
    return np.sum(w * modes, axis=0)


# ---------------------------------------------------------------------------------------------------------
def checks():
    res = {}
    # (1) infinite cable: start from G(X, T0), compare with G(X, T) later
    G = lambda X, T: np.exp(-X ** 2 / (4 * T) - T) / np.sqrt(4 * np.pi * T)
    msh, dfun, X, info = tree_mesh([(None, 24.0, 1.0, 0.0)], h=0.005)
    V, M, S, xd = matrices(msh, dfun)
    xs = xd[:, 0] - 12.0
    order = np.argsort(xs)
    T0, dt = 0.02, 0.0005
    V0 = G(xs, T0)
    snaps, errs = {}, {}
    Vv = V0
    Tnow = T0
    for Tk in [0.1, 0.3, 1.0, 2.0]:
        _, _, Vv = run(M, S, None, None, Tk - Tnow, dt, [0], V0=Vv)
        Tnow = Tk
        ex = G(xs, Tk)
        errs[Tk] = np.max(np.abs(Vv - ex)) / ex.max()
        snaps[Tk] = Vv[order]
        print(f"[check 1] infinite cable, T = {Tk}: max |FEM - G| / max G = {errs[Tk]:.2e}")
    res["green_x"] = xs[order]; res["green_T"] = np.array(list(snaps)); res["green_V"] = np.array(list(snaps.values()))
    res["green_err"] = np.array(list(errs.values()))
    # (2) finite sealed cable of length L = 1, steady current at X = 0: V = coth(L) cosh(L - X)/cosh(L) ... in units of I R_inf
    Lc = 1.0
    msh, dfun, X, info = tree_mesh([(None, Lc, 1.0, 0.0)], h=0.005)
    V, M, S, xd = matrices(msh, dfun)
    b = np.zeros(M.shape[0]); b[dof_at(xd, [0, 0])] = 1.0
    Vs = sla.spsolve(S, b)
    xs = xd[:, 0]; o = np.argsort(xs)
    ex = np.cosh(Lc - xs) / np.sinh(Lc)
    err = np.max(np.abs(Vs - ex)) / ex.max()
    print(f"[check 2] finite cable L = 1, steady state: V(0) = {Vs[o][0]:.5f} (theory coth 1 = {1/np.tanh(1):.5f}), "
          f"V(L)/V(0) = {Vs[o][-1]/Vs[o][0]:.5f} (theory 1/cosh 1 = {1/np.cosh(1):.5f}), max rel. error {err:.1e}")
    res["cosh_x"] = xs[o]; res["cosh_V"] = Vs[o]
    return res


def psp_tree(branches, syn_points, T_end=3.0, dt=0.001):
    msh, dfun, X, info = tree_mesh(branches)
    V, M, S, xd = matrices(msh, dfun)
    soma = dof_at(xd, [0, 0])
    outs = []
    for p in syn_points:
        src = dof_at(xd, p)
        t, o, _ = run(M, S, src, lambda T: alpha(T), T_end, dt, [soma])
        outs.append(o[:, 0])
    return t, np.array(outs), X, info


def point_on(info_b, Xel, d_rel, X):
    """vertex coordinate at electrotonic distance Xel along a daughter (Xel measured from the branch point)"""
    idx, s = info_b
    k = int(np.argmin(np.abs(s / np.sqrt(d_rel) - Xel)))
    return X[idx[k]], s[k] / np.sqrt(d_rel)


def main():
    res = checks()
    scaleV = IMAX * RINF                   # mV per unit dimensionless voltage x (charge in tau units)
    # ---------- (3) somatic PSPs for synapses at increasing electrotonic distance on the matched tree
    br = make_tree(D_EQ, D_EQ)
    msh, dfun, X, info = tree_mesh(br)
    dists = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    pts, xact = [], []
    for Xd in dists:
        if Xd <= LP:
            pts.append(np.array([Xd, 0.0])); xact.append(Xd)
        else:
            p, xel = point_on(info[1], Xd - LP, D_EQ, X); pts.append(p); xact.append(LP + xel)
    t, psp, X, info = psp_tree(br, pts)
    dt = t[1] - t[0]
    # series for the equivalent cylinder (same input, same X)
    ser = np.array([series_alpha(Xd, t) for Xd in xact])  # at the vertex actually used
    for k, Xd in enumerate(dists):
        e = np.max(np.abs(psp[k] - ser[k])) / psp[k].max()
        tp = t[np.argmax(psp[k])] * TAU
        above = t[psp[k] > psp[k].max() / 2] * TAU
        print(f"[PSP] X = {Xd:.1f}: peak {psp[k].max()*scaleV:.3f} mV at {tp:.2f} ms, half-width {above[-1]-above[0]:.2f} ms, "
              f"|FEM - series| / peak = {e:.1e}")
    # ---------- (4) Rall: input on one daughter at X = 0.8 (electrotonic, from soma) for trees
    Xin = 0.8
    trees = {"matched, equal daughters": (D_EQ, D_EQ, LD, LD),
             "matched, unequal daughters": (D_A, D_B, LD, LD),
             "mismatched: daughters too thick": (0.8, 0.8, LD, LD),
             "mismatched: unequal lengths": (D_EQ, D_EQ, LD, 0.4)}
    rall = {}
    for name, (d1, d2, L1, L2) in trees.items():
        brt = make_tree(d1, d2, L1, L2)
        msh, dfun, Xt, inf = tree_mesh(brt)
        p, xel = point_on(inf[1], Xin - LP, d1, Xt)
        tt, o, _, _ = psp_tree(brt, [p])
        rall[name] = o[0]
        print(f"[Rall] {name}: synapse vertex at X = {LP + xel:.4f}")
    cyl = series_alpha(LP + xel, t)
    # input on the soma side as well
    for name, v in rall.items():
        e = np.max(np.abs(v - cyl)) / cyl.max()
        print(f"[Rall] {name}: peak {v.max()*scaleV:.4f} mV vs cylinder {cyl.max()*scaleV:.4f} mV, max |diff|/peak = {e:.2e}")
        res[f"rall_err_{name.split(':')[0].split(',')[0]}_{name[-9:]}"] = e
    print(f"units: tau = {TAU:g} ms, lambda_0 = {LAM0:.0f} um, R_inf(parent) = {RINF:.0f} Mohm, I_max = {IMAX} nA, "
          f"tau_syn = {TS*TAU:g} ms; daughters d = {D_EQ*D0:.3f} um (equal), {D_A*D0:.2f} / {D_B*D0:.3f} um (unequal)")

    K.savedata("ch13_cable", t_ms=t * TAU, psp_mV=psp * scaleV, series_mV=ser * scaleV, dists=np.array(dists),
               rall_mV=np.array([v * scaleV for v in rall.values()]), rall_names=np.array(list(rall)),
               cyl_mV=cyl * scaleV, tree_xy=X * LAM0, **{k: v for k, v in res.items() if not k.startswith("rall_err")})

    # ---------------- main figure
    cols = [K.INK, K.BLUE, K.ACC, K.GREEN, K.ORANGE, K.ACC2]
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [0.9, 1.25, 1.15]})
    ax = axs[0]
    _, _, Xg, infg = tree_mesh(br)
    for b, (idx, s) in enumerate(infg):
        d = br[b][2]
        ax.plot(Xg[idx, 0] * LAM0, Xg[idx, 1] * LAM0, color=K.GREY, lw=7 * d, solid_capstyle="round", zorder=1)
    ax.plot(0, 0, "o", ms=13, color=K.INK, zorder=3)
    ax.text(-25, -60, "soma\n(record)", ha="center", va="top", fontsize=9)
    for k, p in enumerate(pts):
        if k == 0:
            continue
        ax.plot(p[0] * LAM0, p[1] * LAM0, "v", ms=9, color=cols[k], zorder=4)
        ax.annotate(f"$X = {dists[k]:.1f}$", p * LAM0, xytext=(-8, 9), textcoords="offset points", fontsize=8.5,
                    color=cols[k], ha="right", va="bottom")
    ax.set_aspect("equal"); ax.set_xlabel("µm"); ax.set_ylabel("µm")
    ax.set_xlim(-90, 1000); ax.set_ylim(-400, 470)
    ax.set_title("a Y-tree obeying Rall's 3/2 rule")
    ax = axs[1]
    for k, Xd in enumerate(dists):
        ax.plot(t * TAU, psp[k] * scaleV, color=cols[k], lw=2, label=f"synapse at $X = {Xd:.1f}$")
        ax.plot(t[::12] * TAU, ser[k][::12] * scaleV, "o", ms=2.6, color=cols[k], mfc="white", mew=0.8)
    ax.set_xlim(0, 30); ax.set_xlabel("time after the input spike (ms)"); ax.set_ylabel("somatic PSP (mV)")
    ax.set_yscale("log"); ax.set_ylim(1e-2, 2 * psp.max() * scaleV)
    ax.legend(fontsize=8.2, loc="upper right", ncol=1)
    ax.set_title("farther synapses: later, broader, smaller")
    ax.text(0.40, 0.05, "lines: FEniCSx on the tree\ncircles: series for the equivalent cylinder", transform=ax.transAxes,
            fontsize=8.3, color=K.INK, bbox=K.BOX)
    ax = axs[2]
    rc = [K.ACC, K.BLUE, K.ACC2, K.ORANGE]
    ls = ["-", "--", "-", "-."]
    for (name, v), c, l in zip(rall.items(), rc, ls):
        ax.plot(t * TAU, v * scaleV, color=c, lw=2, ls=l, label=name)
    ax.plot(t[::12] * TAU, cyl[::12] * scaleV, "o", ms=3, color=K.INK, mfc="white", mew=0.8, label="equivalent cylinder (series)")
    ax.set_xlim(0, 30); ax.set_xlabel("time after the input spike (ms)"); ax.set_ylabel("somatic PSP (mV)")
    ax.set_ylim(0, 1.18)
    ax.legend(fontsize=8.0, loc="upper right")
    ax.set_title(f"input on one daughter at $X = {Xin}$")
    fig.tight_layout()
    K.save(fig, "ch13_cable", wide=True)

    # ---------------- checks figure (kit / appendix)
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 3.9))
    ax = axs[0]
    G = lambda X, T: np.exp(-X ** 2 / (4 * T) - T) / np.sqrt(4 * np.pi * T)
    gc = [K.ACC2, K.ORANGE, K.BLUE, K.ACC]
    for Tk, Vk, c in zip(res["green_T"], res["green_V"], gc):
        x = res["green_x"]; sel = np.abs(x) < 5
        ax.plot(x[sel], Vk[sel], color=c, lw=2.2, label=f"$T = {Tk:g}$")
        ax.plot(x[sel][::40], G(x[sel][::40], Tk), "o", ms=3.5, color=K.INK, mfc="white", mew=0.8)
    ax.set_xlabel("distance $X$ (length constants)"); ax.set_ylabel("$V$")
    ax.set_title("infinite cable: FEM (lines) vs $G(X,T)$ (circles)")
    ax.legend(fontsize=8.5)
    ax = axs[1]
    ax.plot(res["cosh_x"], res["cosh_V"], color=K.ACC, lw=2.4, label="FEM, steady current at $X = 0$")
    xx = res["cosh_x"][::25]
    ax.plot(xx, np.cosh(1 - xx) / np.sinh(1), "o", ms=4, color=K.INK, mfc="white", label="$\\cosh(L - X)/\\sinh L$")
    ax.set_xlabel("distance $X$ (length constants)"); ax.set_ylabel("$V / (I R_\\infty)$")
    ax.set_title("sealed cable, $L = 1$: the cosh steady state"); ax.legend(fontsize=8.5)
    fig.tight_layout()
    K.save(fig, "ch13_cable_checks", wide=True)


if __name__ == "__main__":
    main()
