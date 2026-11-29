# %% [markdown]
# # K5. A passive cable on a Y-tree, and Rall's 3/2 rule
#
# Study kit for *Wilson–Cowan*, Chapter 13 (the response kernel $\kappa$). Run in the conda env with FEniCSx:
# `~/anaconda3/envs/simmcp/bin/python kit5_cable_rall.py` (or open it as a notebook: the `# %%` lines are cells).
#
# **Honest tool note.** The standard tools for dendrites are NEURON and Arbor (both open source). They do this
# with compartments and are faster and better tested. We use FEniCSx because it is already installed and because the
# weak form makes one beautiful point visible: Kirchhoff's current law at a branch point is a *natural* boundary
# condition, it costs nothing.
#
# **Picture it.** A dendrite is a leaky garden hose. Current injected at a synapse spreads along the hose (axial
# resistance), leaks out through the wall (membrane resistance) and charges the wall (membrane capacitance). The soma,
# far away, sees a PSP that arrives late, is spread out, and is smaller. That is the shape of $\kappa$.
#
# In units of the parent's length constant $\lambda_0$ and the membrane time constant $\tau$, with $d$ the diameter
# relative to the parent, each branch obeys
# $$ d\,\partial_T V = d^2\,\partial_X^2 V - d\,V + q(T)\,\delta(X - X_s). $$
# (Dividing by $d$: $\partial_T V = d\,\partial_X^2 V - V + \dots$, i.e. a branch of diameter $d$ has length constant
# $\lambda = \lambda_0\sqrt d$.) Multiply by a test function $v$, integrate over the whole tree, and integrate the
# second-derivative term by parts. The boundary terms are $d^2\,\partial_X V\,v$ at every branch end. At a sealed end
# they vanish (no axial current). At the branch point $v$ takes one value, so the three boundary terms combine into
# $v\,\sum_b d_b^2\,\partial_X V_b$, and dropping them *imposes* $\sum_b d_b^2\,\partial_XV_b = 0$: the axial currents
# into the branch point add up to zero. Continuity of $V$ is built into the continuous P1 elements.

# %%
import numpy as np
import scipy.sparse.linalg as sla
import matplotlib.pyplot as plt
from mpi4py import MPI
import ufl
import basix.ufl
from dolfinx import fem, mesh


def tree_mesh(branches, h=0.005):
    """branches: (parent index or None, physical length in lambda_0, relative diameter, angle).
    Builds a 1-D interval mesh embedded in 2-D; the branch point is a vertex shared by three cells."""
    X, cells, diam, ends = [np.zeros(2)], [], [], {}
    for b, (par, Lb, d, ang) in enumerate(branches):
        start = 0 if par is None else ends[par]
        n = max(2, int(round(Lb / h)))
        u = np.array([np.cos(ang), np.sin(ang)])
        idx = [start]
        for k in range(1, n + 1):
            X.append(X[start] + u * Lb * k / n); idx.append(len(X) - 1)
        cells += [[idx[k], idx[k + 1]] for k in range(n)]
        diam += [d] * n
        ends[b] = idx[-1]
    X = np.array(X)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "interval", 1, shape=(2,)))
    msh = mesh.create_mesh(MPI.COMM_SELF, np.array(cells, dtype=np.int64), X, dom)
    Q = fem.functionspace(msh, ("DG", 0))
    dfun = fem.Function(Q)
    oi = msh.topology.original_cell_index
    for c in range(len(oi)):
        dfun.x.array[Q.dofmap.cell_dofs(c)[0]] = diam[oi[c]]
    return msh, dfun, X, ends


def matrices(msh, d):
    V = fem.functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    M = fem.assemble_matrix(fem.form(d * u * v * ufl.dx)).to_scipy().tocsc()
    S = fem.assemble_matrix(fem.form(d * d * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + d * u * v * ufl.dx)).to_scipy().tocsc()
    return M, S, V.tabulate_dof_coordinates()[:, :2]


def dof_at(xd, p):
    i = int(np.argmin(np.linalg.norm(xd - np.asarray(p), axis=1)))
    assert np.linalg.norm(xd[i] - p) < 1e-9
    return i


def crank_nicolson(M, S, src, q, T_end, dt, rec, V0=None):
    A = sla.splu((M / dt + 0.5 * S).tocsc()); B = (M / dt - 0.5 * S).tocsc()
    V = np.zeros(M.shape[0]) if V0 is None else V0.copy()
    out = [V[rec].copy()]
    b = np.zeros(M.shape[0])
    for k in range(int(round(T_end / dt))):
        b[:] = 0
        if src is not None:
            b[src] = q((k + 0.5) * dt)
        V = A.solve(B @ V + b)
        out.append(V[rec].copy())
    return np.array(out), V

# %% [markdown]
# ## Check 1: the infinite cable
# On an infinite uniform cable an instantaneous unit charge at $X = 0$ spreads as
# $G(X, T) = (4\pi T)^{-1/2}\,e^{-X^2/4T - T}$: diffusion (the Gaussian) times leak ($e^{-T}$).
# We start from $G(X, 0.02)$ on a long cable and compare later times.

# %%
G = lambda X, T: np.exp(-X ** 2 / (4 * T) - T) / np.sqrt(4 * np.pi * T)
msh, d, X, _ = tree_mesh([(None, 24.0, 1.0, 0.0)])
M, S, xd = matrices(msh, d)
x = xd[:, 0] - 12.0
V = G(x, 0.02); Tnow = 0.02
for T in [0.1, 0.3, 1.0, 2.0]:
    _, V = crank_nicolson(M, S, None, None, T - Tnow, 5e-4, [0], V0=V); Tnow = T
    print(f"T = {T}: max|FEM - G| / max G = {np.max(np.abs(V - G(x, T))) / G(0, T):.1e}")

# %% [markdown]
# ## Check 2: a finite sealed cable in steady state
# Inject a steady current at $X = 0$ of a sealed cable of length $L$. Then $V'' = V$ with $V'(L) = 0$ gives
# $V \propto \cosh(L - X)$, and matching the injected current fixes $V(X) = \cosh(L - X)/\sinh L$ (units $I R_\infty$).
# So the input resistance is $R_\infty\coth L$: larger than for an infinite cable, because the sealed end stops current
# escaping.

# %%
msh, d, X, _ = tree_mesh([(None, 1.0, 1.0, 0.0)])
M, S, xd = matrices(msh, d)
b = np.zeros(M.shape[0]); b[dof_at(xd, [0, 0])] = 1
Vs = sla.spsolve(S, b)
ex = np.cosh(1 - xd[:, 0]) / np.sinh(1)
print(f"V(0) = {Vs[dof_at(xd, [0, 0])]:.5f} (coth 1 = {1/np.tanh(1):.5f}); max rel. error {np.max(np.abs(Vs - ex))/ex.max():.1e}")

# %% [markdown]
# ## Check 3: Kirchhoff at the branch point, numerically
# Steady current into the tip of one daughter. The axial current in branch $b$ near the branch point is
# $d_b^2\,\partial_X V$ (relative units). Their signed sum must vanish.

# %%
LP, LD, ANG = 0.2, 0.8, 0.45
deq = 0.5 ** (2 / 3)
br = [(None, LP, 1.0, 0.0), (0, LD * np.sqrt(deq), deq, ANG), (0, LD * np.sqrt(deq), deq, -ANG)]
h = 0.005
msh, d, X, ends = tree_mesh(br, h)
M, S, xd = matrices(msh, d)
b = np.zeros(M.shape[0]); b[dof_at(xd, X[ends[1]])] = 1
Vs = sla.spsolve(S, b)
J = np.array([LP, 0.0])
cur = []
for (par, Lb, dd, ang) in br:
    u = np.array([np.cos(ang), np.sin(ang)])
    n = max(2, int(round(Lb / h))); hb = Lb / n
    e = -u if par is None else u      # direction pointing away from the junction along this branch
    v0, v1, v2 = (Vs[dof_at(xd, J + e * k * hb)] for k in range(3))
    dV = (-3 * v0 + 4 * v1 - v2) / (2 * hb)            # second-order one-sided derivative, away from the junction
    cur.append(dd ** 2 * dV)
print("outward axial currents at the branch point:", np.round(cur, 5), " sum =", f"{sum(cur):.1e}",
      "(second-order one-sided differences; the sum shrinks as h^2)")

# %% [markdown]
# ## Check 4: Rall's equivalent cylinder
# If $d_0^{3/2} = d_1^{3/2} + d_2^{3/2}$ and the daughters have equal electrotonic lengths with sealed ends, then
# the tree is electrically one cylinder of diameter $d_0$ and electrotonic length $L_P + L_D$, seen from the soma.
# **Why:** in electrotonic coordinates a branch of diameter $d$ has input conductance proportional to $d^{3/2}$
# ($\propto d^2/\lambda$, and $\lambda \propto d^{1/2}$). Average the daughters' voltages weighted by $d_b^{3/2}$:
# the average obeys the same cable equation, joins the parent with a continuous value and, thanks to the 3/2 rule,
# a continuous axial current, and a current $I$ injected into one daughter enters it as if injected into the cylinder.
#
# The cylinder's somatic response is an eigenfunction series. For a unit charge at $X_s$ on a sealed cylinder of length
# $L$: $V(0, T) = \sum_n w_n e^{-a_nT}$ with $a_n = 1 + (n\pi/L)^2$, $w_0 = 1/L$, $w_n = 2\cos(n\pi X_s/L)/L$.
# An alpha-function current $q(T) = (T/t_s)e^{1 - T/t_s}$ is convolved with each mode in closed form.

# %%
ts = 0.025          # 0.5 ms if tau = 20 ms
alpha = lambda T: (T / ts) * np.exp(1 - T / ts) if T > 0 else 0.0


def series_alpha(Xs, T, L=LP + LD, nmax=4000):
    T = np.asarray(T)[None, :]
    n = np.arange(nmax + 1)[:, None]
    a = 1 + (n * np.pi / L) ** 2
    w = np.where(n == 0, 1.0, 2.0) * np.cos(n * np.pi * Xs / L) / L
    c = a - 1 / ts
    return np.sum(w * (np.e / ts) * (np.exp(-T / ts) * (c * T - 1) + np.exp(-a * T)) / c ** 2, axis=0)


def soma_response(d1, d2, L1, L2, Xin=0.8, dt=0.001, T_end=1.5):
    br = [(None, LP, 1.0, 0.0), (0, L1 * np.sqrt(d1), d1, ANG), (0, L2 * np.sqrt(d2), d2, -ANG)]
    msh, d, X, ends = tree_mesh(br)
    M, S, xd = matrices(msh, d)
    # vertex on daughter 1 closest to electrotonic distance Xin from the soma
    u = np.array([np.cos(ANG), np.sin(ANG)])
    n = max(2, int(round(br[1][1] / 0.005))); hb = br[1][1] / n
    k = int(round((Xin - LP) * np.sqrt(d1) / hb))
    p = np.array([LP, 0]) + u * k * hb
    xin = LP + k * hb / np.sqrt(d1)
    out, _ = crank_nicolson(M, S, dof_at(xd, p), alpha, T_end, dt, [dof_at(xd, [0, 0])])
    return np.arange(len(out)) * dt, out[:, 0], xin


fig, ax = plt.subplots(figsize=(7, 4))
for (lab, d1, d2, L1, L2) in [("matched, equal", deq, deq, LD, LD), ("matched, unequal", 0.75, (1 - 0.75 ** 1.5) ** (2 / 3), LD, LD),
                               ("too thick", 0.8, 0.8, LD, LD), ("unequal lengths", deq, deq, LD, 0.4)]:
    t, v, xin = soma_response(d1, d2, L1, L2)
    ser = series_alpha(xin, t)
    print(f"{lab:18s}: max |tree - cylinder| / peak = {np.max(np.abs(v - ser)) / ser.max():.1e}")
    ax.plot(t * 20, v, lw=2, label=lab)
ax.plot(t * 20, ser, "k:", lw=2, label="cylinder (series)")
ax.set_xlabel("time (ms, $\\tau$ = 20 ms)"); ax.set_ylabel("somatic V (units $q R_\\infty$)"); ax.legend()
plt.show()

# %% [markdown]
# ## Try
# 1. Move the synapse along the tree and plot the peak time and the half-width of the somatic PSP against $X$. Why do
#    all the curves share the same tail? *(Late on, the charge has spread over the whole tree, and it leaks out at the
#    common rate $1/\tau$: only the $n = 0$ mode survives.)*
# 2. Add a lumped soma: a point capacitance and conductance at the soma vertex (add $C_s/\Delta T$ and $G_s$ to the
#    soma's diagonal entries). How does the ratio of dendritic to somatic conductance change the shape of $\kappa$?
# 3. Break the 3/2 rule slightly ($d_1 = d_2 = 0.65$) and measure how large the error of the equivalent cylinder is.
# 4. Compare with NEURON or Arbor on the same morphology (an SWC file with three sections). Do the PSPs agree to the
#    discretisation error?
