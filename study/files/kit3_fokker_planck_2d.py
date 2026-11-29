# %% [markdown]
# # K3 · The 2-D Fokker–Planck equation for the balanced E–I network
#
# Chapter 19 of *Wilson–Cowan* shows single noisy trajectories of the Benayoun et al. (2010) network. Here we
# compute the whole stationary cloud $p(E, I)$ at once, by solving the Fokker–Planck equation with finite elements
# (FEniCSx/dolfinx 0.9), and check it against the linear-noise (Lyapunov) Gaussian.
#
# **Picture it.** Probability is a fluid on the $(E, I)$ square. The drift $\vec F$ carries it towards the fixed
# point; diffusion spreads it down its own gradient. The stationary cloud is where the two balance:
# $$\nabla\cdot\vec J = 0, \qquad J_i = F_i\,p - \partial_i(D_{ii}\,p),$$
# with no flux through the edges.
#
# Run with the conda env that has dolfinx: `~/anaconda3/envs/simmcp/bin/python kit3_fokker_planck_2d.py`
# (or open it as a notebook in VS Code / Jupytext; each `# %%` is a cell).

# %%
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq
from mpi4py import MPI
import ufl
from dolfinx import fem, mesh

ALPHA, H, W0, N = 0.1, 0.001, 0.2, 800      # Benayoun et al.: decay rate per ms, input, w_E - w_I, neurons per population
TOT = 0.8                                     # w_E + w_I; try 1.8 (exercise 3)
wE, wI = (TOT + W0) / 2, (TOT - W0) / 2
s0 = brentq(lambda x: -ALPHA * x + (1 - x) * np.tanh(W0 * x + H), 1e-6, 0.999)
print("fixed point E = I =", round(s0, 4))

# %% [markdown]
# ## The model
# Kramers–Moyal truncation of the master equation (the 2-D version of (19.2)): drift
# $F_E = -\alpha E + (1-E)f(s)$, $F_I = -\alpha I + (1-I)f(s)$ with $s = w_EE - w_II + h$, and diffusion
# $D_{EE} = [\alpha E + (1-E)f(s)]/2N$ (up plus down rates, as in $B$ of (19.2)), the same for $I$.
#
# For $w_E + w_I = 0.8$ the cloud is small (standard deviations of a few hundredths), so we solve on a window
# around the fixed point, with a uniform mesh fine enough that the drift is resolved (cell Péclet number < 1).

# %%
win = (s0 - 0.2, s0 + 0.2)
msh = mesh.create_rectangle(MPI.COMM_SELF, [np.array([win[0], win[0]]), np.array([win[1], win[1]])], [200, 200],
                            mesh.CellType.triangle, diagonal=mesh.DiagonalType.crossed)
V = fem.functionspace(msh, ("Lagrange", 1))
X = ufl.SpatialCoordinate(msh)
f = ufl.conditional(ufl.gt(wE * X[0] - wI * X[1] + H, 0), ufl.tanh(wE * X[0] - wI * X[1] + H), 0.0)
F = ufl.as_vector([-ALPHA * X[0] + (1 - X[0]) * f, -ALPHA * X[1] + (1 - X[1]) * f])
D = ufl.as_matrix([[(ALPHA * X[0] + (1 - X[0]) * f) / (2 * N), 0], [0, (ALPHA * X[1] + (1 - X[1]) * f) / (2 * N)]])
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
J = F * p - ufl.div(D * p)                        # flux of the trial function
A = fem.assemble_matrix(fem.form(-ufl.inner(J, ufl.grad(v)) * ufl.dx)).to_scipy().tocsr()
m = fem.assemble_vector(fem.form(v * ufl.dx)).array.copy()      # integral of each hat function
xy = V.tabulate_dof_coordinates()[:, :2]
print(A.shape[0], "unknowns;  column sums of A (should be 0):", np.abs(np.asarray(A.sum(axis=0))).max())

# %% [markdown]
# **Why the column sums vanish.** Row $i$ of $A\vec p$ is the flux into hat function $\phi_i$. Summing over $i$ uses
# $\sum_i\phi_i = 1$, whose gradient is zero: total probability is conserved exactly by the discrete scheme.
#
# ## Keeping the density positive
# Where drift dominates diffusion, Galerkin finite elements produce positive off-diagonal entries and the solution
# wiggles below zero. *Discrete upwinding* (Kuzmin & Turek 2002) adds, between each pair of nodes, the smallest
# symmetric artificial diffusion $d_{ij} = \max(0, A_{ij}, A_{ji})$ that removes them. The corrected matrix is a
# singular M-matrix with zero column sums, so its null vector is positive, and conservation is untouched.

# %%
def upwind(A):
    Ao = A.tocoo(); off = Ao.row != Ao.col
    O = sp.coo_matrix((Ao.data[off], (Ao.row[off], Ao.col[off])), shape=A.shape).tocsr()
    Dm = O.maximum(O.T); Dm.data = np.maximum(Dm.data, 0); Dm.eliminate_zeros()
    return (A + sp.diags(np.asarray(Dm.sum(axis=1)).ravel()) - Dm).tocsr(), Dm.nnz // 2


def stationary(A, m):
    """A p = 0 with sum m p = 1, as a bordered system (nonsingular because 1^T A = 0)."""
    n = A.shape[0]
    M = sp.bmat([[A, sp.csr_matrix(np.ones((n, 1)))], [sp.csr_matrix(m[None, :]), None]], format="csc")
    rhs = np.zeros(n + 1); rhs[-1] = 1
    return spla.spsolve(M, rhs)[:n]


Alow, ncorr = upwind(A)
pg = stationary(A, m)          # plain Galerkin
pl = stationary(Alow, m)       # flux-corrected
print(f"corrected node pairs: {ncorr};  min p / max p: Galerkin {pg.min() / pg.max():.1e}, corrected {pl.min() / pl.max():.1e}")
print("total probability:", m @ pl)

# %% [markdown]
# On this structured mesh (right-angled triangles) many pairs are corrected even though the cell Péclet number is
# below 1, and the correction adds a little numerical diffusion; the Galerkin solution is already positive to
# round-off here, so we use it for the moments and print both. On Delaunay meshes the correction is almost inactive.
#
# ## Check: the Lyapunov Gaussian
# Linearise at the fixed point: $\dot{\delta\vec x} = A_J\,\delta\vec x + $ noise of covariance $Q = \mathrm{diag}(B, B)/N$
# with $B = 2\alpha\Sigma_0$. The stationary covariance solves $A_JC + CA_J^{\mathsf T} + Q = 0$.

# %%
def Fnum(E, I):
    s = wE * E - wI * I + H; ff = np.tanh(s) if s > 0 else 0.0
    return np.array([-ALPHA * E + (1 - E) * ff, -ALPHA * I + (1 - I) * ff])


eps = 1e-6
AJ = np.column_stack([(Fnum(s0 + eps, s0) - Fnum(s0 - eps, s0)) / (2 * eps), (Fnum(s0, s0 + eps) - Fnum(s0, s0 - eps)) / (2 * eps)])
B = 2 * ALPHA * s0
CL = solve_continuous_lyapunov(AJ, -np.diag([B, B]) / N)
w = m * np.maximum(pg, 0); mu = w @ xy
C = np.einsum("n,ni,nj->ij", w, xy - mu, xy - mu)          # Galerkin: cell Peclet < 1 on this mesh
wl = m * np.maximum(pl, 0); Cl = np.einsum("n,ni,nj->ij", wl, xy - wl @ xy, xy - wl @ xy)
print("N C (corrected)=", (N * Cl).round(3).tolist(), " <- extra numerical diffusion on right-angled cells")
print("eigenvalues of the Jacobian:", np.linalg.eigvals(AJ).round(4))
print("N C (FEM)     =", (N * C).round(3).tolist())
print("N C (Lyapunov)=", (N * CL).round(3).tolist())
u, d = np.array([.5, .5]), np.array([.5, -.5])
print(f"Var Sigma / Var Delta: FEM {u @ C @ u / (d @ C @ d):.2f}, Lyapunov {u @ CL @ u / (d @ CL @ d):.2f}")

# %% [markdown]
# Expect the FEM covariance about 10–15 % above the Lyapunov value at $N = 800$: the cloud is already wide enough
# to feel the curvature of the flow (the Gillespie runs of `add05_fpcloud_gillespie.py` agree with the FEM, not
# with the Gaussian). Multiply $N$ by 10 and the two converge.

# %%
import matplotlib.tri as mtri
tri = mtri.Triangulation(xy[:, 0], xy[:, 1], V.dofmap.list)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
c = ax[0].tricontourf(tri, np.maximum(pl, 0), levels=30, cmap="Blues"); fig.colorbar(c, ax=ax[0])
ax[0].set_aspect("equal"); ax[0].set_xlabel("$E$"); ax[0].set_ylabel("$I$"); ax[0].set_title("stationary $p(E, I)$")
t = np.linspace(0, 2 * np.pi, 200)
for CC, sty, lab in ((C, "-", "FEM"), (CL, "--", "Lyapunov")):
    ev, Ve = np.linalg.eigh(CC)
    E2 = Ve @ (2 * np.sqrt(ev)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
    ax[0].plot(mu[0] + E2[0], mu[1] + E2[1], sty, color="k", lw=1, label=f"2σ ellipse, {lab}")
ax[0].legend(fontsize=8)
ax[1].plot(xy[:, 0], pg, ",", color="r", label="Galerkin")
ax[1].plot(xy[:, 0], pl, ",", color="k", label="corrected")
ax[1].set_xlabel("$E$"); ax[1].set_ylabel("nodal $p$"); ax[1].set_title("nodal values (all nodes)"); ax[1].legend()
fig.tight_layout(); plt.show()

# %% [markdown]
# ## Exercises
# 1. Coarsen the mesh to 60 × 60 and compare the minimum of the Galerkin and corrected solutions. Where are the
#    corrected node pairs? (Plot the cell Péclet number $|\vec F|h/2D$.)
# 2. Set $N = 8000$ and shrink the window. Show that $N\,C$ approaches the Lyapunov matrix.
# 3. Switch to $w_E + w_I = 1.8$ on the full square $[0, 1]^2$ (mesh refined along the diagonal, e.g. with gmsh).
#    How much larger is $\mathrm{Var}\,\Sigma/\mathrm{Var}\,\Delta$ than the Lyapunov value 27? Why does the cloud
#    reach the edge $E = 0$?
# 4. Compute the current $\vec J$ from the solution and plot its streamlines. Is it zero? (The network is not a
#    gradient system: compare with item 6 / Chapter 11 of the *Statistical Mechanics* book.)
