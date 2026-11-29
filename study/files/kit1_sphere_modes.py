# %% [markdown]
# # K1. Laplace–Beltrami on a sphere: check $\ell(\ell+1)/R^2$
#
# *Study kit for Wilson–Cowan, Chapter 10 ("On a curved cortex: patterns on a sphere").*
# Runs in the conda env `simmcp` (FEniCSx/dolfinx 0.9, gmsh, SLEPc), on a laptop CPU in about a minute.
#
# **Picture it.** On a ring of length $L$ only the waves $e^{2\pi i n x/L}$ fit, so only the wavenumbers $2\pi n/L$
# exist. On a sphere of radius $R$ the role of the plane waves is played by the spherical harmonics $Y_\ell^m$:
# $\ell$ counts how many nodal circles the pattern has, and $m = -\ell,\dots,\ell$ says how they are tilted.
# They are the eigenfunctions of the Laplace–Beltrami operator (the Laplacian measured *along* the surface):
# $$ -\Delta_{S^2} Y_\ell^m = \frac{\ell(\ell+1)}{R^2}\,Y_\ell^m . $$
# So $k^2$ becomes the ladder $\ell(\ell+1)/R^2$, and each rung holds $2\ell+1$ patterns with exactly the same
# eigenvalue (rotate a pattern and you get another one of the same rung).
#
# In this notebook we *compute* that ladder with finite elements on a triangulated sphere and check
# (1) the values, (2) the multiplicities $2\ell+1$, (3) that the error falls like $h^2$ (mesh size $h$),
# and then (4) we use the ladder to find where the book's Mexican-hat field first becomes unstable on a sphere.

# %%
import numpy as np
import matplotlib.pyplot as plt
import gmsh
import ufl
import scipy.sparse as sp
from mpi4py import MPI
from dolfinx import fem
from dolfinx.io import gmshio
from dolfinx.fem.petsc import assemble_matrix
from petsc4py import PETSc
from slepc4py import SLEPc

# %% [markdown]
# ## 1. A triangulated sphere
# gmsh meshes the surface of a sphere with triangles of size about $h$. The mesh is two-dimensional but lives in
# three-dimensional space (`gdim=3`), so dolfinx computes *surface* gradients on it automatically.

# %%
def sphere_mesh(R, h):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.8 * h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.add("sphere")
    gmsh.model.occ.addSphere(0, 0, 0, R)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [s[1] for s in gmsh.model.getEntities(2)], 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    msh = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=3)[0]
    gmsh.finalize()
    return msh

R = 5.0
msh = sphere_mesh(R, 0.3)
print("vertices:", msh.geometry.x.shape[0], " triangles:", msh.topology.index_map(2).size_local)

# %% [markdown]
# ## 2. The weak form and the generalised eigenproblem
# Multiply $-\Delta u = \mu u$ by a test function $v$ and integrate over the closed surface. Integration by parts has
# no boundary term (a sphere has no edge), which leaves
# $$ \int \nabla u\cdot\nabla v \,\mathrm dA = \mu \int u\,v\,\mathrm dA \quad\Longrightarrow\quad K\vec x = \mu M\vec x , $$
# with the stiffness matrix $K$ and the mass matrix $M$ of piecewise-linear (P1) elements.
# SLEPc finds the smallest eigenvalues by *shift-and-invert* about a target just below zero.

# %%
def assemble(msh):
    V = fem.functionspace(msh, ("Lagrange", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    Kp = assemble_matrix(fem.form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)); Kp.assemble()
    Mp = assemble_matrix(fem.form(u * v * ufl.dx)); Mp.assemble()
    return Kp, Mp, V

def smallest_eigs(Kp, Mp, n):
    E = SLEPc.EPS().create(PETSc.COMM_SELF)
    E.setOperators(Kp, Mp)
    E.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    E.setDimensions(n, 2 * n + 20)
    E.setTarget(-0.05); E.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_REAL)
    st = E.getST(); st.setType(SLEPc.ST.Type.SINVERT)
    st.getKSP().setType("preonly"); st.getKSP().getPC().setType("lu")
    E.setTolerances(1e-10, 500)
    E.solve()
    vr = Kp.createVecRight()
    vals, vecs = [], []
    for i in range(min(n, E.getConverged())):
        vals.append(E.getEigenpair(i, vr).real); vecs.append(vr.getArray().copy())
    o = np.argsort(vals)
    return np.array(vals)[o], np.array(vecs)[o].T

Kp, Mp, V = assemble(msh)
mu, X = smallest_eigs(Kp, Mp, 64)          # l = 0..7 needs 1 + 3 + ... + 15 = 64 eigenvalues

# %% [markdown]
# ## 3. Check the values and the multiplicities
# Cut the sorted list into blocks of sizes $1, 3, 5, \dots$ and compare each block with $\ell(\ell+1)/R^2$.
# Inside a block the FEM values agree to better than $10^{-3}$ (the mesh slightly breaks the rotational symmetry);
# between blocks there is a clear gap. That is the $(2\ell+1)$-fold degeneracy.

# %%
i = 0
print(" l  mult   FEM mean    exact    rel. error   spread in block")
for l in range(8):
    blk = mu[i:i + 2 * l + 1]
    ex = l * (l + 1) / R ** 2
    print(f"{l:2d}  {len(blk):3d}   {blk.mean():.5f}   {ex:.5f}   {(blk.mean() - ex) / max(ex, 1e-12):+.2e}    {blk.max() - blk.min():.1e}")
    i += 2 * l + 1

# %% [markdown]
# ## 4. The error falls like $h^2$
# For P1 elements the eigenvalue error is $O(h^2)$. Halve $h$ and the error of the $\ell = 5$ block should drop by 4.
# (Two effects contribute: the piecewise-linear functions, and the flat triangles, whose total area is slightly less
# than $4\pi R^2$. Both are $O(h^2)$.)

# %%
hs, errs = [0.8, 0.56, 0.4, 0.28, 0.2], []
for h in hs:
    Kh, Mh, _ = assemble(sphere_mesh(R, h))
    mh, _ = smallest_eigs(Kh, Mh, 36)
    errs.append(abs(mh[25:36].mean() - 30 / R ** 2))
order = np.polyfit(np.log(hs), np.log(errs), 1)[0]
plt.figure(figsize=(4.5, 3.4))
plt.loglog(hs, errs, "o-", label=f"FEM, slope {order:.2f}")
plt.loglog(hs, errs[-1] * (np.array(hs) / hs[-1]) ** 2, ":", label="$h^2$")
plt.xlabel("mesh size $h$"); plt.ylabel("error of the $\\ell=5$ block"); plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 5. Look at one rung
# Colour the sphere by three eigenvectors of the $\ell = 5$ block. Each is a combination of the $Y_5^m$: different
# tilts and shapes, the same eigenvalue, the same "wavelength" along the surface.

# %%
xyz = V.tabulate_dof_coordinates()
tri = V.dofmap.list
fig = plt.figure(figsize=(10, 3.4))
for j, col in enumerate([25, 30, 35]):
    ax = fig.add_subplot(1, 3, j + 1, projection="3d")
    f = X[:, col]; fc = f[tri].mean(1); s = np.abs(fc).max()
    surf = ax.plot_trisurf(xyz[:, 0], xyz[:, 1], xyz[:, 2], triangles=tri, linewidth=0, antialiased=False)
    surf.set_facecolor(plt.cm.RdBu_r(0.5 + 0.5 * fc / s))
    ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.set_title(f"eigenvector {col}, $\\mu = {mu[col]:.3f}$")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6. Where does the book's field first become unstable on a sphere?
# The book's Mexican hat acts on a wave of wavenumber $k$ as multiplication by
# $\hat w(k) = \sqrt\pi\,(A e^{-k^2/4} - 3C e^{-9k^2/4})$ with $A = 1.5$, $C = 0.6$ (WC 10.2). Written with the Laplacian,
# $w * f = \sqrt\pi\,(A e^{\Delta/4} - 3C e^{9\Delta/4}) f$: the two Gaussians are heat kernels run for times $1/4$ and $9/4$.
# On a surface we simply use $\Delta_{S^2}$, so the growth rate of rung $\ell$ is
# $\lambda_\ell = -1 + \gamma\,\hat w\big(\sqrt{\ell(\ell+1)}/R\big)$, and the critical gain is
# $\gamma_c = 1/\max_\ell \hat w$. Compare the exact ladder with the FEM ladder.

# %%
A, C = 1.5, 0.6
what2 = lambda k2: np.sqrt(np.pi) * (A * np.exp(-k2 / 4) - 3 * C * np.exp(-9 * k2 / 4))
ls = np.arange(40)
w_exact = what2(ls * (ls + 1) / R ** 2)
blocks = [mu[l * l:(l + 1) ** 2].mean() for l in range(8)]
w_fem = what2(np.array(blocks))
print(f"exact: l_c = {np.argmax(w_exact)}, gamma_c = {1 / w_exact.max():.5f}")
print(f"FEM  : l_c = {np.argmax(w_fem)}, gamma_c = {1 / w_fem.max():.5f}")
kk = np.linspace(0, 4, 400001)
print(f"flat sheet: k_c = {kk[np.argmax(what2(kk ** 2))]:.4f}, gamma_c = {1 / what2(kk ** 2).max():.5f}")

# %% [markdown]
# **Check the heat-semigroup identity yourself.** On the sphere, $e^{t\Delta}$ multiplies each $Y_\ell^m$ by
# $e^{-t\ell(\ell+1)/R^2}$. Using the FEM eigenvectors, apply $e^{\Delta/4}$ to a random field by expanding in modes,
# and compare with one implicit heat-equation solve repeated many times, $(M + \delta t\,K)^{-n}M$ with $n\,\delta t = 1/4$.

# %%
import scipy.sparse.linalg as spla
ai, aj, av = Kp.getValuesCSR(); Ks = sp.csr_matrix((av, aj, ai))
ai, aj, av = Mp.getValuesCSR(); Ms = sp.csr_matrix((av, aj, ai))
Xn = X / np.sqrt(np.einsum("ij,ij->j", X, Ms @ X))         # M-orthonormal
rng = np.random.default_rng(0)
f = Xn @ rng.standard_normal(64)                           # a random field made of the first 64 modes
exact = Xn @ (np.exp(-0.25 * mu) * (Xn.T @ (Ms @ f)))
for nstep in (10, 100, 1000):
    lu = spla.splu((Ms + (0.25 / nstep) * Ks).tocsc()); g = f.copy()
    for _ in range(nstep):
        g = lu.solve(Ms @ g)
    print(f"{nstep:5d} implicit steps: relative error {np.linalg.norm(g - exact) / np.linalg.norm(exact):.2e}")

# %% [markdown]
# The error of the implicit (backward Euler) steps falls like $1/n$: the identity holds, and in the book's figure
# scripts it is applied with a much more accurate rational (contour-integral) method.
#
# ## Exercises
# 1. Repeat Section 3 with P2 elements (`("Lagrange", 2)`). What order of convergence do you see?
# 2. Change $R$ to 10. Which $\ell$ goes unstable first, and how close is the runner-up? Why does a bigger sphere
#    give more nearly tied rungs? *(The rungs $\sqrt{\ell(\ell+1)}/R$ get closer together, spacing about $1/R$.)*
# 3. Count the eigenvalues below $\mu$ and compare with Weyl's law $N(\mu) \approx 4\pi R^2\mu/4\pi = R^2\mu$.
#    Show that on a sphere the count is exactly $(\ell+1)^2$ just above the rung $\ell$, and explain why
#    $(\ell+1)^2 \approx R^2\mu$ for large $\ell$.
