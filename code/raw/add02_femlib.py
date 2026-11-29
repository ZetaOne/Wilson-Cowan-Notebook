"""Shared FEniCSx helpers for the curved/bounded-cortex additions (items 2, 10, 11, 16 of
scripts/simmcp/BOOK_ADDITIONS_PROPOSAL.md).  Needs the conda env `simmcp` (dolfinx 0.9, gmsh, SLEPc).

What is here
- meshes: a gmsh sphere surface, a gmsh rectangle, a gmsh polygon (the V1 outline), and a flat gmsh mesh
  lifted to a surface z = h(x, y) (corrugated / egg-crate sheets);
- assemble(): P1 stiffness K = int grad u . grad v and mass M = int u v on the (curved) surface, as scipy CSR;
  on a surface mesh dolfinx's grad is the tangential gradient, so K is the Laplace-Beltrami operator;
- eigs(): generalised eigenproblem K x = mu M x with SLEPc (shift-invert), M-orthonormal eigenvectors;
- Semigroup: e^{t Delta} f via the Weideman-Trefethen parabolic contour (rational approximation, error ~2.85^-N),
  with the LU factorisations of (s M + t K) cached, so the book's Mexican hat is applied as
      w * f = sqrt(pi) (A e^{Delta/4} - 3C e^{9 Delta/4}) f        (heat-semigroup identity, proposal sec. 0);
- grow(): Euler steps of du/dt = -u + w*f(u) + I with the book's logistic gain (ch10_figs.py).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A_EXC, C_INH = 1.5, 0.6          # the book's Mexican hat (WC ch9/ch10)


def what(k2):
    """hat w as a function of k^2 (= Laplace-Beltrami eigenvalue mu on a surface)."""
    k2 = np.asarray(k2, float)
    return np.sqrt(np.pi) * (A_EXC * np.exp(-k2 / 4) - 3 * C_INH * np.exp(-9 * k2 / 4))


def flat_critical():
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda k: -what(k * k), bounds=(0.5, 2.0), method="bounded", options={"xatol": 1e-12})
    return r.x, 1.0 / what(r.x ** 2)


# ------------------------------------------------------------------------------------------------ meshes
def _gmsh_to_dolfinx(gdim):
    import gmsh
    from mpi4py import MPI
    from dolfinx.io import gmshio
    out = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=gdim)
    gmsh.finalize()
    return out[0]


def _gmsh_init(h):
    import gmsh
    if gmsh.isInitialized():
        gmsh.finalize()
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.8 * h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.add("m")
    return gmsh


def sphere_mesh(R, h):
    gmsh = _gmsh_init(h)
    gmsh.model.occ.addSphere(0, 0, 0, R)
    gmsh.model.occ.synchronize()
    surf = [s[1] for s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surf, 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    return _gmsh_to_dolfinx(3)


def rect_mesh(L1, L2, h):
    gmsh = _gmsh_init(h)
    gmsh.model.occ.addRectangle(0, 0, 0, L1, L2)
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [1], 1)
    gmsh.model.mesh.generate(2)
    return _gmsh_to_dolfinx(2)


def polygon_mesh(xy, h):
    """Plane domain bounded by the closed polygon xy (n x 2, densely sampled, not repeating the first point)."""
    gmsh = _gmsh_init(h)
    occ = gmsh.model.occ
    pts = [occ.addPoint(x, y, 0) for x, y in xy]
    lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    loop = occ.addCurveLoop(lines)
    occ.addPlaneSurface([loop])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [1], 1)
    gmsh.model.mesh.generate(2)
    return _gmsh_to_dolfinx(2)


def lifted_mesh(L1, L2, h, height):
    """A flat gmsh rectangle mesh, lifted to the surface z = height(x, y) (a sheet in 3-D)."""
    import basix.ufl
    import ufl
    from mpi4py import MPI
    from dolfinx import mesh as dmesh
    flat = rect_mesh(L1, L2, h)
    x = flat.geometry.x[:, :2].copy()
    cells = flat.geometry.dofmap.copy()
    X = np.column_stack([x, height(x[:, 0], x[:, 1])])
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(3,))
    return dmesh.create_mesh(MPI.COMM_SELF, cells, X, ufl.Mesh(el))


# ------------------------------------------------------------------------------------------------ operators
def assemble(msh, degree=1):
    """P-degree stiffness K and mass M as scipy CSR, plus the dof coordinates."""
    import ufl
    from dolfinx import fem
    from dolfinx.fem.petsc import assemble_matrix
    V = fem.functionspace(msh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    mats = []
    for form in (ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx, u * v * ufl.dx):
        P = assemble_matrix(fem.form(form))
        P.assemble()
        ai, aj, av = P.getValuesCSR()
        mats.append(sp.csr_matrix((av, aj, ai), shape=P.getSize()))
        P.destroy()
    xyz = V.tabulate_dof_coordinates()
    return mats[0], mats[1], xyz, V


def eigs(Kmat, Mmat, n, target=-0.05):
    """Smallest n eigenpairs of K x = mu M x (SLEPc Krylov-Schur, shift-invert at `target`)."""
    from petsc4py import PETSc
    from slepc4py import SLEPc

    def to_petsc(S):
        S = S.tocsr()
        return PETSc.Mat().createAIJ(size=S.shape, csr=(S.indptr.astype(PETSc.IntType), S.indices.astype(PETSc.IntType), S.data))
    Kp, Mp = to_petsc(Kmat), to_petsc(Mmat)
    E = SLEPc.EPS().create(PETSc.COMM_SELF)
    E.setOperators(Kp, Mp)
    E.setProblemType(SLEPc.EPS.ProblemType.GHEP)
    E.setDimensions(n, max(2 * n + 20, n + 60))
    E.setTarget(target)
    E.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_REAL)
    st = E.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    ksp = st.getKSP(); ksp.setType("preonly"); ksp.getPC().setType("lu")
    E.setTolerances(1e-10, 500)
    E.solve()
    nconv = E.getConverged()
    vals, vecs = [], []
    vr = Kp.createVecRight()
    for i in range(min(nconv, n)):
        lam = E.getEigenpair(i, vr)
        vals.append(lam.real)
        vecs.append(vr.getArray().copy())
    o = np.argsort(vals)
    vals = np.array(vals)[o]
    vecs = np.array(vecs)[o].T
    nrm = np.sqrt(np.einsum("ij,ij->j", vecs, Mmat @ vecs))     # M-orthonormal
    return vals, vecs / nrm


def split_degenerate(mu, rel=0.08):
    """Group sorted eigenvalues into clusters (the l-shells on a sphere). Returns list of index arrays."""
    groups, cur = [], [0]
    for i in range(1, len(mu)):
        if abs(mu[i] - mu[cur[0]]) <= rel * max(mu[cur[0]], 1e-3) + 1e-9:
            cur.append(i)
        else:
            groups.append(np.array(cur)); cur = [i]
    groups.append(np.array(cur))
    return groups


class Semigroup:
    """e^{t Delta} on a FEM space: u' = -M^{-1} K u solved by the Bromwich integral on the parabola
    s(v) = m (1 + i v)^2, m = pi N / (12 t), midpoint rule step 3/N (Weideman & Trefethen, Math. Comp. 2007).
    Each node needs one complex solve (s M + K) x = M u; the factorisations are cached."""

    def __init__(self, Kmat, Mmat, terms, N=16):
        """terms: list of (coef, t); apply() returns sum_j coef_j e^{t_j Delta} u."""
        self.M = Mmat.tocsc()
        self.nodes = []                  # (weight, lu)
        h = 3.0 / N
        for coef, t in terms:
            mpar = np.pi * N / (12.0 * t)
            for k in range(0, N + 1):
                v = k * h
                s = mpar * (1 + 1j * v) ** 2
                ds = 2j * mpar * (1 + 1j * v)
                wgt = coef * h / (2j * np.pi) * np.exp(s * t) * ds * (1.0 if k == 0 else 2.0)
                lu = spla.splu((s * Mmat + Kmat).tocsc().astype(complex))
                self.nodes.append((wgt, lu))

    def apply(self, u):
        b = (self.M @ u).astype(complex)
        out = np.zeros(len(u))
        for wgt, lu in self.nodes:
            out += np.real(wgt * lu.solve(b))
        return out


def mexican_hat(Kmat, Mmat, N=16):
    """The book's kernel as an operator: w* = sqrt(pi) (A e^{Delta/4} - 3C e^{9 Delta/4})."""
    rp = np.sqrt(np.pi)
    return Semigroup(Kmat, Mmat, [(rp * A_EXC, 0.25), (-rp * 3 * C_INH, 2.25)], N=N)


def grow(W, n, gain, bias=0.0, T=200.0, dt=0.2, seed=1, amp=0.01, record=None, u_init=None):
    """du/dt = -u + w*f(u) + I0 with the logistic f of slope b = 4 gain at u0 = 0 (as ch10_figs.sheet).
    bias shifts the threshold (spots/holes).  record: every how many steps to store u."""
    b = 4 * gain
    f = lambda u: 1.0 / (1.0 + np.exp(-b * (u - bias)))
    w0 = what(0.0)                                   # W applied to a constant (K 1 = 0 exactly)
    I0 = 0.0 - w0 * f(0.0)
    rng = np.random.default_rng(seed)
    u = amp * rng.standard_normal(n) if u_init is None else u_init.copy()
    snaps, times = [u.copy()], [0.0]
    steps = int(round(T / dt))
    for i in range(1, steps + 1):
        u = u + dt * (-u + W.apply(f(u)) + I0)
        if record and i % record == 0:
            snaps.append(u.copy()); times.append(i * dt)
    return u, np.array(times), np.array(snaps)
