"""Volume conduction library for addition 1 ("What an electrode records"), shared by add01_*.py.

Everything in SI units (metres, amperes, siemens per metre, volts).

Closed forms / series (numpy only):
  * image_series_slab   - point current source in a slab (sigma_t, thickness d) lying on an insulating plane (glass)
                          under a half-space of saline (sigma_s); potential on the glass plane, by the method of images.
  * sphere_series       - point current source inside N concentric spheres; Legendre coefficients of the potential,
                          found by solving the interface conditions degree by degree (derived in item01.md).
  * homog_sphere_point  - closed form of the same for ONE sphere (Frank 1952 type result), used to test the series.
FEM (dolfinx 0.9 + gmsh, only imported when called):
  * slab_mesh / head_mesh   - gmsh meshes with the source points embedded as mesh vertices
  * fem_solve               - sigma grad(phi) = point sources, piecewise sigma, Neumann or Robin outer boundary.
"""
from __future__ import annotations

import numpy as np
from scipy.special import eval_legendre
from pathlib import Path

# heavy FEM results are cached here (not in git) so that only the quick figure step needs the figkit lock
CACHE = Path(__file__).resolve().parents[3] / "sim-runs" / "add01"


def cache_save(name, **arrays):
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{name}.npz", **arrays)


def cache_load(name):
    return dict(np.load(CACHE / f"{name}.npz", allow_pickle=True))


# ----------------------------------------------------------------------------------------------- method of images
def image_series_slab(rho, h, I=1.0, sig_t=0.3, sig_s=1.5, d=400e-6, nmax=60):
    """Potential on the glass plane z = 0 from a point source I at height h (0 < h < d) in a slab 0 < z < d of
    conductivity sig_t, glass (insulator) at z = 0, saline sig_s for z > d.
        phi(rho, 0) = 2 I / (4 pi sig_t) * sum_{n=-inf}^{inf} W^|n| / sqrt(rho^2 + (h + 2 n d)^2),
        W = (sig_t - sig_s) / (sig_t + sig_s).
    (Images: the glass mirrors every charge with the same sign; the slab/saline interface mirrors a charge in the
    slab with factor W.  Same structure as the MEA 'method of images' of Ness et al. 2015.)"""
    rho = np.asarray(rho, float)
    W = (sig_t - sig_s) / (sig_t + sig_s)
    out = np.zeros_like(rho)
    for n in range(-nmax, nmax + 1):
        out += W ** abs(n) / np.sqrt(rho ** 2 + (h + 2 * n * d) ** 2)
    return 2 * I / (4 * np.pi * sig_t) * out


def image_series_slab_xyz(xe, ye, src, I=1.0, **kw):
    """Same, for electrodes at (xe, ye, 0) and a source at src = (x, y, h)."""
    rho = np.hypot(np.asarray(xe) - src[0], np.asarray(ye) - src[1])
    return image_series_slab(rho, src[2], I=I, **kw)


# --------------------------------------------------------------------------------------------- concentric spheres
def sphere_coeffs(radii, sigmas, r0, lmax, r_eval, I=1.0):
    """Point source I at radius r0 (on the z-axis) in the innermost of N concentric spheres.
    Returns c[l] (l = 0..lmax) with phi(r_eval, theta) = sum_l c[l] P_l(cos theta); c[0] = 0 (the l = 0 term
    carries the net current, which is zero for any real (dipolar) source).

    In layer i the l-th radial function is  a_i (r/R_i)^l + b_i (R_{i-1}/r)^(l+1)   (scaled so no term overflows);
    in layer 1 the 'b' part is the known source term  I/(4 pi sig_1) r0^l / r^(l+1) = (S/r0) (r0/r)^(l+1).
    Conditions: phi and sig dphi/dr continuous at each interface, dphi/dr = 0 at the outer surface."""
    R = np.asarray(radii, float); s = np.asarray(sigmas, float); N = len(R)
    assert r0 < R[0]
    S = I / (4 * np.pi * s[0])
    lay = int(np.searchsorted(R, r_eval * (1 - 1e-12)))      # layer index of the evaluation radius
    lay = min(lay, N - 1)
    c = np.zeros(lmax + 1)
    inner = np.r_[r0, R[:-1]]                                  # scale radius of the 'b' term in each layer
    for l in range(1, lmax + 1):
        # unknowns: a_1, (a_2, b_2), ..., (a_N, b_N)  -> 2N - 1
        n = 2 * N - 1
        A = np.zeros((n, n)); rhs = np.zeros(n)

        def idx(i, which):          # i = 0..N-1, which = 'a' or 'b'
            if i == 0:
                return 0 if which == "a" else None
            return 1 + 2 * (i - 1) + (0 if which == "a" else 1)

        def val(i, which, r):        # basis value and derivative*r in layer i at radius r
            if which == "a":
                f = (r / R[i]) ** l
                return f, l * f
            f = (inner[i] / r) ** (l + 1)
            return f, -(l + 1) * f

        row = 0
        for k in range(N - 1):       # interface between layer k and k+1 at R[k]
            r = R[k]
            for i, sign in ((k, 1.0), (k + 1, -1.0)):
                for w in ("a", "b"):
                    f, rf = val(i, w, r)
                    j = idx(i, w)
                    if j is None:       # known source term of layer 0
                        rhs[row] -= sign * (S / r0) * f
                        rhs[row + 1] -= sign * s[i] * (S / r0) * rf
                    else:
                        A[row, j] += sign * f
                        A[row + 1, j] += sign * s[i] * rf
            row += 2
        # outer surface: d phi / dr = 0 in layer N-1
        i = N - 1
        for w in ("a", "b"):
            f, rf = val(i, w, R[i])
            j = idx(i, w)
            if j is None:
                rhs[row] -= (S / r0) * rf
            else:
                A[row, j] += rf
        x = np.linalg.solve(A, rhs)
        # evaluate in layer 'lay' at r_eval
        tot = 0.0
        for w in ("a", "b"):
            f, _ = val(lay, w, r_eval)
            j = idx(lay, w)
            tot += (S / r0) * f if j is None else x[j] * f
        c[l] = tot
    return c


def dipole_coeffs(c, r0):
    """Radial dipole (moment p = 1, pointing outward) from monopole coefficients: c_l is proportional to r0^l,
    so d/dr0 multiplies it by l / r0."""
    l = np.arange(len(c))
    return c * l / r0


def legendre_sum(coef, x):
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for l in range(1, len(coef)):
        if coef[l] != 0:
            out += coef[l] * eval_legendre(l, x)
    return out


def legendre_dsum(coef, x):
    """sum_l coef_l P_l'(x), by the recurrence P_l' = l (x P_l - P_{l-1}) / (x^2 - 1) avoided via
    (1 - x^2) P_l' = l (P_{l-1} - x P_l); x must not be exactly +-1 (we clip)."""
    x = np.clip(np.asarray(x, float), -1 + 1e-12, 1 - 1e-12)
    out = np.zeros_like(x)
    Pm, P = np.ones_like(x), x.copy()
    for l in range(1, len(coef)):
        if l > 1:
            Pm, P = P, ((2 * l - 1) * x * P - (l - 1) * Pm) / l
        out += coef[l] * l * (Pm - x * P) / (1 - x ** 2)
    return out


def pointsource_potential(c, pts, src):
    """Potential at points pts (n,3) from a point source at src (3,), using coefficients c computed for |src|."""
    pts = np.atleast_2d(pts)
    u0 = np.asarray(src, float) / np.linalg.norm(src)
    cosg = (pts @ u0) / np.linalg.norm(pts, axis=1)
    return legendre_sum(c, cosg)


def dipole_potential(c, r0, pts, pos_unit, p):
    """Potential at pts from a point dipole p (3,) at r0 * pos_unit, from monopole coefficients c (radius r0, the
    radius of pts).  p . grad_{r0} phi = p_r d/dr0 + (p_t / r0) d/d(cos gamma) along grad(cos gamma)."""
    pts = np.atleast_2d(pts)
    rhat = pts / np.linalg.norm(pts, axis=1)[:, None]
    u0 = np.asarray(pos_unit, float); u0 = u0 / np.linalg.norm(u0)
    cosg = rhat @ u0
    pr = float(np.dot(p, u0))
    l = np.arange(len(c))
    radial = legendre_sum(c * l / r0, cosg) * pr
    tang = legendre_dsum(c, cosg) * ((rhat @ p) - cosg * pr) / r0
    return radial + tang


def homog_sphere_point(R, sigma, src, pts, I=1.0):
    """Closed form on the surface |r| = R of a homogeneous sphere, point source I at src, l = 0 term removed:
        phi = I/(4 pi sigma) [ 2/d - 2/R + (1/R) ln( 2 / (1 - t cos g + d/R) ) ],  t = |src|/R, d = |r - src|.
    Derived in item01.md from  sum_l (2l+1)/l t^l P_l(x)  =  2 (1/sqrt(1-2xt+t^2) - 1)  +  ln(2/(1 - xt + sqrt(1-2xt+t^2)))."""
    pts = np.atleast_2d(pts)
    src = np.asarray(src, float)
    t = np.linalg.norm(src) / R
    d = np.linalg.norm(pts - src, axis=1)
    cosg = (pts @ src) / (np.linalg.norm(pts, axis=1) * np.linalg.norm(src))
    return I / (4 * np.pi * sigma) * (2 / d - 2 / R + np.log(2 / (1 - t * cosg + d / R)) / R)


def transfer_function(radii, sigmas, r0, lmax, r_eval):
    """H_l: potential at radius r_eval per unit amplitude of a radial dipole-moment surface density
    m(Omega) = Y_lm(Omega) (A m per m^2) on the sphere of radius r0.  By Funk-Hecke, H_l = 4 pi r0^2 k_l / (2l+1),
    k_l the radial-dipole Legendre coefficient."""
    c = sphere_coeffs(radii, sigmas, r0, lmax, r_eval)
    k = dipole_coeffs(c, r0)
    l = np.arange(lmax + 1)
    return 4 * np.pi * r0 ** 2 * k / (2 * l + 1)


# --------------------------------------------------------------------------------------------------- gmsh + FEM
def head_mesh(radii, src_pts, h_surf=4e-3, h_brain=10e-3, h_src=0.6e-3, src_grow=12e-3, path=None, verbose=0):
    """Concentric spheres (volumes tagged 1..N from inside out, outer surface tagged 1) with src_pts embedded."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", verbose)
    gmsh.model.add("head")
    occ = gmsh.model.occ
    balls = [occ.addSphere(0, 0, 0, r) for r in radii]
    occ.fragment([(3, b) for b in balls[1:]], [(3, balls[0])])
    pts = [occ.addPoint(*p) for p in src_pts]
    occ.synchronize()
    vols = gmsh.model.getEntities(3)
    # classify volumes by their mass centre radius / bounding box
    def vol_r(tag):
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(3, tag)
        return x1
    vols = sorted([v[1] for v in vols], key=vol_r)
    for i, v in enumerate(vols):
        gmsh.model.addPhysicalGroup(3, [v], i + 1)
    gmsh.model.mesh.embed(0, pts, 3, vols[0])        # sources become mesh vertices inside the brain
    surfs = gmsh.model.getEntities(2)
    outer = [s[1] for s in surfs if abs(gmsh.model.getBoundingBox(2, s[1])[3] - radii[-1]) < 1e-6]
    gmsh.model.addPhysicalGroup(2, outer, 1)
    # size field: fine near the sources, h_surf on and between the shells, h_brain deep inside
    f = gmsh.model.mesh.field
    pt_tags = [p[1] for p in gmsh.model.getEntities(0) if np.min(np.linalg.norm(np.array(gmsh.model.getValue(0, p[1], [])) - np.array(src_pts), axis=1)) < 1e-9]
    f.add("Distance", 1); f.setNumbers(1, "PointsList", pt_tags)
    f.add("Threshold", 2); f.setNumber(2, "InField", 1); f.setNumber(2, "SizeMin", h_src); f.setNumber(2, "SizeMax", h_brain)
    f.setNumber(2, "DistMin", 1.5e-3); f.setNumber(2, "DistMax", src_grow)
    f.add("MathEval", 3)
    rin = radii[0] - 6e-3
    f.setString(3, "F", f"{h_surf} + ({h_brain}-{h_surf})*min(1, max(0, ({rin} - sqrt(x*x+y*y+z*z))/{20e-3}))")
    f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3])
    f.setAsBackgroundMesh(4)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.model.mesh.generate(3)
    if path:
        gmsh.write(path)
    return gmsh


def slab_mesh(R_dom, d_slab, src_pts, h_far=0.6e-3, h_src=12e-6, h_plane=40e-6, plane_half=0.9e-3, verbose=0):
    """Half-ball z >= 0 of radius R_dom, split at z = d_slab into slice (tag 1) and saline (tag 2); curved outer
    surface tagged 1 (the flat face z = 0 is the glass: natural Neumann).  src_pts embedded."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", verbose)
    gmsh.model.add("slab")
    occ = gmsh.model.occ
    ball = occ.addSphere(0, 0, 0, R_dom)
    box = occ.addBox(-R_dom, -R_dom, -R_dom, 2 * R_dom, 2 * R_dom, R_dom)
    half, _ = occ.cut([(3, ball)], [(3, box)])
    cut = occ.addBox(-R_dom, -R_dom, 0, 2 * R_dom, 2 * R_dom, d_slab)
    pts = [occ.addPoint(*p) for p in src_pts]
    occ.synchronize()
    out, _ = occ.fragment(half, [(3, cut)] + [(0, p) for p in pts])
    occ.synchronize()
    # remove pieces of the cutting box outside the ball
    for dim, tag in gmsh.model.getEntities(3):
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(3, tag)
        com = occ.getCenterOfMass(3, tag)
        if np.linalg.norm(com) > R_dom or com[2] < 0:
            occ.remove([(3, tag)], recursive=True)
    occ.synchronize()
    vols = [t for _, t in gmsh.model.getEntities(3)]
    slab = [v for v in vols if occ.getCenterOfMass(3, v)[2] < d_slab]
    sal = [v for v in vols if v not in slab]
    gmsh.model.addPhysicalGroup(3, slab, 1)
    gmsh.model.addPhysicalGroup(3, sal, 2)
    outer = []
    for _, s in gmsh.model.getEntities(2):
        if gmsh.model.getType(2, s) == "Sphere":
            outer.append(s)
    gmsh.model.addPhysicalGroup(2, outer, 1)
    f = gmsh.model.mesh.field
    pt_tags = [p[1] for p in gmsh.model.getEntities(0)
               if np.min(np.linalg.norm(np.array(gmsh.model.getValue(0, p[1], [])) - np.array(src_pts), axis=1)) < 1e-12]
    f.add("Distance", 1); f.setNumbers(1, "PointsList", pt_tags)
    f.add("Threshold", 2); f.setNumber(2, "InField", 1); f.setNumber(2, "SizeMin", h_src); f.setNumber(2, "SizeMax", h_far)
    f.setNumber(2, "DistMin", 30e-6); f.setNumber(2, "DistMax", 2.5e-3)
    f.add("Box", 3)
    for k, v in dict(VIn=h_plane, VOut=h_far, XMin=-plane_half, XMax=plane_half, YMin=-plane_half, YMax=plane_half,
                     ZMin=-1e-3, ZMax=d_slab, Thickness=1.2e-3).items():
        f.setNumber(3, k, v)
    f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3])
    f.setAsBackgroundMesh(4)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.model.mesh.generate(3)
    return gmsh


def fem_solve(gmsh, sigmas, sources, degree=1, robin_k=None, verbose=True):
    """Solve -div(sigma grad phi) = sum_k I_k delta(x - x_k) on the current gmsh model.
    sigmas: {volume tag: sigma}; sources: list of (point, I).  Point sources sit on mesh vertices, so the delta
    is assembled exactly by putting I_k on that vertex's dof (vertex basis = 1 there, all others 0, also for P2).
    Outer surface (facet tag 1): Neumann (robin_k None, pure Neumann, constant null space) or Robin
    sigma dphi/dn + sigma*robin_k*phi = 0 (robin_k = (n+1)/R for a 1/r^(n+1) far field).
    Returns (phi Function, mesh, info dict)."""
    import time
    from mpi4py import MPI
    from petsc4py import PETSc
    import ufl
    from dolfinx import fem
    from dolfinx.io import gmshio
    from dolfinx.fem.petsc import assemble_matrix
    t0 = time.time()
    mesh, ct, ft = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=3)[:3]
    gmsh.finalize()
    Q = fem.functionspace(mesh, ("DG", 0))
    sig = fem.Function(Q)
    for tag, s in sigmas.items():
        sig.x.array[ct.find(tag)] = s
    V = fem.functionspace(mesh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = sig * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    if robin_k is not None:
        ds = ufl.Measure("ds", domain=mesh, subdomain_data=ft)
        a += sig * robin_k * u * v * ds(1)
    A = assemble_matrix(fem.form(a)); A.assemble()
    X = V.tabulate_dof_coordinates()
    ksp = PETSc.KSP().create(MPI.COMM_SELF)
    ksp.setOperators(A); ksp.setType("cg")
    pc = ksp.getPC(); pc.setType("hypre"); pc.setHYPREType("boomeramg")
    ksp.setTolerances(rtol=1e-11, max_it=3000)
    if robin_k is None:
        ns = PETSc.NullSpace().create(constant=True, comm=MPI.COMM_SELF)
        A.setNullSpace(ns)
    multi = isinstance(sources[0], list)
    sets = sources if multi else [sources]
    phis = []
    for srcs in sets:
        b = A.createVecLeft(); b.set(0.0)
        for p, I in srcs:
            j = int(np.argmin(np.linalg.norm(X - np.asarray(p), axis=1)))
            dist = np.linalg.norm(X[j] - p)
            assert dist < 1e-9, f"source {p} not on a vertex (nearest dof {dist:g} m away)"
            b.setValue(j, I, addv=True)
        b.assemble()
        if robin_k is None:
            ns.remove(b)
        phi = fem.Function(V)
        ksp.solve(b, phi.x.petsc_vec); phi.x.scatter_forward()
        phis.append(phi)
    phi = phis if multi else phis[0]
    info = dict(cells=mesh.topology.index_map(3).size_local, dofs=V.dofmap.index_map.size_local,
                its=ksp.getIterationNumber(), reason=ksp.getConvergedReason(), seconds=time.time() - t0)
    if verbose:
        print("  FEM:", info)
    return phi, mesh, ft, info


def boundary_values(phi, ft, tag=1):
    """Coordinates and values of the dofs on facets with the given tag (the scalp)."""
    from dolfinx import fem
    V = phi.function_space
    mesh = V.mesh
    mesh.topology.create_connectivity(2, 3)
    dofs = fem.locate_dofs_topological(V, 2, ft.find(tag))
    X = V.tabulate_dof_coordinates()[dofs]
    return X, phi.x.array[dofs].copy()


def eval_points(phi, pts):
    """Evaluate a dolfinx Function at arbitrary points (n,3) inside the mesh."""
    from dolfinx import geometry
    mesh = phi.function_space.mesh
    tree = geometry.bb_tree(mesh, mesh.topology.dim)
    pts = np.ascontiguousarray(np.atleast_2d(pts), dtype=float)
    cand = geometry.compute_collisions_points(tree, pts)
    coll = geometry.compute_colliding_cells(mesh, cand, pts)
    cells = np.array([coll.links(i)[0] if len(coll.links(i)) else -1 for i in range(len(pts))])
    assert np.all(cells >= 0), "some points lie outside the mesh"
    return phi.eval(pts, cells).ravel()
