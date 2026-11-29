"""Addition 1(b), WC Chapter 17: a current dipole in a four-shell head (brain, CSF, skull, scalp).
Radii 8.0 / 8.2 / 8.7 / 9.2 cm, sigma = 0.33 / 1.79 / 0.0042 / 0.33 S/m (typical spherical-head values; assumptions).
  * series solution for N concentric spheres (add01_vclib.sphere_coeffs), tested against the homogeneous-sphere
    closed form (add01_vclib.homog_sphere_point) to machine precision;
  * FEniCSx (gmsh shells, pure Neumann, P1 and P2) against the series, with a mesh-convergence study;
  * scalp maps of a radial and a tangential dipole;
  * the spatial transfer function H_l (scalp potential per unit source pattern of spherical-harmonic degree l).
Run (simmcp env, under the figkit lock):
  ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add01_eeg.py compute conv   (~10 min, cache in sim-runs/add01)
  flock /tmp/figkit-wc.lock ~/anaconda3/envs/simmcp/bin/python scripts/wilson-cowan/figs/add01_eeg.py plot"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import matplotlib.pyplot as plt
import figkit as K
import add01_vclib as L

RADII = [0.080, 0.082, 0.087, 0.092]
SIGMA = [0.33, 1.79, 0.0042, 0.33]
R0, DD = 0.075, 2e-3          # FEM test dipole: depth 5 mm below the brain surface, poles 2 mm apart
LMAX = 300
R0_SHEET = 0.078              # cortical source sheet for the transfer function (2 mm below the brain surface)


def pairs():
    rad = [(np.array([0, 0, R0 + DD / 2]), 1.0), (np.array([0, 0, R0 - DD / 2]), -1.0)]
    a = DD / 2 / R0
    tan = [(R0 * np.array([np.sin(a), 0, np.cos(a)]), 1.0), (R0 * np.array([-np.sin(a), 0, np.cos(a)]), -1.0)]
    return rad, tan


def series_pair(srcs, X, radii=RADII, sig=SIGMA, r_eval=None):
    r_eval = RADII[-1] if r_eval is None else r_eval
    return sum(I * L.pointsource_potential(L.sphere_coeffs(radii, sig, np.linalg.norm(p), LMAX, r_eval), X, p) for p, I in srcs)


def checks():
    """Series against the homogeneous-sphere closed form (all four sigmas equal), and point-dipole limits."""
    R = RADII[-1]
    th = np.linspace(0.01, np.pi, 200)
    pts = R * np.c_[np.sin(th), 0 * th, np.cos(th)]
    src = np.array([0, 0, R0])
    cf = L.homog_sphere_point(R, 0.33, src, pts)
    ser = L.legendre_sum(L.sphere_coeffs(RADII, [0.33] * 4, R0, LMAX, R), np.cos(th))
    e1 = np.max(np.abs(ser - cf)) / np.max(np.abs(cf))
    c1 = L.sphere_coeffs([R], [0.33], R0, LMAX, R)
    out = {}
    for name, p in (("radial", np.array([0, 0, 1.0])), ("tangential", np.array([1.0, 0, 0]))):
        eps = 1e-6
        fd = (L.homog_sphere_point(R, 0.33, src + eps * p / 2, pts) - L.homog_sphere_point(R, 0.33, src - eps * p / 2, pts)) / eps
        dp = L.dipole_potential(c1, R0, pts, src, p)
        out[name] = np.max(np.abs(fd - dp)) / np.max(np.abs(fd))
    print(f"check: 4 equal shells vs homogeneous closed form, point source: max error / peak = {e1:.1e}")
    print(f"check: series dipole vs finite difference of the closed form: radial {out['radial']:.1e}, tangential {out['tangential']:.1e}")
    return e1, out


def fem(h=4e-3, deg=2):
    rad, tan = pairs()
    g = L.head_mesh(RADII, [p for p, _ in rad + tan], h_surf=h, h_brain=2.5 * h, h_src=0.5e-3)
    (pr, pt_), mesh, ft, info = L.fem_solve(g, {i + 1: s for i, s in enumerate(SIGMA)}, [rad, tan], degree=deg)
    out = {"info": np.array([info["cells"], info["dofs"], info["seconds"]])}
    for name, phi, srcs in (("rad", pr, rad), ("tan", pt_, tan)):
        X, v = L.boundary_values(phi, ft)
        ser = series_pair(srcs, X)
        c = np.mean(v - ser)                       # gauge: the series has zero mean (no l = 0 term)
        v = v - c
        err = np.sqrt(np.mean((v - ser) ** 2) / np.mean(ser ** 2)); pk = np.max(np.abs(v - ser)) / np.max(np.abs(ser))
        print(f"check FEM {name} (P{deg}, h = {1e3 * h:.0f} mm, {info['cells']} cells): rel. L2 error {err:.4f}, max error / peak {pk:.4f}")
        sel = np.abs(X[:, 1]) < 2.5e-3               # scalp vertices close to the x-z meridian plane
        out[f"{name}_X"] = X[sel]; out[f"{name}_fem"] = v[sel]; out[f"{name}_ser"] = ser[sel]
        out[f"{name}_err"] = np.array([err, pk])
    return out


def conv():
    """Mesh convergence of the scalp potential (radial dipole pair): P1 and P2 on three meshes."""
    rows = []
    rad, _ = pairs()
    for deg, hs in ((1, (6e-3, 4e-3, 3e-3)), (2, (6e-3, 4e-3))):
        for h in hs:
            g = L.head_mesh(RADII, [p for p, _ in rad], h_surf=h, h_brain=2.5 * h, h_src=0.5e-3)
            phi, mesh, ft, info = L.fem_solve(g, {i + 1: s for i, s in enumerate(SIGMA)}, rad, degree=deg)
            X, v = L.boundary_values(phi, ft)
            ser = series_pair(rad, X)
            v = v - np.mean(v - ser)
            err = np.sqrt(np.mean((v - ser) ** 2) / np.mean(ser ** 2)); pk = np.max(np.abs(v - ser)) / np.max(np.abs(ser))
            rows.append([deg, h, info["cells"], info["dofs"], err, pk, info["seconds"]])
            print(f"conv P{deg} h = {1e3 * h:.0f} mm: cells {info['cells']}, dofs {info['dofs']}, L2 {err:.4f}, max {pk:.4f}, {info['seconds']:.0f} s")
    return np.array(rows)


def transfer():
    out = {}
    l = np.arange(LMAX + 1)
    out["l"] = l
    for s in (0.0042, 0.0066, 0.01):
        out[f"H_{s}"] = L.transfer_function(RADII, [0.33, 1.79, s, 0.33], R0_SHEET, LMAX, RADII[-1])
    out["H_hom"] = L.transfer_function(RADII, [0.33] * 4, R0_SHEET, LMAX, RADII[-1])
    out["H_brain"] = L.transfer_function(RADII, SIGMA, R0_SHEET, LMAX, RADII[0])    # on the brain surface
    for k in ("H_0.0042", "H_0.0066", "H_0.01", "H_hom", "H_brain"):
        h = out[k] / out[k][1]
        l2 = int(np.argmax(h[1:] < 0.5)) + 1; l10 = int(np.argmax(h[1:] < 0.1)) + 1
        print(f"transfer {k}: H_l/H_1 < 1/2 from l = {l2}, < 1/10 from l = {l10}; H_84/H_1 = {h[84]:.1e}; "
              f"scalp/brain-surface at l=1: {out[k][1] / out['H_brain'][1]:.3f}")
    return out


def maps(n=181, tmax=np.deg2rad(110)):
    """Scalp maps (series) on an azimuthal-equidistant grid around the dipole (north pole)."""
    rad, tan = pairs()
    R = RADII[-1]
    s = np.linspace(-tmax, tmax, n)
    SX, SY = np.meshgrid(s, s)
    th = np.hypot(SX, SY); ph = np.arctan2(SY, SX)
    ok = th <= tmax
    X = R * np.c_[(np.sin(th) * np.cos(ph)).ravel(), (np.sin(th) * np.sin(ph)).ravel(), np.cos(th).ravel()]
    out = {"s": s * R}
    for name, srcs in (("rad", rad), ("tan", tan)):
        V = series_pair(srcs, X).reshape(SX.shape)
        V[~ok] = np.nan
        out[f"map_{name}"] = V
    return out


def compute():
    e1, ed = checks()
    out = {"check_homog": e1, "check_dip_rad": ed["radial"], "check_dip_tan": ed["tangential"]}
    out.update(fem())
    out.update(transfer())
    out.update(maps())
    L.cache_save("ch17_eeg", **out)


def plot():
    d = L.cache_load("ch17_eeg")
    cv = L.cache_load("ch17_eeg_conv")["rows"] if (L.CACHE / "ch17_eeg_conv.npz").exists() else None
    K.savedata("ch17_eeg", conv=cv if cv is not None else np.zeros((0, 7)), **d)
    p = DD                                   # pair: dipole moment I * DD; convert V/(A m) -> uV per nA m (x 1e-3)
    u = 1e-3 / p
    fig = plt.figure(figsize=(13.6, 8.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95], hspace=0.45, wspace=1.35)
    s = d["s"] * 100
    for j, (name, lab) in enumerate((("rad", "radial dipole"), ("tan", "tangential dipole"))):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        V = d[f"map_{name}"] * u
        v = np.nanmax(np.abs(V))
        im = ax.imshow(V, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v, extent=[s[0], s[-1], s[0], s[-1]])
        ax.contour(s, s, V, levels=np.linspace(-v, v, 13), colors="k", linewidths=0.4, alpha=0.5)
        ax.add_patch(plt.Circle((0, 0), RADII[-1] * np.pi / 2 * 100, fill=False, ls="--", color=K.GREY, lw=0.8))
        if name == "rad":
            ax.plot(0, 0, "o", ms=6, mfc="none", mec=K.INK); ax.plot(0, 0, ".", ms=3, color=K.INK)
        else:
            ax.annotate("", xy=(1.6, 0), xytext=(-1.6, 0), arrowprops=dict(arrowstyle="-|>", color=K.INK, lw=1.4))
        ax.set_xlabel("distance along the scalp (cm)"); ax.set_ylabel("(cm)")
        ax.set_title(f"{lab}, scalp potential")
        cb = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        if name == "rad":
            cb.set_label("µV per nA·m")
        print(f"map {name}: peak |V| = {v:.4f} uV per nA m; positive peak at "
              f"{np.unravel_index(np.nanargmax(V), V.shape)}")
    # meridian check
    ax = fig.add_subplot(gs[0, 4:])
    for name, col, lab in (("rad", K.ACC, "radial"), ("tan", K.ACC2, "tangential")):
        X = d[f"{name}_X"]
        th = np.degrees(np.arctan2(X[:, 0], X[:, 2]))
        o = np.argsort(th)
        ax.plot(th[o], d[f"{name}_ser"][o] * u, "-", color=col, lw=1.5, label=f"{lab}: series")
        ax.plot(th[o][::2], d[f"{name}_fem"][o][::2] * u, "o", ms=3, color=col, mfc="white",
                label=f"{lab}: FEM, error {100 * d[f'{name}_err'][0]:.2f}%")
    ax.axhline(0, color=K.GREY, lw=0.7)
    ax.set_xlabel("angle from the dipole along a meridian (°)"); ax.set_ylabel("µV per nA·m")
    ax.set_title("FEM (P2, 4 mm) against the series")
    ax.legend(fontsize=8, loc="upper right"); ax.set_xlim(-180, 180); ax.set_xticks([-180, -90, 0, 90, 180])
    # transfer function
    ax = fig.add_subplot(gs[1, :4])
    l = d["l"][1:]
    for k, col, lab, ls in (("H_brain", K.GREY, "on the brain surface (no skull or scalp in between)", "-"),
                            ("H_hom", K.BLUE, "homogeneous sphere, scalp", "--"),
                            ("H_0.01", K.ORANGE, "4 shells, skull 0.01 S/m", "-"),
                            ("H_0.0066", K.ACC2, "4 shells, skull 0.0066 S/m", "-"),
                            ("H_0.0042", K.ACC, "4 shells, skull 0.0042 S/m", "-")):
        h = d[k][1:] / d[k][1]
        ax.semilogy(l, h, ls, color=col, lw=1.8 if k == "H_0.0042" else 1.3, label=lab)
    rr = d["H_0.0042"][1:] / d["H_brain"][1:]
    ax.semilogy(l, rr / rr[0], ":", color=K.INK, lw=1.3, label="CSF + skull + scalp alone (scalp ÷ brain surface)")
    ax.set_xlim(1, 120); ax.set_ylim(1e-7, 2)
    ax.axhline(0.5, color=K.GREY, lw=0.6, ls=":")
    for lv, txt in ((84, "ch10 stripes (5.8 mm)"),):
        ax.axvline(lv, color=K.INK, lw=0.8, ls=":")
        ax.text(lv + 1, 3e-7, txt, fontsize=8.5, rotation=90, va="bottom")
    ax.set_xlabel("spherical-harmonic degree $\\ell$ of the cortical pattern")
    ax.set_ylabel("potential, relative to $\\ell = 1$")
    ax.set_title("the spatial transfer function of the head")
    ax.legend(fontsize=8, loc="lower left")
    top = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
    ticks = [2, 5, 10, 20, 40, 80, 120]
    top.set_xticks(ticks)
    top.set_xticklabels([f"{2 * np.pi * R0_SHEET * 100 / np.sqrt(t * (t + 1)):.2g}" for t in ticks], fontsize=8.5)
    top.set_xlabel("wavelength on the cortex (cm)", fontsize=10)
    # convergence
    ax = fig.add_subplot(gs[1, 4:])
    if cv is not None:
        for deg, col, mk in ((1, K.ORANGE, "o"), (2, K.ACC, "s")):
            r = cv[cv[:, 0] == deg]
            ax.loglog(r[:, 3], 100 * r[:, 4], mk + "-", color=col, label=f"P{deg}, rel. L2 error")
            ax.loglog(r[:, 3], 100 * r[:, 5], mk + "--", color=col, mfc="white", label=f"P{deg}, max error / peak")
            for row in r:
                ax.annotate(f"{1e3 * row[1]:.0f} mm", (row[3], 100 * row[4]), textcoords="offset points", xytext=(4, -10), fontsize=7.5)
        ax.set_xlabel("degrees of freedom"); ax.set_ylabel("scalp error (%)")
        ax.legend(fontsize=7.5)
    ax.set_title("mesh convergence")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.93, bottom=0.07)
    K.save(fig, "ch17_eeg", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["compute", "plot"]
    for w in which:
        if w == "conv":
            L.cache_save("ch17_eeg_conv", rows=conv())
        else:
            globals()[w]()
