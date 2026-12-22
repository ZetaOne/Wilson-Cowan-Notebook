"""Deck for Chapter 10: Patterns and hallucinations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403

A, C = 1.5, 0.6


def what(k):
    return np.sqrt(np.pi) * (A * np.exp(-k ** 2 / 4) - 3 * C * np.exp(-9 * k ** 2 / 4))


class Deck10(GeoDeck):
    chapter = "Chapter 10"
    title = "Patterns and Hallucinations"
    subtitle = "Turing instability and Ermentrout and Cowan (1979): Klüver's form constants"

    def construct(self):
        self.title_card()
        self.linearise()
        self.dispersion()
        self.ring()
        self.sheets()
        self.add_sphere()
        self.add_folded()
        self.logmap()
        self.show_figure("ch10_logpolar", "Stripes and spots in cortex, seen as form constants",
                         "Vertical stripes: tunnel. Horizontal: funnel. Oblique: spiral. Hexagonal spots: honeycomb and cobweb lattices.")
        self.add_bounded()
        self.bullets("Limits", ["Explains the geometry of the form constants, and only the geometry",
                                "Homogeneous, isotropic V1; silent on the pharmacology that raises the gain",
                                "A pattern that appears and stays; reported hallucinations drift and change",
                                "Whether drug and migraine patterns arise like flicker patterns is open"])
        self.bullets("Further reading", ["Ermentrout and Cowan (1979): hallucinations as a Turing instability in V1",
                                         "Bressloff et al. (2001): orientation, edges and contours",
                                         "Billock and Tsou (2007); Rule et al. (2011): flicker-induced patterns",
                                         "Pang et al. (2023); Sina Mansour et al. (2024): the cortical eigenmode debate",
                                         "Ermentrout (1998); Bressloff (2012): neural fields as pattern formation"])
        self.recap(["Linearise a field: each wave $e^{ikx}$ grows at $\\lambda(k) = -1 + \\gamma\\hat w(k)$",
                    "Mexican hat: $\\hat w$ peaks at $k_c > 0$; raising the gain destabilises wavelength $2\\pi/k_c$ first (Turing)",
                    "2-D: the nonlinearity selects stripes (symmetric gain) or hexagons (asymmetric gain)",
                    "Retina $\\to$ cortex is a complex log: stripes and spots are seen as Klüver's form constants"])

    def linearise(self):
        self.steps("When does a uniform state break into a pattern?", [
            (r"u = u_0 + \delta u", "perturb the uniform state"),
            (r"\partial_t\delta u = -\delta u + \gamma\!\int w(x-y)\,\delta u(y)\,dy", "keep first-order terms; $\\gamma = f'(u_0)$ is the gain"),
            (r"\delta u = e^{\lambda t}e^{ikx}", "one wave: convolution multiplies it by $\\hat w(k)$"),
            (r"\lambda(k) = -1 + \gamma\,\hat w(k)", "the dispersion relation: each wavelength grows or decays on its own"),
        ], eq_size=36)

    def dispersion(self):
        h = heading("Raise the gain: the peak of $\\lambda(k)$ crosses zero first")
        ax = plane((0, 4, 1), (-2, 1, 1), width=7.6, height=4.4, at=pt(-2.0, -0.3), xlabel="k", ylabel="\\lambda")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        k = np.linspace(0, 4, 400)
        gc = 1 / what(k).max()
        kc = k[np.argmax(what(k))]
        g = m.ValueTracker(0.5)
        cur = m.always_redraw(lambda: curve(ax, np.column_stack([k, np.clip(-1 + g.get_value() * gc * what(k), -2, 1)]), color=TEAL, width=4))
        zero = m.DashedLine(ax.c2p(0, 0), ax.c2p(4, 0), color=MUTED, stroke_width=2)
        lab = m.always_redraw(lambda: prose(f"gain $= {g.get_value():.2f}\\,\\gamma_c$", font_size=30).move_to(pt(4.6, 1.8)))
        self.add(zero, cur, lab)
        self.play(g.animate.set_value(1.3), run_time=6, rate_func=m.linear)
        mk = m.DashedLine(ax.c2p(kc, -2), ax.c2p(kc, 1), color=ORANGE, stroke_width=2)
        t = prose(f"$k = 0$ stays negative (far inhibition wins);\nthe peak at $k_c = {kc:.2f}$ grows first:\na pattern of wavelength $2\\pi/k_c$", font_size=22, color=YELLOW, width=4.0).move_to(pt(4.9, -1.6))
        self.play(m.Create(mk), m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("dispersion")
        self.clear()

    def ring(self):
        d = data("ch10_ring")
        t, x, U = d["t"], d["x"], d["u"]
        h = heading("On a ring of 256 populations (XPPAUT): noise grows into a pattern")
        ax = plane((0, 64, 16), (-0.8, 0.8, 0.4), width=9.0, height=4.0, at=pt(-0.6, -0.3), xlabel="x", ylabel="u - \\theta")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        k = m.ValueTracker(0)
        prof = m.always_redraw(lambda: curve(ax, np.column_stack([x, U[:, int(k.get_value())]]), color=MAGENTA, width=3))
        lab = m.always_redraw(lambda: prose(f"$t = {t[int(k.get_value())]:.0f}$", font_size=30).move_to(pt(5.2, 2.0)))
        self.add(prof, lab)
        self.play(k.animate.set_value(len(t) - 1), run_time=7, rate_func=m.linear)
        msg = prose("ten peaks on a ring of length 64: wavelength 6.4, the allowed one closest to $2\\pi/k_c = 5.76$", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("ring")
        self.clear()

    def sheets(self):
        d = data("ch10_2d")
        h = heading("On a sheet: stripes, spots or holes")
        ims = m.Group(*[image_from_array(d[k], cmap="RdBu_r", height=3.8) for k in ("stripes", "spots", "holes")]).arrange(m.RIGHT, buff=0.4).move_to(pt(0, -0.2))
        labs = m.VGroup(*[prose(s, font_size=24).next_to(im, m.DOWN, buff=0.2) for s, im in zip(
            ["symmetric gain: stripes", "threshold above: spots", "threshold below: holes"], ims)])
        self.play(m.FadeIn(h), m.FadeIn(ims), m.FadeIn(labs), run_time=1.4)
        t = prose("all directions with $|\\vec k| = k_c$ are equally unstable; the nonlinearity chooses the combination", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("2d patterns")
        self.clear()

    def logmap(self):
        h = heading("Retina to cortex is a complex logarithm: $(x_1, x_2) = (\\log r, \\varphi)$")
        cx = plane((-1.5, 1.5, 1.5), (-3.2, 3.2, 3.2), width=4.4, height=4.4, at=pt(-3.6, -0.6), xlabel="x_1", ylabel="x_2", ticks=False)
        vx = plane((-1.6, 1.6, 0.8), (-1.6, 1.6, 0.8), width=4.4, height=4.4, at=pt(3.4, -0.6), xlabel="", ylabel="", ticks=False)
        l1 = prose("cortex", font_size=26, color=MUTED).next_to(cx, m.UP, buff=0.05)
        l2 = prose("visual field", font_size=26, color=MUTED).next_to(vx, m.UP, buff=0.05)
        self.play(m.FadeIn(h), m.Create(cx), m.Create(vx), m.FadeIn(l1), m.FadeIn(l2), run_time=1.0)
        s = m.ValueTracker(0)
        # path 1: vertical line in cortex (x1 = 0) -> circle r = 1
        p1 = m.always_redraw(lambda: curve(cx, np.column_stack([np.zeros(50), np.linspace(-np.pi, -np.pi + s.get_value(), 50)]), color=MAGENTA, width=4))
        q1 = m.always_redraw(lambda: curve(vx, np.column_stack([np.cos(np.linspace(-np.pi, -np.pi + s.get_value(), 80)),
                                                                 np.sin(np.linspace(-np.pi, -np.pi + s.get_value(), 80))]), color=MAGENTA, width=4))
        self.add(p1, q1)
        self.play(s.animate.set_value(2 * np.pi), run_time=3, rate_func=m.linear)
        t1 = prose("vertical line $\\to$ circle", font_size=24, color=MAGENTA).move_to(pt(0, 2.2))
        self.play(m.FadeIn(t1))
        self.next_slide("vertical to circle")
        s2 = m.ValueTracker(-1.5)
        p2 = m.always_redraw(lambda: curve(cx, np.column_stack([np.linspace(-1.5, s2.get_value(), 50), np.full(50, 0.8)]), color=TEAL, width=4))
        q2 = m.always_redraw(lambda: curve(vx, np.column_stack([np.exp(np.linspace(-1.5, s2.get_value(), 50)) * np.cos(0.8),
                                                                 np.exp(np.linspace(-1.5, s2.get_value(), 50)) * np.sin(0.8)]), color=TEAL, width=4))
        self.add(p2, q2)
        self.play(s2.animate.set_value(0.4), run_time=3, rate_func=m.linear)
        t2 = prose("horizontal line $\\to$ ray", font_size=24, color=TEAL).move_to(pt(0, 1.6))
        self.play(m.FadeIn(t2))
        self.next_slide("horizontal to ray")
        s3 = m.ValueTracker(-1.5)
        p3 = m.always_redraw(lambda: curve(cx, np.column_stack([np.linspace(-1.5, s3.get_value(), 60), -2.5 + 2.0 * (np.linspace(-1.5, s3.get_value(), 60) + 1.5)]), color=ORANGE, width=4))
        q3 = m.always_redraw(lambda: curve(vx, np.column_stack([np.exp(np.linspace(-1.5, s3.get_value(), 120)) * np.cos(-2.5 + 2.0 * (np.linspace(-1.5, s3.get_value(), 120) + 1.5)),
                                                                 np.exp(np.linspace(-1.5, s3.get_value(), 120)) * np.sin(-2.5 + 2.0 * (np.linspace(-1.5, s3.get_value(), 120) + 1.5))]), color=ORANGE, width=4))
        self.add(p3, q3)
        self.play(s3.animate.set_value(0.45), run_time=3, rate_func=m.linear)
        t3 = prose("oblique line $\\to$ spiral", font_size=24, color=ORANGE).move_to(pt(0, 1.0))
        self.play(m.FadeIn(t3))
        msg = prose("so cortical stripes are seen as tunnels, funnels and spirals (Schwartz, 1977)", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("spiral")
        self.clear()

    def add_sphere(self):
        """Item 2: on a sphere only a ladder of wavenumbers fits; a pattern grows on a turning sphere."""
        h = heading("On a sphere only a ladder of wavelengths fits")
        ax = plane((0, 2.5, 0.5), (-1.5, 0.5, 0.5), width=7.4, height=4.4, at=pt(-2.3, -0.4), xlabel="k", ylabel="\\lambda")
        k = np.linspace(0, 2.5, 400)
        gc = 1 / what(k).max()
        flat = curve(ax, np.column_stack([k, -1 + gc * what(k)]), color=MUTED, width=3)
        zero = m.DashedLine(ax.c2p(0, 0), ax.c2p(2.5, 0), color=MUTED, stroke_width=2)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(flat), m.Create(zero), run_time=1.2)
        t0 = prose("flat sheet: every $k$ is allowed", font_size=24, color=MUTED, width=4.6).move_to(pt(4.3, 1.9))
        self.play(m.FadeIn(t0))
        self.next_slide("flat curve")
        R = 5.0
        ls = np.arange(0, 13)
        kl = np.sqrt(ls * (ls + 1)) / R
        gR = 1 / what(kl).max()
        lc = int(np.argmax(what(kl)))
        dots = m.VGroup(*[dot(ax, (kk, -1 + gR * what(kk)), color=MAGENTA if l == lc else TEAL, r=0.085)
                          for l, kk in zip(ls, kl) if kk <= 2.5])
        t1 = prose("sphere of radius $R = 5$:\n$k^2 \\to \\ell(\\ell+1)/R^2$, $\\ell = 0, 1, 2, \\dots$\nrung $\\ell$ holds $2\\ell+1$ patterns $Y_\\ell^m$",
                   font_size=24, width=4.8).move_to(pt(4.3, 0.4))
        self.play(m.LaggedStart(*[m.FadeIn(d_, scale=0.5) for d_ in dots], lag_ratio=0.15), m.FadeIn(t1), run_time=2.0)
        t2 = prose(f"$\\ell = {lc}$ goes first, at $\\gamma_c = {gR:.4f}$\n(flat sheet: ${gc:.4f}$)", font_size=24, color=YELLOW, width=4.8).move_to(pt(4.3, -1.5))
        self.play(m.FadeIn(t2))
        self.wait(HOLD)
        self.next_slide("sphere ladder")
        self.clear()

        # a pattern growing on a turning sphere (orthographic view of the FEM field on a lat-long grid)
        import matplotlib
        d = data("ch10_sphere_patterns")
        G, T = d["R5_b25__grid"], d["R5_b25__grid_t"]
        s = np.abs(G[-1]).max()
        cm = matplotlib.colormaps["RdBu_r"]
        n = 300
        xs = np.linspace(-1, 1, n)
        X, Y = np.meshgrid(xs, -xs)
        inside = X ** 2 + Y ** 2 < 1
        Z = np.sqrt(np.clip(1 - X ** 2 - Y ** 2, 0, 1))
        el = np.radians(20)
        shade = np.clip(0.35 + 0.65 * (-0.4 * X + 0.5 * Y + 0.77 * Z), 0.25, 1)[..., None]

        def frame(i, rot):
            # view coords (X right, Y up, Z to viewer) -> world: tilt about X by el, then spin about the pole by rot
            yv = Y * np.cos(el) + Z * np.sin(el)
            zv = -Y * np.sin(el) + Z * np.cos(el)
            wx, wy, wz = zv * np.cos(rot) - X * np.sin(rot), zv * np.sin(rot) + X * np.cos(rot), yv
            th = np.arccos(np.clip(wz, -1, 1)); ph = np.arctan2(wy, wx)
            a = G[int(i)]
            vals = a[np.clip((th / np.pi * (a.shape[0] - 1)).round().astype(int), 0, a.shape[0] - 1),
                     np.clip(((ph + np.pi) / (2 * np.pi) * (a.shape[1] - 1)).round().astype(int), 0, a.shape[1] - 1)]
            rgba = cm(np.clip(0.5 + 0.5 * vals / s, 0, 1))
            rgba[..., :3] *= shade
            rgba[..., 3] = inside
            im = m.ImageMobject((rgba * 255).astype(np.uint8))
            im.scale_to_fit_height(5.4)
            return im.move_to(pt(-2.4, -0.45))

        h = heading("Noise grows into spots on a sphere ($R = 5$, threshold raised)")
        kk = m.ValueTracker(0)
        sph = m.always_redraw(lambda: frame(kk.get_value(), 0.9 * kk.get_value() / (len(T) - 1) * 2 * np.pi))
        lab = m.always_redraw(lambda: prose(f"$t = {T[int(kk.get_value())]:.0f}$", font_size=30).move_to(pt(-2.4, 2.45)))
        self.play(m.FadeIn(h), run_time=0.6)
        self.add(sph, lab)
        self.next_slide("sphere start")
        self.play(kk.animate.set_value(len(T) - 1), run_time=9, rate_func=m.linear)
        dom = int(d["R5_b25__dom"])
        msg = prose(f"FEniCSx on a gmsh sphere; the book's\nMexican hat applied as heat flow\nalong the surface.\n\n"
                    f"Final pattern: degree $\\ell = {dom}$,\nthe rung predicted to go first.\n\n"
                    f"Which of its $2\\ell+1$ patterns\nwins is up to the nonlinearity.", font_size=24, width=5.2).move_to(pt(3.9, -0.3))
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("sphere pattern")
        self.clear()
        self.show_figure("ch10_sphere_patterns", "Patterns on spheres of radius 5 and 10 (Blender renders)",
                         "Gain $1.3\\,\\gamma_c$ (threshold raised: slope $1.14\\,\\gamma_c$ at rest). Bars: share of the pattern's power in each degree $\\ell$; magenta: the predicted $\\ell_c$.")

    def add_folded(self):
        """Item 16: folded sheets (synthetic)."""
        self.show_figure("ch10_folded", "Folded sheets: only intrinsic geometry matters",
                         "Corrugated (developable): the spectrum of the unrolled sheet. Egg-crate (curved two ways): more area, a denser ladder, as Weyl's law predicts.")

    def add_bounded(self):
        """Item 10: a bounded V1 with no-flux edges."""
        self.show_figure("ch10_bounded", "A bounded V1: only modes that fit the domain",
                         "Rectangle: modes $\\cos(m\\pi x_1/L_1)\\cos(n\\pi x_2/L_2)$; tunnels and funnels fit, spirals do not. Bottom: V1 outline, $w = S\\log(z + a)$.")
