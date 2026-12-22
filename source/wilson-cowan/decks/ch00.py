"""Deck for Chapter 0: A Dynamics Primer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck00(GeoDeck):
    chapter = "Chapter 0 · Primer"
    title = "A Dynamics Primer"
    subtitle = "Flows, phase planes, bifurcations and noise, in pictures"

    def construct(self):
        self.title_card()
        self.phase_line()
        self.jacobian_steps()
        self.show_figure("ch00_tracedet", "Trace and determinant decide the local picture",
                         "Saddles for $\\Delta < 0$; nodes and foci for $\\Delta > 0$, split by $\\Delta = \\tau^2/4$; centres on $\\tau = 0$, the Hopf borderline.")
        self.saddle_node()
        self.hopf()
        self.show_figure("ch00_noise", "Noise turns a flow into a cloud",
                         "A Langevin trajectory hops between wells; its histogram matches the Fokker–Planck density $e^{-2V/D}$ (XPPAUT).")
        self.bullets("Further reading", ["Strogatz (2015): nonlinear dynamics in the geometric style",
                                         "Kuznetsov (2004); Guckenheimer and Holmes (1983): bifurcations and normal forms",
                                         "Ermentrout and Terman (2010); Izhikevich (2007): dynamics applied to neurons",
                                         "Ermentrout (2002): the guide to XPPAUT, behind every figure",
                                         "Open: when a two-variable model reproduces the bifurcations of a network"], font_size=26)
        self.recap(["On a line: fixed points are zeros of $f$; the slope's sign decides stability",
                    "In the plane: nullcline crossings; trace and determinant of the Jacobian",
                    "Stability is lost at a saddle-node ($\\det J = 0$) or a Hopf ($\\mathrm{tr}\\,J = 0$, $\\det J > 0$); they meet at a Bogdanov–Takens point",
                    "Noise: a Langevin equation for one path; Fokker–Planck or master equations for probabilities"])

    def phase_line(self):
        h = heading("A flow on a line: draw $f$, not the solution")
        ax = plane((-1.6, 1.6, 0.8), (-1.5, 1.5, 0.75), width=7.0, height=4.2, at=pt(-2.2, -0.4), xlabel="x", ylabel="\\dot x")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        xs = np.linspace(-1.55, 1.55, 300)
        F = lambda x: x - x ** 3
        self.play(m.Create(curve(ax, np.c_[xs, np.clip(F(xs), -1.5, 1.5)], color=TEAL, width=4)))
        arr = flow_arrows(ax, np.linspace(-1.45, 1.45, 12), F, scale=0.3)
        fps = m.VGroup(*[m.Dot(ax.c2p(x, 0), radius=0.11, color=YELLOW if st else m.BLACK, stroke_color=YELLOW, stroke_width=3) for x, st in [(-1, True), (0, False), (1, True)]])
        self.play(m.FadeIn(arr), m.FadeIn(fps))
        txt = prose("$f > 0$: move right\n$f < 0$: move left\nzeros: fixed points\nslope $< 0$: stable (filled)\nslope $> 0$: unstable (open)", font_size=26, color=YELLOW).move_to(pt(4.6, 0.3))
        self.play(m.FadeIn(txt))
        self.next_slide("phase line")
        x = m.ValueTracker(0.08)
        ball = m.always_redraw(lambda: m.Dot(ax.c2p(x.get_value(), 0), radius=0.13, color=MAGENTA))
        self.add(ball)
        self.play(x.animate.set_value(0.995), run_time=3, rate_func=m.smooth)
        x.set_value(-0.08)
        self.play(x.animate.set_value(-0.995), run_time=3, rate_func=m.smooth)
        msg = prose("two starts close to 0, two different fates: $x = 0$ is the boundary between the basins", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("basins")
        self.clear()

    def jacobian_steps(self):
        self.steps("Two variables: linearise at a fixed point", [
            (r"\dot x = f(x, y), \quad \dot y = g(x, y)", "nullclines: $f = 0$ (vertical arrows), $g = 0$ (horizontal arrows)"),
            (r"\dot{\vec\delta} = J\vec\delta, \quad J = \begin{pmatrix} f_x & f_y \\ g_x & g_y \end{pmatrix}", "small deviations obey a linear equation"),
            (r"\lambda_{1,2} = \frac{\tau \pm \sqrt{\tau^2 - 4\Delta}}{2}", "$\\tau = \\mathrm{tr}\\,J$, $\\Delta = \\det J$"),
            (r"\Delta < 0: \text{saddle}; \quad \Delta > 0,\ \tau < 0: \text{stable}", "complex eigenvalues (spirals) when $\\tau^2 < 4\\Delta$"),
        ], eq_size=36)

    def saddle_node(self):
        h = heading("Saddle-node: two fixed points meet and vanish")
        ax = plane((-1.5, 1.5, 0.75), (-1.0, 2.0, 1.0), width=6.4, height=4.6, at=pt(-2.6, -0.4), xlabel="x", ylabel="\\dot x")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        r = m.ValueTracker(-0.8)
        xs = np.linspace(-1.45, 1.45, 300)
        cv = m.always_redraw(lambda: curve(ax, np.c_[xs, np.clip(r.get_value() + xs ** 2, -1, 2)], color=TEAL, width=4))
        zero = m.Line(ax.c2p(-1.5, 0), ax.c2p(1.5, 0), color=MUTED)

        def fps():
            g = m.VGroup()
            if r.get_value() < 0:
                q = np.sqrt(-r.get_value())
                g.add(m.Dot(ax.c2p(-q, 0), radius=0.11, color=YELLOW), m.Dot(ax.c2p(q, 0), radius=0.11, color=m.BLACK, stroke_color=YELLOW, stroke_width=3))
            return g
        fp = m.always_redraw(fps)
        lab = m.always_redraw(lambda: prose(f"$r = {r.get_value():.2f}$", font_size=30).move_to(pt(3.8, 1.8)))
        eq = tex(r"\dot x = r + x^2", font_size=40).move_to(pt(3.8, 0.8))
        self.add(zero, cv, fp, lab)
        self.play(m.FadeIn(eq))
        why = prose("the parabola rises with $r$;\nits two zeros approach, merge\nat $r = 0$ and disappear.\nA population jumping from\nlow to high activity passes\nthrough one (Chapter 3);\ntwo in a row give hysteresis", font_size=24, color=YELLOW).move_to(pt(3.9, -1.2))
        self.play(m.FadeIn(why))
        self.next_slide("two points")
        self.play(r.animate.set_value(0.4), run_time=4, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("gone")
        self.clear()

    def hopf(self):
        h = heading("Hopf: a stable spiral turns into a limit cycle")
        axs = [plane((-1, 1, 1), (-1, 1, 1), width=3.8, height=3.8, at=pt(-4.4 + 4.4 * j, -0.6), xlabel="x", ylabel="y", ticks=False) for j in range(3)]
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=0.8)
        for ax, mu in zip(axs, [-0.2, 0.0, 0.3]):
            F = lambda X, mu=mu: np.array([mu * X[0] - X[1] - X[0] * (X[0] ** 2 + X[1] ** 2), X[0] + mu * X[1] - X[1] * (X[0] ** 2 + X[1] ** 2)])
            lab = prose(f"$\\mu = {mu}$", font_size=28).next_to(ax, m.UP, buff=0.1)
            self.play(m.FadeIn(lab), run_time=0.4)
            for x0, col in [((0.9, 0), MAGENTA), ((0.05, 0), TEAL)]:
                X = rk4(F, x0, 40 if mu != 0 else 60, 0.02)
                self.trace(ax, X[::4], color=col, run_time=1.6, width=2.5, r=0.05)
        msg = prose("Supercritical Hopf, $\\dot r = \\mu r - r^3$: for $\\mu < 0$ every spiral shrinks; for $\\mu > 0$ the origin repels and a cycle of radius $\\sqrt{\\mu}$ attracts", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("hopf")
        self.clear()
