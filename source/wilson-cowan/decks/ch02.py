"""Deck for Chapter 2: One Neuron."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck02(GeoDeck):
    chapter = "Chapter 2"
    title = "One Neuron"
    subtitle = "Excitability, f–I curves and the two ways to start firing"

    def construct(self):
        self.title_card()
        self.show_figure("ch02_hh", "The Hodgkin–Huxley spike: all or none",
                         "Hodgkin and Huxley (1952). Pulses up to 6 give graded bumps, 8 and 12 full spikes. No threshold voltage is in the equations: it emerges.")
        self.fhn()
        self.theta()
        self.show_figure("ch02_fi", "Two kinds of f–I curve",
                         "Rinzel and Ermentrout (1998): Hodgkin–Huxley jumps to about 60 Hz (type II, Hopf); the θ-neuron starts from zero as $\\sqrt{I}/\\pi$ (type I).")
        self.bullets("From one neuron to a population gain", [
            "Every f–I curve is threshold-like: zero below, rising above",
            "Heterogeneous thresholds and input noise smooth it into a sigmoid (Chapter 4)",
            "Type I neurons can fire arbitrarily slowly: a continuous code",
            "The θ-neuron's phase picture leads to exact population equations (Chapter 14)",
        ])
        self.bullets("Limits of a gain function", [
            "Trust $f$ when inputs change slowly compared with the spike dynamics",
            "and only when neurons fire asynchronously; otherwise see Chapters 13 and 14",
            "Similar f–I curves can follow fast inputs differently (Fourcaud-Trocmé et al. 2003)",
            "A neuron's type can change with its state (Prescott et al. 2008)"], font_size=28)
        self.bullets("Further reading", [
            "Rinzel and Ermentrout (1998): firing types from bifurcations",
            "Tateno et al. (2004): type I pyramidal cells, type II fast-spiking interneurons",
            "Ermentrout and Kopell (1986); Ermentrout (1996): the canonical θ-neuron",
            "Izhikevich (2007); Ermentrout and Terman (2010): book-length treatments",
            "Brette and Gerstner (2005): the adaptive exponential integrate-and-fire model"], font_size=26)
        self.recap(["A spike: fast positive feedback (Na), slow negative feedback (inactivation, K)",
                    "Phase plane: the threshold is the middle branch of the cubic nullcline",
                    "Firing starts through a Hopf (type II: a jump) or a saddle-node on a circle (type I: $\\nu \\propto \\sqrt{I}$ from zero)",
                    "Heterogeneity and noise turn thresholds into smooth gain functions"])

    def fhn(self):
        h = heading("FitzHugh–Nagumo: the threshold is a curve in the plane")
        ax = plane((-2.5, 2.5, 1.0), (-1, 2, 1.0), width=6.4, height=4.0, at=pt(-2.6, -0.1), xlabel="v", ylabel="w")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        v = np.linspace(-2.45, 2.45, 300)
        cub = curve(ax, np.c_[v, np.clip(v - v ** 3 / 3, -1, 2)], color=GREEN, width=4)
        vl = v[((v + 0.7) / 0.8 <= 2) & ((v + 0.7) / 0.8 >= -0.95)]
        lin = curve(ax, np.c_[vl, (vl + 0.7) / 0.8], color=RED, width=4)
        self.play(m.Create(cub), m.Create(lin))
        rest = m.Dot(ax.c2p(-1.199, -0.624), radius=0.11, color=YELLOW)
        self.play(m.FadeIn(rest))
        F = lambda X: np.array([X[0] - X[0] ** 3 / 3 - X[1], 0.08 * (X[0] + 0.7 - 0.8 * X[1])])
        txt = prose("$\\dot v = v - v^3/3 - w$ (fast)\n$\\dot w = \\varepsilon(v + 0.7 - 0.8w)$ (slow)\n\ngreen: $\\dot v = 0$, a cubic\nred: $\\dot w = 0$, a line", font_size=24).move_to(pt(4.4, 1.0))
        self.play(m.FadeIn(txt))
        self.next_slide("nullclines")
        for dv, col in [(0.45, BLUE), (0.65, MAGENTA)]:
            X = rk4(F, (-1.199 + dv, -0.624), 60, 0.02)
            self.trace(ax, X[::5], color=col, run_time=3)
        msg = prose("small kick: back to rest. Large kick: across the middle branch, a jump to the right branch, a slow climb, a fall back: a spike", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("excitability")
        self.clear()

    def theta(self):
        h = heading("The θ-neuron: rest and threshold merge, then the phase runs round")
        R = 1.8; c0 = pt(-3.4, -0.5)
        ring = m.Circle(radius=R, color=MUTED, stroke_width=3).move_to(c0)
        spike = m.Dot(c0 + pt(-R, 0), radius=0.1, color=RED)
        sl = prose("spike at $\\theta = \\pi$", font_size=22, color=RED).move_to(c0 + pt(-0.35, 0))
        ax = plane((-3.2, 3.2, 3.2), (-1, 2.2, 1), width=5.4, height=3.6, at=pt(3.2, -0.3), xlabel="\\theta", ylabel="\\dot\\theta", ticks=False)
        self.play(m.FadeIn(h), m.Create(ring), m.FadeIn(spike), m.FadeIn(sl), m.Create(ax), run_time=0.8)
        I = m.ValueTracker(-0.3)
        th = np.linspace(-np.pi, np.pi, 300)
        cv = m.always_redraw(lambda: curve(ax, np.c_[th, 1 - np.cos(th) + (1 + np.cos(th)) * I.get_value()], color=TEAL, width=4))
        zero = m.Line(ax.c2p(-3.2, 0), ax.c2p(3.2, 0), color=MUTED)

        def roots():
            i = I.get_value(); g = m.VGroup()
            if i < 0:
                t0 = np.arccos((1 + i) / (1 - i))
                g.add(m.Dot(c0 + R * np.array([np.cos(-t0), np.sin(-t0), 0]), radius=0.11, color=YELLOW),
                      m.Dot(c0 + R * np.array([np.cos(t0), np.sin(t0), 0]), radius=0.11, color=m.BLACK, stroke_color=YELLOW, stroke_width=3),
                      m.Dot(ax.c2p(-t0, 0), radius=0.09, color=YELLOW), m.Dot(ax.c2p(t0, 0), radius=0.09, color=m.BLACK, stroke_color=YELLOW, stroke_width=3))
            return g
        rt = m.always_redraw(roots)
        lab = m.always_redraw(lambda: prose(f"$I = {I.get_value():.2f}$", font_size=30).move_to(pt(4.9, 2.2)))
        eq = tex(r"\dot\theta = 1 - \cos\theta + (1 + \cos\theta)I", font_size=34).move_to(pt(3.2, -2.6))
        self.add(zero, cv, rt, lab)
        self.play(m.FadeIn(eq))
        self.next_slide("rest and threshold")
        self.play(I.animate.set_value(0.25), run_time=4, rate_func=m.linear)
        TH = rk4(lambda X: np.array([1 - np.cos(X[0]) + (1 + np.cos(X[0])) * 0.25]), (-2.5,), 25, 0.01)[:, 0]
        k = m.ValueTracker(0)
        dot = m.always_redraw(lambda: m.Dot(c0 + R * np.array([np.cos(TH[int(k.get_value())]), np.sin(TH[int(k.get_value())]), 0]), radius=0.13, color=MAGENTA))
        self.add(dot)
        self.play(k.animate.set_value(len(TH) - 1), run_time=8, rate_func=m.linear)
        msg = prose("just past $I = 0$ the phase lingers near $\\theta = 0$: long period, rate from zero, $\\nu = \\sqrt{I}/\\pi$; canonical for type I (Ermentrout 1996)", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("type I")
        self.clear()
