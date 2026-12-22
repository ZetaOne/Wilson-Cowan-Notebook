"""Deck for Chapter 15: Fluctuations and finite size."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck15(GeoDeck):
    chapter = "Chapter 15"
    title = "Fluctuations and Finite Size"
    subtitle = "Master equation, linear noise approximation and metastability"

    def construct(self):
        self.title_card()
        self.model()
        self.show_figure("ch15_finite", "Finite populations fluctuate; the variance falls like $1/N$",
                         "Exact (Gillespie) simulations against the linear noise approximation (15.4); at $N = 200$ the distribution is skewed.")
        self.lna()
        self.wells()
        self.add_quasi3d()
        self.show_figure("ch15_exitmap", "Two populations: escape over a saddle without a potential",
                         "Mean time to switch on (FEniCSx): a plateau over the rest basin, half as high at the saddle; escapes leave by a route other than the reversed relaxation path.")
        self.bullets("Limits", ["Two-state neurons: no membrane potential; the prefactor of $1/N$ depends on the neuron model",
                                "All-to-all coupling: in sparse or structured networks correlations need not vanish",
                                "Fokker–Planck truncates the master equation; rare events need WKB (Bressloff, 2010)"])
        self.bullets("Further reading", ["Ohira and Cowan (1993); Buice and Cowan (2007): the two-state population",
                                         "van Kampen (1961, 2007): the system-size expansion",
                                         "Hänggi, Talkner and Borkovec (1990): Kramers' law and its refinements",
                                         "Assaf and Meerson (2017): WKB for stochastic populations",
                                         "Schwalger, Deger and Gerstner (2017): finite-size equations from spiking neurons"])
        self.recap(["$N$ two-state neurons: an exact master equation; its mean field limit is Wilson–Cowan",
                    "Variance $\\propto 1/N$: $\\sigma^2 = G/(2|F'|N)$ (linear noise approximation)",
                    "Curved flow and fluctuations together shift the mean by $O(1/N)$",
                    "Bistable states become metastable: switching time $\\sim e^{N\\Delta\\Phi}$ (Kramers)"])

    def model(self):
        self.steps("A population of $N$ stochastic neurons", [
            (r"n \to n+1 \;\text{ at rate } (N-n)\,f(wn/N + I)", "a quiescent neuron switches on (Ohira and Cowan, 1993)"),
            (r"n \to n-1 \;\text{ at rate } n", "an active neuron switches off"),
            (r"\dot a = -a + (1 - a)\,f(wa + I)", "large $N$: (up $-$ down)$/N$, the Wilson–Cowan equation"),
        ], eq_size=36)

    def lna(self):
        self.steps("Why the variance is $G/(2|F'|N)$", [
            (r"\dot a = F(a) + \sqrt{G(a)/N}\;\xi(t)", "van Kampen expansion: drift = difference, noise = sum of rates"),
            (r"x = a - a^*:\quad \dot x = F'(a^*)\,x + \sqrt{G/N}\,\xi", "linearise near the steady state"),
            (r"\sigma^2 = \frac{G(a^*)}{2\,|F'(a^*)|\,N}", "restoring force against noise: a steeper flow, a tighter cloud"),
        ], eq_size=36)

    def wells(self):
        d = data("ch15_switch")
        a, Phi, r = d["a"], d["Phi"], d["roots"]
        h = heading("Finite size can change the behaviour: hopping between wells")
        ax = plane((0, 0.6, 0.3), (0, 0.08, 0.04), width=5.2, height=3.8, at=pt(-3.6, -0.3), xlabel="a", ylabel="\\Phi")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        self.play(m.Create(curve(ax, np.column_stack([a, Phi])[::10], color=TEAL, width=4)), run_time=1.2)
        tq = prose("$p(a) \\propto e^{-N\\Phi(a)}$", font_size=28).next_to(ax, m.UP, buff=0.1)
        self.play(m.FadeIn(tq))
        ball = m.ValueTracker(0)
        traj = d["a80"]
        bd = m.always_redraw(lambda: m.Dot(ax.c2p(traj[int(ball.get_value())], np.interp(traj[int(ball.get_value())], a, Phi)) + np.array([0, 0.12, 0]),
                                           radius=0.11, color=MAGENTA))
        ax2 = plane((0, 400, 100), (0, 0.6, 0.3), width=5.4, height=3.8, at=pt(3.4, -0.3), xlabel="t", ylabel="a")
        tr = m.always_redraw(lambda: curve(ax2, np.column_stack([d["t80"], traj])[: max(2, int(ball.get_value()))], color=MAGENTA, width=1.5))
        self.play(m.Create(ax2))
        self.add(bd, tr)
        self.play(ball.animate.set_value(len(traj) - 1), run_time=9, rate_func=m.linear)
        t = prose("80 neurons (XPPAUT, Langevin): noise carries the state over the ridge.\nMean field says it stays forever; the waiting time grows like $e^{N\\Delta\\Phi}$ (Kramers, 1940).", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("switching")
        self.clear()

    def add_quasi3d(self):
        """Item 8: the quasi-potential stretched along time with the N = 40 Langevin path (Blender still)."""
        h = heading("The noisy path on the quasi-potential $\\Phi(a)$")
        im = m.ImageMobject(str(DATA / "blender" / "ch15_quasi3d_dark.png"))
        im.scale_to_fit_height(6.0).move_to(pt(0, -0.45))
        self.play(m.FadeIn(h), m.FadeIn(im), run_time=1.0)
        c = prose("the $N = 40$ trace rattles in the low well, now and then climbs the ridge, stays a while in the high well and falls back", font_size=22, color=MUTED).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(c))
        self.wait(HOLD)
        self.next_slide("quasi-potential surface")
        self.clear()
