"""Deck for Chapter 20: Criticality and Directed Percolation."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import brentq
import manimgx as m
from deckkit import *  # noqa: F401,F403


def nstar(w):
    return 0.0 if w <= 1 else brentq(lambda n: -n + (1 - n) * np.tanh(w * n), 1e-9, 1.0)


class Deck20(GeoDeck):
    chapter = "Chapter 20"
    title = "Criticality and Directed Percolation"
    subtitle = "Absorbing states, avalanches and the Buice–Cowan field theory"

    def construct(self):
        self.title_card()
        self.transcritical()
        self.show_figure("ch20_absorbing", "The absorbing-state transition",
                         "Mean field and Gillespie agree; at $w = \\alpha$ activity decays as $1/t$; finite networks are eventually absorbed into silence.")
        self.cascade()
        self.show_figure("ch20_avalanches", "Avalanches at the critical point",
                         "$10^6$ neurons, a branching process: $s^{-3/2}$ and $T^{-2}$ at $w = \\alpha$; the mean size diverges as $1/(1 - w/\\alpha)$.")
        self.dp_steps()
        self.bullets("Limits", [
            "Bogdanov–Takens to DP is an analogy: one zero eigenvalue, not two",
            "Mean-field exponents are exact only above four dimensions",
            "Subsampling distorts avalanches; measured classes vary (Fontenele et al., 2019)",
            "Power laws can arise without criticality (Touboul and Destexhe, 2017)"])
        self.bullets("Further reading", [
            "Hinrichsen (2000): absorbing-state transitions, a review",
            "Henkel, Hinrichsen and Lübeck (2008): the textbook account of DP",
            "Muñoz (2018): criticality across living systems",
            "Kinouchi and Copelli (2006): dynamic range is largest at criticality",
            "Wilting and Priesemann (2018): a reverberating, slightly subcritical cortex"])
        self.recap(["With no input the silent state is absorbing; a transcritical bifurcation at $w = \\alpha$",
                    "At criticality: $a \\propto 1/t$, $P(s) \\propto s^{-3/2}$, $P(T) \\propto T^{-2}$",
                    "Directed percolation: noise $\\propto$ activity; Buice and Cowan (2007) derived its action from the master equation",
                    "Resting cortex: weakly stable, slightly subcritical (Priesemann et al., 2014), fluctuation-driven"])

    def transcritical(self):
        h = heading("No input: once silent, always silent")
        ax = plane((0, 0.6, 0.3), (-0.15, 0.15, 0.15), width=6.4, height=4.4, at=pt(-2.6, -0.5), xlabel="a", ylabel="\\dot a")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        w = m.ValueTracker(0.7)
        aa = np.linspace(0, 0.6, 300)
        cv = m.always_redraw(lambda: curve(ax, np.c_[aa, np.clip(-aa + (1 - aa) * np.tanh(w.get_value() * aa), -0.15, 0.15)], color=TEAL, width=4))
        zero = m.Line(ax.c2p(0, 0), ax.c2p(0.6, 0), color=MUTED)

        def fps():
            ww = w.get_value(); g = m.VGroup()
            g.add(m.Dot(ax.c2p(0, 0), radius=0.11, color=YELLOW if ww < 1 else m.BLACK, stroke_color=YELLOW, stroke_width=3))
            if ww > 1:
                g.add(m.Dot(ax.c2p(nstar(ww), 0), radius=0.11, color=YELLOW))
            return g
        fp = m.always_redraw(fps)
        lab = m.always_redraw(lambda: prose(f"$w/\\alpha = {w.get_value():.2f}$", font_size=30).move_to(pt(3.8, 1.8)))
        self.add(zero, cv, fp, lab)
        eq = tex(r"\dot a \approx (w - \alpha)a - wa^2", font_size=36).move_to(pt(3.8, 0.8))
        self.play(m.FadeIn(eq))
        why = prose("each active neuron causes about\n$w/\\alpha$ others before switching off:\na branching ratio. Below 1: activity\ndies; above 1: it survives", font_size=24, color=YELLOW).move_to(pt(3.8, -1.2))
        self.play(m.FadeIn(why))
        self.next_slide("subcritical")
        self.play(w.animate.set_value(1.6), run_time=5, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("supercritical")
        self.clear()

    def cascade(self):
        h = heading("At $w = \\alpha$ an avalanche is a random walk to zero")
        ax = plane((0, 60, 20), (0, 40, 20), width=8.4, height=4.2, at=pt(-1.0, -0.4), xlabel="\\mathrm{events}", ylabel="n")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        rng = np.random.default_rng(4)
        for col in [TEAL, MAGENTA, ORANGE]:
            n = [1]
            while n[-1] > 0 and len(n) < 600:
                n.append(n[-1] + (1 if rng.random() < 0.5 else -1))
            X = np.c_[np.arange(len(n)) * 60 / max(len(n), 60), np.minimum(n, 40)]
            X = np.c_[np.arange(len(n)), np.minimum(n, 40)][:61]
            self.trace(ax, X, color=col, run_time=1.6, width=2.5, r=0.05)
        msg = prose("each event is a switch-on or a switch-off with equal odds; the avalanche ends when the walk first returns to zero.\nFirst-return statistics give $P(s) \\propto s^{-3/2}$ and $P(T) \\propto T^{-2}$", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("random walk")
        self.clear()

    def dp_steps(self):
        self.steps("Directed percolation and the field theory", [
            (r"\text{absorbing state} + \text{scalar order parameter} + \text{local rules}", "Janssen (1981) and Grassberger (1982): the DP class"),
            (r"S = \int \tilde\varphi(\partial_t + \varepsilon - D\nabla^2)\varphi + g\tilde\varphi\varphi^2 - g\tilde\varphi^2\varphi", "Reggeon field theory (Buice and Cowan, 2007)"),
            (r"\varepsilon \propto \alpha - w", "distance from criticality"),
            (r"-g\tilde\varphi^2\varphi", "noise variance $\\propto \\varphi$: it switches off in the silent state"),
        ], eq_size=32)
