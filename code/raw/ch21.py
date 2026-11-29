"""Deck for Chapter 21: Modelling the Data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck21(GeoDeck):
    chapter = "Chapter 21"
    title = "Modelling the Data"
    subtitle = "Random bursts, pair correlations, and weak versus strong stimuli"

    def construct(self):
        self.title_card()
        self.waves()
        self.show_figure("ch21_waves", "Weak pulse: a travelling, decaying wave. Strong pulse: local",
                         "1-D Wilson–Cowan field with delays and a high inhibitory threshold: decay length about 1 mm, speed about 0.22 m/s.")
        self.corr_steps()
        self.xi()
        self.show_figure("ch21_correlations", "Correlations reach further near marginal stability",
                         "Noisy linear field: simulation and theory for $G = 0.95$ (rest) and $G = 0.6$ (driven).")
        self.recap(["Resting spectra and avalanches: intrinsic noise around a weakly stable, balanced state",
                    "Delayed excitation below the inhibitory threshold: travelling decaying waves",
                    "Strong input recruits inhibition: localised responses",
                    "Correlation length $s/\\sqrt{1 - G}$: long at rest, shorter when inhibition lowers the gain"])

    def waves(self):
        d = data("ch21_waves")
        x = d["x"][::2]
        h = heading("Activity spreading from a brief pulse")
        ax = plane((-4, 4, 2), (0, 0.15, 0.05), width=9.0, height=4.0, at=pt(0, -0.2), xlabel="x\\ (\\mathrm{mm})", ylabel="E")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        k = m.ValueTracker(0)
        sel = np.abs(x) <= 4
        cw = m.always_redraw(lambda: curve(ax, np.c_[x[sel], np.minimum(d["E3"][int(k.get_value())][sel], 0.15)], color=TEAL, width=4))
        cs = m.always_redraw(lambda: curve(ax, np.c_[x[sel], np.minimum(d["E15"][int(k.get_value())][sel], 0.15)], color=MAGENTA, width=4))
        tl = m.always_redraw(lambda: prose(f"$t = {0.2 * int(k.get_value()):.1f}$ ms", font_size=28).move_to(pt(-3.6, 2.5)))
        leg = prose("teal: weak pulse, magenta: strong (cut at 0.15)", font_size=20).move_to(pt(3.4, 2.5))
        self.add(cw, cs, tl)
        self.play(m.FadeIn(leg))
        self.next_slide("start")
        self.play(k.animate.set_value(len(d["E3"]) - 1), run_time=8, rate_func=m.linear)
        msg = prose("weak: excitation travels outwards through delayed connections and fades with distance.\nStrong: the centre crosses the inhibitory threshold; inhibition stops the spread", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("waves")
        self.clear()

    def corr_steps(self):
        self.steps("Why stimuli shorten correlations", [
            (r"\tau\partial_t u = -u + G(K * u) + \text{noise}", "linearised noisy field, effective gain $G$"),
            (r"\text{mode } k: \ \text{rate } \frac{1 - G\hat K(k)}{\tau}, \quad \hat K = \frac{1}{1 + s^2k^2}", "each Fourier mode relaxes on its own"),
            (r"S(k) \propto \frac{1}{1 - G\hat K(k)} = 1 + \frac{G}{1 - G + s^2k^2}", "noise over restoring force"),
            (r"C(d) \propto e^{-|d|/\xi}, \quad \xi = \frac{s}{\sqrt{1 - G}}", "inverse Fourier transform"),
        ], eq_size=34)

    def xi(self):
        h = heading("Correlation length against effective gain")
        ax = plane((0, 1, 0.5), (0, 8, 4), width=6.4, height=4.4, at=pt(-2.4, -0.5), xlabel="G", ylabel="\\xi/s")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        G = np.linspace(0, 0.984, 300)
        self.play(m.Create(curve(ax, np.c_[G, 1 / np.sqrt(1 - G)], color=INK, width=4)))
        g = m.ValueTracker(0.95)
        dot = m.always_redraw(lambda: m.Dot(ax.c2p(g.get_value(), 1 / np.sqrt(1 - g.get_value())), radius=0.13, color=interpolate_col(g.get_value())))
        self.add(dot)
        txt = prose("rest: near marginal stability,\n$G$ close to 1, long correlations.\nA stimulus recruits inhibition,\nwhich lowers the effective gain:\nthe dot slides down", font_size=24, color=YELLOW).move_to(pt(3.8, 0.3))
        self.play(m.FadeIn(txt))
        self.next_slide("rest")
        self.play(g.animate.set_value(0.6), run_time=3)
        self.wait(HOLD)
        self.next_slide("driven")
        self.clear()


def interpolate_col(gv):
    return m.interpolate_color(MAGENTA, TEAL, float(np.clip((gv - 0.6) / 0.35, 0, 1)))
