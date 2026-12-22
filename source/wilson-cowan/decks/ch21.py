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
        self.add_standing()
        self.waves()
        self.show_figure("ch21_waves", "Weak pulse: a travelling, decaying wave. Strong pulse: local",
                         "1-D Wilson–Cowan field with delays and a high inhibitory threshold: decay length about 1 mm, speed about 0.22 m/s (recorded: about 3 mm, 0.25–0.3 m/s).")
        self.add_wavepde()
        self.corr_steps()
        self.xi()
        self.show_figure("ch21_correlations", "Correlations reach further near marginal stability",
                         "Noisy linear field: simulation and theory for $G = 0.95$ (rest) and $G = 0.6$ (driven).")
        self.add_corr2d()
        self.bullets("Limits", [
            "Qualitative: no parameter fitted; the model wave decays over a third of the measured length",
            "The high inhibitory threshold is assumed; one population stands for many interneuron classes",
            "Linear correlation theory fails near $G = 1$, where directed percolation takes over",
            "Volume conduction closes only a small part of the 1 mm against 3 mm gap"])
        self.bullets("Further reading", [
            "Nunez and Srinivasan (2006): standing waves of a closed cortex",
            "Robinson, Rennie and Wright (1997): the damped-wave neural field",
            "Sato, Nauhaus and Carandini (2012): travelling waves in visual cortex",
            "Muller et al. (2018): mechanisms and roles of travelling waves",
            "Pang et al. (2023): geometric modes in human fMRI"])
        self.recap(["Rest: quasi-cycles and bursts from noise around a weakly stable, balanced state",
                    "Delayed excitation below the inhibitory threshold: travelling decaying waves",
                    "Strong input crosses the high inhibitory threshold: localised responses",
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
        msg = prose("weak: excitation travels outwards through delayed connections and fades with distance (as in Nauhaus et al., 2009).\nStrong: the centre crosses the inhibitory threshold; inhibition stops the spread", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("waves")
        self.clear()

    def corr_steps(self):
        self.steps("Why stimuli shorten correlations", [
            (r"\tau\partial_t u = -u + G(K * u) + \text{noise}", "linearised noisy field, effective gain $G$"),
            (r"\text{mode } k: \ \text{rate } \frac{1 - G\hat K(k)}{\tau}, \quad \hat K = \frac{1}{1 + s^2k^2}", "each Fourier mode relaxes on its own"),
            (r"S(k) \propto \frac{1}{1 - G\hat K(k)} = 1 + \frac{G}{1 - G + s^2k^2}", "noise over restoring force"),
            (r"C(d) \propto e^{-|d|/\xi}, \quad \xi = \frac{s}{\sqrt{1 - G}}", "inverse Fourier transform (in one dimension)"),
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

    def add_wavepde(self):
        self.steps("Conduction delays make the field a damped medium", [
            (r"\psi(x,t) = \int \frac{e^{-|x-y|/s}}{2s}\,E\Big(y,\,t - \frac{|x-y|}{v}\Big)\,dy",
             "the delayed input of (21.3)"),
            (r"\frac{e^{-|z|/s}}{2s}\,e^{-p|z|/v} = \frac{e^{-|z|(1 + p/\gamma)/s}}{2s},\quad \gamma = \frac{v}{s}",
             "Laplace in $t$: a delay is a factor $e^{-p|z|/v}$"),
            (r"\hat\psi = \frac{1 + p/\gamma}{(1 + p/\gamma)^2 + s^2k^2}\,\hat E",
             "Fourier in $x$: $e^{-a|z|} \\to 2a/(a^2 + k^2)$"),
            (r"\psi_{tt} + 2\gamma\psi_t + \gamma^2\psi - v^2\nabla^2\psi = \gamma(\gamma + \partial_t)E",
             "multiply out: a damped (telegraph) wave, speed $v$, exact in 1-D"),
        ], eq_size=34)
        self.show_figure("ch21_wavecheck", "The delay integral is a damped wave: an exact check",
                         "Explicit delay sums (stoch_lib, lines) against the wave PDE (dots): difference 0.15% of the peak, halving with the time step.")

    def add_corr2d(self):
        self.show_figure("ch21_corr2d", "On a sheet correlations fall as $K_0(d/\\xi)$",
                         "Same correlation length $\\xi = s/\\sqrt{1 - G}$; the extra factor $d^{-1/2}$ makes short-range exponential fits too short, about half.")

    def add_standing(self):
        """Item 11: a closed cortex with finite conduction speed rings at a ladder of frequencies."""
        h = heading("A closed cortex rings like a bell: frequencies $\\omega_\\ell$")
        ax = plane((0, 10, 2), (0, 12, 4), width=7.0, height=4.4, at=pt(-2.4, -0.5), xlabel="\\ell", ylabel="\\omega_\\ell R/v")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        eq = tex(r"\omega_\ell = \frac{v}{s}\sqrt{\frac{s^2\ell(\ell+1)}{R^2} - \frac{G^2}{4}}", font_size=36).move_to(pt(4.2, 2.0))
        G = 0.8
        sig = m.ValueTracker(1.0)
        ls = np.arange(1, 11)

        def marks():
            sg = sig.get_value()
            g = m.VGroup()
            for l in ls:
                x = sg ** 2 * l * (l + 1) - G ** 2 / 4
                if x > 0:
                    g.add(dot(ax, (l, min(np.sqrt(x) / sg, 12)), color=MAGENTA, r=0.09))
                else:
                    g.add(m.Cross(scale_factor=0.12, stroke_color=BLUE, stroke_width=4).move_to(ax.c2p(l, 0)))
            return g
        guide = curve(ax, np.column_stack([np.linspace(1, 10, 50), np.sqrt(np.linspace(1, 10, 50) * (np.linspace(1, 10, 50) + 1))]), color=MUTED, width=2)
        mk = m.always_redraw(marks)
        lab = m.always_redraw(lambda: prose(f"reach of connections $s/R = {sig.get_value():.2f}$", font_size=26).move_to(pt(4.2, 0.6)))
        self.play(m.Write(eq), m.Create(guide), run_time=1.2)
        self.add(mk, lab)
        note = prose("long fibres ($s \\sim R$): $\\omega_\\ell \\approx v\\sqrt{\\ell(\\ell+1)}/R$,\nset by speed and size, not by neurons", font_size=22, color=YELLOW, width=5.4).move_to(pt(4.2, -0.6))
        self.play(m.FadeIn(note))
        self.next_slide("long fibres")
        self.play(sig.animate.set_value(0.05), run_time=5, rate_func=m.smooth)
        note2 = prose("local connections ($s \\ll R$): the low modes\nare overdamped (crosses): no global ringing", font_size=22, color=YELLOW, width=5.4).move_to(pt(4.2, -1.8))
        self.play(m.FadeIn(note2))
        self.wait(HOLD)
        self.next_slide("short fibres")
        self.clear()
        self.show_figure("ch21_standing", "Standing waves on a sphere: theory and an FEM check",
                         "Nunez's global alternative beside the local quasi-cycle, not instead of it: telling them apart needs spatial data.")


def interpolate_col(gv):
    return m.interpolate_color(MAGENTA, TEAL, float(np.clip((gv - 0.6) / 0.35, 0, 1)))
