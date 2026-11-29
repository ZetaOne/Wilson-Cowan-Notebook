"""Deck for Chapter 17: What Cortex Does at Rest and When Driven."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck17(GeoDeck):
    chapter = "Chapter 17"
    title = "What Cortex Does at Rest and When Driven"
    subtitle = "EEG spectra, avalanches, travelling waves and correlations"

    def construct(self):
        self.title_card()
        self.bullets("Why a statistical description", [
            "About 50 billion cortical neurons, 80% excitatory, 20% inhibitory",
            "About 7000 synaptic terminals each, effective input from about 80 neighbours",
            "Even as binary switches: about $10^{1.5 \\times 10^{10}}$ configurations",
            "Random connections and random activity: statistics is unavoidable",
        ], font_size=27)
        self.lorentzian()
        self.show_figure("ch17_spectrum", "Resting activity: a rhythm on a Lorentzian",
                         "Synthetic signal (XPPAUT): slow noise plus a noise-driven 10 Hz damped oscillator; spectrum $a/(b + f^2)$ plus an alpha peak.")
        self.show_figure("ch17_avalanches", "Avalanches: frames bounded by blank frames",
                         "Synthetic $8 \\times 8$ array driven by a critical branching process; sizes follow $s^{-3/2}$ until the array cuts them off.")
        self.stimuli()
        self.recap(["Resting activity: mostly random (Lorentzian spectrum), with rhythms such as alpha",
                    "Isolated cortex: avalanches with sizes distributed as $n^{-3/2}$",
                    "Weak stimuli: travelling waves (25–30 cm/s) decaying over about 3 mm",
                    "Strong stimuli: localised responses and shorter correlations: inhibition"])

    def lorentzian(self):
        h = heading("Where a Lorentzian comes from: noise through a low-pass filter")
        ax = plane((0, 2, 1), (-4, 0.5, 1), width=6.4, height=4.2, at=pt(-2.6, -0.5), xlabel="\\log_{10} f", ylabel="\\log_{10} S")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        tau = m.ValueTracker(0.05)
        lf = np.linspace(0, 2, 200)
        cv = m.always_redraw(lambda: curve(ax, np.c_[lf, np.log10(1 / (1 + (2 * np.pi * 10 ** lf * tau.get_value()) ** 2))], color=MAGENTA, width=4))
        lab = m.always_redraw(lambda: prose(f"$\\tau = {1000 * tau.get_value():.0f}$ ms", font_size=30).move_to(pt(3.8, 1.8)))
        self.add(cv, lab)
        eq = tex(r"\tau\dot x = -x + \text{noise} \;\Rightarrow\; S(f) \propto \frac{1}{1 + (2\pi f\tau)^2} = \frac{a}{b + f^2}", font_size=30).move_to(pt(3.7, 0.7))
        if eq.width > 5.0:
            eq.scale_to_fit_width(5.0)
        self.play(m.FadeIn(eq))
        why = prose("flat below $f \\approx 1/2\\pi\\tau$,\nfalling as $f^{-2}$ above it:\nindependent fluctuations relaxing\nto a stable state (Brownian motion)", font_size=24, color=YELLOW).move_to(pt(3.8, -1.2))
        self.play(m.FadeIn(why))
        self.next_slide("lorentzian")
        self.play(tau.animate.set_value(0.005), run_time=3)
        self.wait(HOLD)
        self.next_slide("corner moves")
        self.clear()

    def stimuli(self):
        h = heading("Driven activity: weak and strong stimuli differ")
        self.play(m.FadeIn(h), run_time=0.6)
        ax1 = plane((0, 4, 1), (0, 1, 0.5), width=4.4, height=3.4, at=pt(-3.6, -0.2), xlabel="d", ylabel="\\mathrm{amplitude}")
        ax2 = plane((0, 4, 1), (0, 16, 8), width=4.4, height=3.4, at=pt(3.0, -0.2), xlabel="d", ylabel="t_{\\mathrm{peak}}\\ (\\mathrm{ms})")
        self.play(m.Create(ax1), m.Create(ax2))
        d = np.linspace(0, 4, 100)
        self.play(m.Create(curve(ax1, np.c_[d, np.exp(-d / 3)], color=TEAL, width=4)), m.Create(curve(ax2, np.c_[d, d / 0.275], color=TEAL, width=4)))
        l1 = prose("weak: decays over $\\lambda \\approx 3$ mm", font_size=22, color=TEAL).next_to(ax1, m.UP, buff=0.1)
        l2 = prose("weak: travels at about 25–30 cm/s", font_size=22, color=TEAL).next_to(ax2, m.UP, buff=0.1)
        self.play(m.FadeIn(l1), m.FadeIn(l2))
        self.next_slide("weak")
        self.play(m.Create(curve(ax1, np.c_[d, np.exp(-d / 0.4)], color=MAGENTA, width=4)))
        msg = prose("strong stimuli stay local (magenta) and decorrelate the network: something recruited only by strong input, inhibition.\nSchematic of the values reported by Nauhaus et al. (2009).", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("strong")
        self.clear()
