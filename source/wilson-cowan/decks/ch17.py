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
            "About 50 billion cortical neurons (direct counts: about 16 billion)",
            "About 7000 synaptic terminals each, effective input from about 80 neighbours",
            "Even as binary switches: about $10^{1.5 \\times 10^{10}}$ configurations",
            "Random connections and activity: statistics is unavoidable (Sholl, 1956)",
        ], font_size=27)
        self.lorentzian()
        self.show_figure("ch17_spectrum", "Resting activity: a rhythm on a Lorentzian",
                         "Synthetic signal (XPPAUT): an Ornstein–Uhlenbeck process plus a noise-driven 10 Hz damped oscillator; a peak on a Lorentzian $a/(b + f^2)$.")
        self.add_volume_conduction()
        self.show_figure("ch17_avalanches", "Avalanches: frames bounded by blank frames",
                         "Synthetic $8 \\times 8$ array, critical branching process; sizes follow $s^{-3/2}$ until the array cuts them off (after Beggs and Plenz, 2003).")
        self.stimuli()
        self.bullets("Open questions", [
            "Aperiodic background: one relaxation time, a mixture, or scale-free?",
            "Power-law avalanches can arise without criticality (Touboul and Destexhe, 2010)",
            "In vivo: slightly subcritical (Priesemann et al., 2014)",
            "How much electrode correlation is coupling, how much volume conduction?"])
        self.bullets("Further reading", [
            "Nunez and Srinivasan (2006): the physics of EEG",
            "Buzsáki, Anastassiou and Koch (2012): sources of extracellular fields",
            "Einevoll et al. (2013): modelling local field potentials",
            "Wilting and Priesemann (2019): criticality, established and disputed",
            "Muller et al. (2018): cortical travelling waves"])
        self.recap(["Rest: a Lorentzian (or power-law) background with rhythms such as alpha",
                    "Electrodes filter: independent sources correlate neighbours; EEG sees only synchrony",
                    "Isolated cortex: avalanches with sizes as $n^{-3/2}$, not proof of criticality",
                    "Weak stimuli: travelling waves; strong: localised, decorrelated; suspect inhibition"])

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
        why = prose("flat below $f \\approx 1/2\\pi\\tau$,\nfalling as $f^{-2}$ above it:\nindependent fluctuations relaxing\nto a stable state (Ornstein–Uhlenbeck)", font_size=24, color=YELLOW).move_to(pt(3.8, -1.2))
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
        msg = prose("strong stimuli stay local (magenta) and decorrelate the network: inhibition, recruited only by strong input.\nSchematic of the values reported by Nauhaus, Busse, Carandini and Ringach (2009).", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("strong")
        self.clear()

    def add_vc_spread(self):
        """1/r spreading from a source, then a dipole: why nearby electrodes share a signal."""
        h = heading("What an electrode records: current spreads through tissue")
        ax = plane((0, 1.5, 0.5), (0, 6, 2), width=6.0, height=4.0, at=pt(-3.0, -0.4),
                   xlabel="r\\ (\\mathrm{mm})", ylabel="\\phi/I\\ (\\mathrm{k}\\Omega)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        d = data("ch17_lfp")
        y = np.linspace(0.05, 1.6, 32)                     # the profile distances used in add01_lfp.py (mm)
        mono = curve(ax, np.c_[y, np.minimum(d["hom_mono_th"] * 1e-3, 6)], color=MUTED, width=4)
        dip = curve(ax, np.c_[y, np.abs(d["slab_dip"]) * 1e-3], color=MAGENTA, width=4)
        e1 = tex(r"\phi = \frac{2I}{4\pi\sigma r}", font_size=36).move_to(pt(3.4, 1.6))
        w1 = prose("one source on the glass:\nthe image doubles it, $1/r$ tail", font_size=22, color=YELLOW).next_to(e1, m.DOWN, buff=0.2)
        self.play(m.Create(mono), m.FadeIn(e1), m.FadeIn(w1))
        self.next_slide("monopole")
        w2 = prose("a dipole (source + sink) in the slice:\nthe two cancel far away, so it falls\nfaster; FEM and images agree to 0.2%", font_size=22, color=MAGENTA).move_to(pt(3.4, -1.3))
        self.play(m.Create(dip), m.FadeIn(w2))
        self.wait(HOLD)
        self.next_slide("dipole")
        self.clear()

    def add_vc_transfer(self):
        """The head as a spatial low-pass filter: H_l / H_1 against l."""
        h = heading("The head is a spatial low-pass filter")
        ax = plane((0, 60, 20), (-6, 0, 2), width=7.0, height=4.4, at=pt(-2.4, -0.4),
                   xlabel="\\ell", ylabel="\\log_{10} H_\\ell/H_1")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        d = data("ch17_eeg")
        l = np.arange(1, 61)
        def c(k, col):
            return curve(ax, np.c_[l, np.maximum(np.log10(d[k][1:61] / d[k][1]), -6)], color=col, width=4)
        cb = c("H_brain", MUTED); cs = c("H_0.0042", TEAL)
        lb = prose("brain surface", font_size=22, color=MUTED).move_to(ax.c2p(45, -2.0))
        self.play(m.Create(cb), m.FadeIn(lb))
        self.next_slide("brain")
        ls = prose("scalp (4 shells)", font_size=22, color=TEAL).move_to(ax.c2p(22, -4.6))
        self.play(m.Create(cs), m.FadeIn(ls))
        why = prose("the skull conducts 80 times worse:\ncurrent spreads sideways under it.\nHalf survives at $\\ell = 3$, a tenth at $\\ell = 6$\n(wavelength about 8 cm).\nPatterns of a few mm never reach the scalp", font_size=22, color=YELLOW).move_to(pt(4.3, 0.2))
        self.play(m.FadeIn(why))
        self.wait(HOLD)
        self.next_slide("transfer")
        self.clear()

    def add_volume_conduction(self):
        self.add_vc_spread()
        self.show_figure("ch17_lfp", "Under a slice: point spread and shared signal",
                         "FEM (P2) against the method of images; independent sources alone correlate neighbouring electrodes (about 0.5 at 200 µm).")
        self.show_figure("ch17_eeg", "A dipole in a four-shell head",
                         "Scalp maps; FEM against the series (0.1% error); the spatial transfer function.")
        self.add_vc_transfer()
        self.show_figure("ch17_headfilter", "Patterns pushed through the head",
                         "The Chapter 21 wave (too small) and Chapter 10 stripes (they cancel) reach the scalp at under 1 per cent of a synchronous 6 cm² patch.")
