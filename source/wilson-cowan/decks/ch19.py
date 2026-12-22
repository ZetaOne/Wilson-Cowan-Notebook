"""Deck for Chapter 19: The System-Size Expansion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck19(GeoDeck):
    chapter = "Chapter 19"
    title = "The System-Size Expansion"
    subtitle = "Linear noise, balanced amplification and the Bogdanov–Takens point"

    def construct(self):
        self.title_card()
        self.vk_steps()
        self.show_figure("ch19_lna", "Linear noise: variance $B/(2|A|N)$, Gaussian",
                         "Gillespie: $N\\,\\mathrm{Var}(n/N) = 0.203$ for every $N$, as van Kampen predicts; the histogram is Gaussian.")
        self.balanced()
        self.add_fpcloud()
        self.sigma_delta_steps()
        self.amplifier()
        self.show_figure("ch19_bursts", "Noise becomes bursts",
                         "$w_E + w_I = 13.8$: activity mostly near zero with brief bursts; avalanche slope $-1.46$ (Benayoun et al. report about $-1.6$).")
        self.bullets("Limits", [
            "(19.3) diverges as $A \\to 0$: the expansion fails at bifurcations (Chapter 20)",
            "Linear noise fails from $w_E + w_I = 1.8$ for $N = 800 + 800$",
            "Diffusion approximation strains near the silent edge (Doering et al., 2005)",
            "A log–log straight line is weak evidence (Clauset, Shalizi and Newman, 2009)"])
        self.bullets("Further reading", [
            "Bressloff (2010): system-size expansion for stochastic neural fields",
            "Wallace et al. (2011): noise-driven quasi-cycles in the E–I model",
            "Ganguli, Huh and Sompolinsky (2008): memory from hidden feedforward structure",
            "Hennequin, Vogels and Gerstner (2012): non-normal amplification in balanced networks",
            "Dahmen et al. (2019): a different critical point, broad covariances"])
        self.recap(["$n = Na + \\sqrt N\\xi$: $a$ obeys Wilson–Cowan, $\\xi$ a linear Langevin equation",
                    "Linear noise variance $B/(2|A|N)$: noise strength over restoring force",
                    "Balanced E–I network (Benayoun et al., 2010): sum and difference are feedforward; $w_{\\mathrm{ff}}$ amplifies",
                    "Large $w_{\\mathrm{ff}}$, small eigenvalues: near Bogdanov–Takens; noise becomes power-law bursts"])

    def vk_steps(self):
        self.steps("Van Kampen: mean plus scaled noise", [
            (r"n = N a(t) + \sqrt{N}\xi(t)", "deterministic part $\\propto N$, random part $\\propto \\sqrt N$"),
            (r"O(N^{1/2}): \quad \dot a = F(a) = -\alpha a + (1 - a)f(wa + h)", "the mean field"),
            (r"O(N^{0}): \quad \dot\xi = A\xi + \sqrt{B}\eta(t)", "$A = F'(a)$: restoring force; $B$: jumps per neuron, up plus down"),
            (r"\mathrm{Var}\Big(\frac{n}{N}\Big) = \frac{1}{N}\frac{B}{2|A|}", "an Ornstein–Uhlenbeck process; fails where $A \\to 0$"),
        ], eq_size=34)

    def balanced(self):
        d = data("ch19_balanced")
        h = heading("Raise $w_E + w_I$ at fixed $w_E - w_I$: same fixed point, bigger cloud")
        axs = [plane((0, 1, 0.5), (0, 1, 0.5), width=3.2, height=3.2, at=pt(-4.5 + 4.4 * j, -0.5), xlabel="E", ylabel="I") for j in range(3)]
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=0.8)
        for ax, tot, col in zip(axs, ["0.8", "1.8", "13.8"], [BLUE, TEAL, MAGENTA]):
            lab = prose(f"$w_E + w_I = {tot}$", font_size=24, color=col).next_to(ax, m.UP, buff=0.05)
            self.play(m.FadeIn(lab), run_time=0.3)
            X = np.c_[d[f"E{tot}"], d[f"I{tot}"]][50:]
            self.trace(ax, X, color=col, run_time=2.5, width=1.5, r=0.04)
            self.add(m.Dot(ax.c2p(0.503, 0.503), radius=0.09, color=YELLOW))
        msg = prose("Benayoun et al. (2010), 800 + 800 neurons (Gillespie). On the diagonal $E = I$ the input is $w_0E + h$, whatever $w_E + w_I$: the fixed point (yellow) never moves", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("balanced")
        self.clear()

    def sigma_delta_steps(self):
        self.steps("Sum and difference: a feedforward structure", [
            (r"\Sigma = \tfrac{1}{2}(E + I), \quad \Delta = \tfrac{1}{2}(E - I)", "Murphy and Miller (2009), adopted by Benayoun et al."),
            (r"s = w_0\Sigma + (w_E + w_I)\Delta + h", "the input; $w_0 = w_E - w_I = 0.2$ fixed"),
            (r"\frac{d}{dt}\begin{pmatrix}\delta\Sigma\\ \Delta\end{pmatrix} = \begin{pmatrix}-\lambda_1 & w_{\mathrm{ff}}\\ 0 & -\lambda_2\end{pmatrix}\begin{pmatrix}\delta\Sigma\\ \Delta\end{pmatrix}", "triangular: $\\Delta$ drives $\\Sigma$, not back"),
            (r"\lambda_1 = 0.10, \ \lambda_2 = 0.20, \quad w_{\mathrm{ff}} \propto w_E + w_I", "eigenvalues fixed, feedforward gain grows"),
            (r"\approx w_{\mathrm{ff}}\begin{pmatrix}0 & 1\\ 0 & 0\end{pmatrix}", "the linear part of the Bogdanov–Takens normal form"),
        ], eq_size=32)

    def amplifier(self):
        d = data("ch19_amplification")
        t = d["t"]
        h = heading("Balanced amplification: a small difference, a large common response")
        ax = plane((0, 60, 20), (0, 0.2, 0.1), width=7.4, height=4.0, at=pt(-1.8, -0.7), xlabel="t\\ (\\mathrm{ms})", ylabel="\\Sigma(t)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        kick = curve(ax, np.c_[t, 0.01 * np.exp(-float(d["l2"]) * t)], color=MUTED, width=3)
        self.play(m.Create(kick))
        self.add(prose("grey: the kick $\\Delta(t)$", font_size=22, color=MUTED).move_to(pt(4.8, 2.1)))
        for key, col, lab in [("S0.8", BLUE, "0.8"), ("S1.8", TEAL, "1.8"), ("S13.8", MAGENTA, "13.8")]:
            self.play(m.Create(curve(ax, np.c_[t, d[key]], color=col, width=4)), run_time=1.2)
            self.add(prose(f"$w_E + w_I = {lab}$", font_size=22, color=col).move_to(pt(4.8, 1.6 - 0.5 * ["0.8", "1.8", "13.8"].index(lab))))
            self.next_slide(lab)
        why = prose("same decay rates in all three;\nthe peak grows with $w_{\\mathrm{ff}}$\n(non-normal amplification).\nThe noise of 1600 switching\nneurons is amplified the same way", font_size=24, color=YELLOW, width=4.2).move_to(pt(4.8, -1.4))
        self.play(m.FadeIn(why))
        self.wait(HOLD)
        self.next_slide("amplifier")
        self.clear()

    def add_fpcloud(self):
        d = data("ch19_fpcloud")
        h = heading("The whole cloud: the stationary Fokker–Planck density")
        self.play(m.FadeIn(h), run_time=0.6)
        ims = []
        for j, (tot, col) in enumerate([("0.8", BLUE), ("1.8", TEAL), ("13.8", MAGENTA)]):
            L = np.log10(np.maximum(d[f"grid{tot}"], 1e-30))
            im = image_from_array(np.clip(L, -1, 4.5), cmap="viridis", vmin=-1, vmax=4.5, height=3.4)
            im.move_to(pt(-4.4 + 4.4 * j, -0.2))
            lab = prose(f"$w_E + w_I = {tot}$", font_size=24, color=col).next_to(im, m.UP, buff=0.1)
            self.play(m.FadeIn(im), m.FadeIn(lab), run_time=0.8)
            ims.append(im)
            self.next_slide(f"cloud {tot}")
        msg = prose("$\\mathrm{Var}\\,\\Sigma/\\mathrm{Var}\\,\\Delta$ = 8, 228, 1010 (Gillespie 8, 220, 1099): the ellipse is sheared along the diagonal, not inflated", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("fpcloud")
        self.clear()
        self.show_figure("ch19_fpcloud", "Fokker–Planck against Gillespie and the Lyapunov Gaussian",
                         "FEM and Gillespie agree; the linear-noise Gaussian fails from $w_E + w_I = 1.8$ on.")
