"""Deck for Chapter 18: A Markov Wilson–Cowan Model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403

PAR = dict(w=8.0, h=0.42, alpha=1.0, beta=3.0, a=1.5, th=4.0)
f = lambda s: PAR["beta"] / (1 + np.exp(-PAR["a"] * (s - PAR["th"])))
FP = [0.0167, 0.2966, 0.7447]


class Deck18(GeoDeck):
    chapter = "Chapter 18"
    title = "A Markov Wilson–Cowan Model"
    subtitle = "Two-state neurons, the master equation and its mean field"

    def construct(self):
        self.title_card()
        self.two_state()
        self.master_steps()
        self.paths()
        self.crossing()
        self.show_figure("ch18_stationary", "The exact stationary distribution",
                         "Peaks at the stable states, a trough at the threshold; $-\\ln P_n/N$ settles to a quasi-potential $\\Phi$ with two valleys.")
        self.show_figure("ch18_switching", "Finite networks switch",
                         "$N = 20$: occasional switches; the mean escape time grows exponentially with $N$, as in Kramers (1940) (exact formula and Gillespie).")
        self.bullets("Limits", [
            "All-to-all coupling removes space (relaxed in Chapter 20)",
            "Diffusion approximation: barrier heights wrong, times off by a factor exponential in $N$",
            "E–I chain: no detailed balance, so no product formula",
            "How to choose $\\alpha$ and $f$ for real neurons, with adaptation, is open"])
        self.bullets("Further reading", [
            "Ohira and Cowan (1993): the first neural master equation",
            "El Boustani and Destexhe (2009): a master equation for irregular networks",
            "Soula and Chow (2007): a solvable Markov network beyond mean field",
            "Schwalger, Deger and Gerstner (2017): finite-size equations from spiking neurons",
            "Bressloff (2010): WKB quasi-potentials and escape in more dimensions"])
        self.recap(["Two-state neurons: active $\\to$ quiescent at rate $\\alpha$, quiescent $\\to$ active at rate $f(s)$",
                    "The master equation is exact; the Gillespie algorithm samples it without error",
                    "Its mean, with the mean-field closure, is the Wilson–Cowan equation (exact as $N \\to \\infty$, Kurtz)",
                    "Stationary distribution $\\approx e^{-N\\Phi}$; switching times grow like $e^{N\\Delta\\Phi}$"])

    def two_state(self):
        h = heading("Each neuron is a switch with two states")
        q = m.RoundedRectangle(width=2.6, height=1.4, corner_radius=0.2, fill_color=m.GREY_D, fill_opacity=0.6, stroke_width=0).move_to(pt(-3, 0.6))
        a = m.RoundedRectangle(width=2.6, height=1.4, corner_radius=0.2, fill_color=MAGENTA, fill_opacity=0.5, stroke_width=0).move_to(pt(3, 0.6))
        tq = prose("quiescent", font_size=30).move_to(q); ta = prose("active", font_size=30).move_to(a)
        up = m.CurvedArrow(pt(-1.6, 1.1), pt(1.6, 1.1), angle=-0.6, color=INK)
        dn = m.CurvedArrow(pt(1.6, 0.1), pt(-1.6, 0.1), angle=-0.6, color=INK)
        lu = tex(r"f(s), \quad s = w\frac{n}{N} + h", font_size=34).next_to(up, m.UP, buff=0.15)
        ld = tex(r"\alpha", font_size=40).next_to(dn, m.DOWN, buff=0.15)
        self.play(m.FadeIn(h), m.FadeIn(q), m.FadeIn(a), m.FadeIn(tq), m.FadeIn(ta), run_time=0.8)
        self.play(m.Create(up), m.FadeIn(lu)); self.play(m.Create(dn), m.FadeIn(ld))
        txt = prose("all-to-all coupling: every quiescent neuron sees the same input,\nso the whole network is described by one integer, $n$ = number active.\nIt jumps $n \\to n + 1$ at rate $(N - n)f(s)$ and $n \\to n - 1$ at rate $\\alpha n$", font_size=24, color=YELLOW).move_to(pt(0, -2.3))
        self.play(m.FadeIn(txt))
        self.wait(HOLD)
        self.next_slide("two states")
        self.clear()

    def master_steps(self):
        self.steps("The master equation and its mean", [
            (r"\frac{dP_n}{dt} = \alpha\big[(n+1)P_{n+1} - nP_n\big] + (N-n+1)f_{n-1}P_{n-1} - (N-n)f_nP_n", "in minus out, for each jump (Ohira and Cowan, 1993)"),
            (r"\frac{d\langle n\rangle}{dt} = -\alpha\langle n\rangle + \big\langle (N - n)f(s(n))\big\rangle", "multiply by $n$ and sum: the sums telescope"),
            (r"\langle (N-n)f(s(n))\rangle \approx (N - \langle n\rangle)f(s(\langle n\rangle))", "mean-field closure: error of order $1/N$ near a stable state"),
            (r"\frac{da}{dt} = -\alpha a + (1 - a)f(wa + h), \quad a = \frac{\langle n\rangle}{N}", "the Wilson–Cowan equation, with refractory factor $1 - a$"),
        ], eq_size=32)

    def paths(self):
        d = data("ch18_markov")
        h = heading("Gillespie paths against the mean field")
        axs = [plane((0, 12, 4), (0, 0.9, 0.3), width=5.4, height=3.8, at=pt(-3.4 + 6.8 * j, -0.5), xlabel="t", ylabel="n/N") for j in range(2)]
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=0.8)
        t = np.arange(121) * 0.1
        labs = [prose("$N = 50$", font_size=26, color=ORANGE).next_to(axs[0], m.UP, buff=0.05), prose("$N = 2000$", font_size=26, color=BLUE).next_to(axs[1], m.UP, buff=0.05)]
        self.play(*[m.FadeIn(l) for l in labs])
        for ax in axs:
            for y in FP:
                self.add(m.DashedLine(ax.c2p(0, y), ax.c2p(12, y), color=MUTED, stroke_width=1.5))
        k = m.ValueTracker(2)
        keys = ["0.2", "0.27", "0.33", "0.45"]
        cv = m.always_redraw(lambda: m.VGroup(*[curve(axs[j], np.c_[t, d[f"N{N}_{kk}"]][: max(2, int(k.get_value()))], color=c, width=2)
                                               for j, (N, c) in enumerate([(50, ORANGE), (2000, BLUE)]) for kk in keys]))
        self.add(cv)
        self.play(k.animate.set_value(121), run_time=6, rate_func=m.linear)
        msg = prose("dashed: the three fixed points. $N = 2000$ hugs the mean field; $N = 50$ fluctuates and can even cross the threshold", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("paths")
        self.clear()

    def crossing(self):
        h = heading("Fixed points: where gain meets loss")
        ax = plane((0, 1, 0.5), (0, 1.1, 0.5), width=5.6, height=4.6, at=pt(-2.8, -0.4), xlabel="a", ylabel="\\mathrm{rate}")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        aa = np.linspace(0, 1, 300)
        self.play(m.Create(curve(ax, np.c_[aa, aa], color=INK, width=3)), m.Create(curve(ax, np.c_[aa, (1 - aa) * f(PAR["w"] * aa + PAR["h"])], color=TEAL, width=4)))
        dots = m.VGroup(*[m.Dot(ax.c2p(x, x), radius=0.11, color=YELLOW if st else m.BLACK, stroke_color=YELLOW, stroke_width=3) for x, st in zip(FP, [True, False, True])])
        self.play(m.FadeIn(dots))
        txt = prose("loss $\\alpha a$ (white line)\ngain $(1 - a)f(wa + h)$ (teal)\n\nthree crossings: low and high\nstable states, a threshold between.\nThe master equation says how\noften noise carries the network\nfrom one valley to the other", font_size=24, color=YELLOW).move_to(pt(3.6, -0.2))
        self.play(m.FadeIn(txt))
        self.wait(HOLD)
        self.next_slide("crossing")
        self.clear()
