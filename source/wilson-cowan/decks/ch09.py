"""Deck for Chapter 9: Neural fields."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck09(GeoDeck):
    chapter = "Chapter 9"
    title = "Neural Fields"
    subtitle = "Wilson and Cowan (1973), Amari (1977): bumps, fronts and waves"

    def construct(self):
        self.title_card()
        self.sum_to_integral()
        self.kernel()
        self.bump_width()
        self.bump()
        self.front()
        self.pulse()
        self.add_sheet()
        self.bullets("Limits", ["Step or steep sigmoid firing rate: existence reduces to an edge condition",
                                "Kernel depends only on distance; real cortex has layers and patchy links",
                                "Rates, not spikes: heterogeneity pins bumps, fluctuations make them wander"])
        self.bullets("Further reading", ["Amari (1977): bumps in fields with lateral inhibition",
                                         "Pinto and Ermentrout (2001): travelling pulses with slow feedback",
                                         "Compte et al. (2000); Wimmer et al. (2014): bump models of working memory",
                                         "Coombes (2005); Bressloff (2012): reviews of neural field theory",
                                         "Muller et al. (2018): travelling waves recorded in cortex"])
        self.recap(["Field: $\\sum_j w_{ij}a_j \\to \\int w(x-y)f(u(y))\\,dy$ (Amari's equation)",
                    "Bumps: local excitation and surround inhibition; width solves $W(a) = \\theta$",
                    "A bump is stable when its edge reaches into inhibition, $w(a) < 0$; its position is a memory",
                    "Fronts: speed $(1 - 2\\theta)/2\\theta$; adaptation makes pulses; on a sheet, spirals"])

    def sum_to_integral(self):
        self.steps("From populations to a sheet", [
            (r"\sum_j w_{ij}\,f(s_j)", "input to population $i$ (Chapter 5)"),
            (r"w_{ij} \to w(x - y)", "place populations on a line; strength depends on distance"),
            (r"\partial_t u = -u + \int w(x-y)\,f\big(u(y,t)\big)\,dy + I", "Amari's equation: the sum becomes an integral"),
        ], eq_size=36)

    def kernel(self):
        d = data("ch09_kernel")
        h = heading("A Mexican hat: excite neighbours, inhibit the surround")
        ax = plane((-8, 8, 4), (-0.5, 1, 0.5), width=9.0, height=4.0, at=pt(-0.6, -0.4), xlabel="x - y", ylabel="w")
        c = curve(ax, np.column_stack([d["x"], d["w"]]), color=TEAL, width=4)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(c), run_time=1.5)
        t = prose("near: excitation (positive)\nfar: inhibition (negative)", font_size=26, color=YELLOW).move_to(pt(4.6, 1.4))
        self.play(m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("kernel")
        self.clear()

    def bump_width(self):
        d = data("ch09_kernel")
        h = heading("A bump of width $a$: the input at its edge is $W(a) = \\int_0^a w$")
        ax = plane((0, 6, 2), (-0.3, 0.6, 0.3), width=7.0, height=4.4, at=pt(-2.2, -0.4), xlabel="a", ylabel="W(a)")
        c = curve(ax, np.column_stack([d["d"], d["Wd"]]), color=TEAL, width=4)
        th = m.DashedLine(ax.c2p(0, 0.3), ax.c2p(6, 0.3), color=ORANGE, stroke_width=3)
        lab = prose("threshold $\\theta = 0.3$", font_size=24, color=ORANGE).next_to(ax.c2p(6, 0.3), m.UP, buff=0.1).shift(m.LEFT * 1.2)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(c), m.Create(th), m.FadeIn(lab), run_time=1.5)
        r1, r2 = d["roots"]
        d1 = m.Dot(ax.c2p(r1, 0.3), radius=0.11, color=m.BLACK, stroke_color=YELLOW, stroke_width=3)
        d2 = m.Dot(ax.c2p(r2, 0.3), radius=0.11, color=YELLOW)
        self.play(m.FadeIn(d1), m.FadeIn(d2))
        t = prose(f"edge exactly at threshold:\ntwo widths, $a = {r1:.2f}$ and $a = {r2:.2f}$", font_size=24).move_to(pt(4.6, 1.6))
        self.play(m.FadeIn(t))
        self.next_slide("two widths")
        t2 = prose("grow the wide bump a little:\n$W$ falls, the edge drops below\nthreshold, the bump shrinks back:\nstable. The narrow one is\nunstable, a threshold for ignition.", font_size=24, color=YELLOW).move_to(pt(4.6, -1.2))
        self.play(m.FadeIn(t2))
        self.wait(HOLD)
        self.next_slide("stability")
        self.clear()

    def bump(self):
        d = data("ch09_bump")
        t, x, U = d["t"], d["x"], d["strong"]
        h = heading("A brief stimulus leaves a bump: a memory of position")
        ax = plane((-8, 8, 4), (-0.6, 1.2, 0.6), width=9.0, height=4.2, at=pt(-0.6, -0.4), xlabel="x", ylabel="u")
        thl = m.DashedLine(ax.c2p(-8, 0.3), ax.c2p(8, 0.3), color=ORANGE, stroke_width=2)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(thl), run_time=1.0)
        k = m.ValueTracker(0)
        sel = (x >= -8) & (x <= 8)
        prof = m.always_redraw(lambda: curve(ax, np.column_stack([x[sel], U[sel, int(k.get_value())]]), color=MAGENTA, width=4))
        stim = m.always_redraw(lambda: curve(ax, np.column_stack([x[sel], np.exp(-x[sel] ** 2)]), color=BLUE, width=2)
                               .set_stroke(opacity=1.0 if t[int(k.get_value())] < 5 else 0.0))
        lab = m.always_redraw(lambda: prose(f"$t = {t[int(k.get_value())]:.1f}$" + ("   stimulus on" if t[int(k.get_value())] < 5 else "   stimulus off"),
                                            font_size=28).move_to(pt(4.2, 2.1)))
        self.add(prof, stim, lab)
        self.play(k.animate.set_value(len(t) - 1), run_time=8, rate_func=m.linear)
        msg = prose("active in the middle, pushed below rest on both sides by the inhibitory surround", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("bump")
        self.clear()

    def front(self):
        d = data("ch09_front")
        t, x, U = d["t"], d["x"], d["u"]
        h = heading("Excitation only: a front of activity invades")
        ax = plane((0, 80, 20), (0, 1.2, 0.6), width=9.0, height=3.6, at=pt(-0.6, 0.4), xlabel="x", ylabel="u")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        k = m.ValueTracker(0)
        prof = m.always_redraw(lambda: curve(ax, np.column_stack([x, U[:, int(k.get_value())]]), color=MAGENTA, width=4))
        self.add(prof)
        self.play(k.animate.set_value(len(t) - 1), run_time=6, rate_func=m.linear)
        e = tex(r"c = \frac{1 - 2\theta}{2\theta}", font_size=48, color=YELLOW).move_to(pt(-3.0, -2.4))
        w = prose("cells ahead of the edge are pushed over threshold\nby the tail of the kernel; at $\\theta = 1/2$ the front stalls.\nXPPAUT speeds match this to three digits.", font_size=22).move_to(pt(2.6, -2.4))
        self.play(m.Write(e), m.FadeIn(w))
        self.wait(HOLD)
        self.next_slide("front")
        self.clear()

    def pulse(self):
        d = data("ch09_pulse")
        t, x, U, V = d["t"], d["x"], d["u"], d["v"]
        h = heading("Add a slow brake (adaptation): the front grows a back")
        ax = plane((0, 100, 25), (-0.6, 1.0, 0.5), width=9.0, height=4.0, at=pt(-0.6, -0.2), xlabel="x", ylabel="")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        k = m.ValueTracker(0)
        pu = m.always_redraw(lambda: curve(ax, np.column_stack([x, U[:, int(k.get_value())]]), color=MAGENTA, width=4))
        pv = m.always_redraw(lambda: curve(ax, np.column_stack([x, V[:, int(k.get_value())]]), color=BLUE, width=3))
        lab = m.VGroup(prose("activity $u$", font_size=26, color=MAGENTA), prose("adaptation $v$", font_size=26, color=BLUE)).arrange(m.RIGHT, buff=0.6).next_to(ax, m.UP, buff=0.05)
        self.add(pu, pv, lab)
        self.play(k.animate.set_value(len(t) - 1), run_time=8, rate_func=m.linear)
        msg = prose("$v$ builds up behind the front and switches the activity off: a travelling pulse", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("pulse")
        self.clear()

    def add_sheet(self):
        self.steps("A planar front on a sheet keeps the 1-D speed", [
            (r"\hat w(k) = \frac{1}{1 + k^2} \ \Longleftrightarrow\ w(r) = \frac{K_0(r)}{2\pi}", "the 2-D Helmholtz kernel"),
            (r"\int_{-\infty}^{\infty} \frac{K_0\big(\sqrt{x^2 + y^2}\big)}{2\pi}\,dy = \tfrac12 e^{-|x|}", "seen from a straight edge: the chapter's kernel"),
            (r"c = \frac{1 - 2\theta}{2\theta}", "so a straight front moves exactly as on the line"),
            (r"W(R) = R\,I_1(R)\,K_0(R) < \tfrac12", "a disc's rim gets less input: curved fronts are slower"),
        ], eq_size=34)
        self.show_figure("ch09_sheetfront", "Straight fronts keep the speed; curved fronts are slower",
                         "A disc must exceed $R_c$ to grow; its edge then accelerates towards $(1 - 2\\theta)/2\\theta$ as $1/R \\to 0$.")
        self.show_figure("ch09_sheetbump", "A round bump: Amari's condition on a sheet",
                         "The rim of a disc sits at threshold at $R = 0.42$ (unstable) and $R = 2.11$ (stable); the simulated bump has the stable radius.")
        d = data("ch09_sheetwaves")
        h = heading("Adding the slow brake: target waves and a spiral")
        self.play(m.FadeIn(h), run_time=0.6)
        A, B, ta, tb = d["target"], d["spiral"], d["t_target"], d["t_spiral"]
        k = m.ValueTracker(0)
        na, nb = len(ta), len(tb)

        def frame(F, nF, at):
            return lambda: image_from_array(F[min(nF - 1, int(k.get_value() * (nF - 1)))].T, cmap="magma",
                                            vmin=-0.1, vmax=1.0, height=4.8).move_to(at)
        ia = m.always_redraw(frame(A, na, pt(-3.3, -0.5)))
        ib = m.always_redraw(frame(B, nb, pt(3.3, -0.5)))
        la = prose("a pacemaker: target waves", font_size=26, color=TEAL).move_to(pt(-3.3, 2.35))
        lb = prose("a broken pulse curls into a spiral", font_size=26, color=MAGENTA).move_to(pt(3.3, 2.35))
        self.add(ia, ib)
        self.play(m.FadeIn(la), m.FadeIn(lb))
        self.next_slide("waves start")
        self.play(k.animate.set_value(1.0), run_time=10, rate_func=m.linear)
        msg = prose("behind each wave the adaptation $v$ leaves refractory tissue;\nthe free end of a broken pulse turns into resting tissue and keeps rotating",
                    font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("spiral")
        self.clear()
        self.show_figure("ch09_sheetwaves", "Target waves and spirals on a sheet",
                         "(9.4) with the chapter's pulse parameters on a 120 $\\times$ 120 slice with no-flux edges.")
