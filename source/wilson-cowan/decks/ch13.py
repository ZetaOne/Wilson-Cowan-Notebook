"""Deck for Chapter 13: When rate models fail."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck13(GeoDeck):
    chapter = "Chapter 13"
    title = "When Rate Models Fail"
    subtitle = "Gerstner's spike-response model, dendritic kernels and fast transients"

    def construct(self):
        self.title_card()
        self.volleys()
        self.why()
        self.show_figure("ch13_srm", "Gerstner's spike-response model",
                         "Potential = refractory kernel after its own spike + summed response kernels; the threshold is the only nonlinearity.")
        self.add_cable()
        self.add_rall()
        self.show_figure("ch13_cable", "A passive dendrite shapes the kernel",
                         "Farther synapses: later, broader, smaller PSPs (Rall, 1967); a tree obeying Rall's rule acts as one cylinder.")
        self.validity()
        self.bullets("Further reading", ["Knight (1972): uncoupled populations can follow input almost instantly",
                                         "Gerstner et al. (2014): spike-response model and integral equation",
                                         "Ostojic and Brunel (2011): rate models with richer linear filters",
                                         "Naud and Gerstner (2012); Schwalger, Deger and Gerstner (2017): adaptation, finite size",
                                         "Open: accurate reductions for recurrent networks with dendrites"])
        self.recap(["Rate models assume quasi-stationarity: activity changes slowly within one interspike interval",
                    "After a sudden input, similar neurons fire in synchronous volleys no rate model can show",
                    "Heterogeneity or noise dephases them; dendrites shape the response kernel",
                    "Gerstner: valid when $\\langle\\Delta t_{isi}\\rangle\\,\\dot A/A \\ll 1$"])

    def volleys(self):
        d = data("ch13_transient")
        h = heading("A step of input to 300 θ-neurons at $t = 10$")
        axs = []
        for col, (lab, ymax) in enumerate([("nearly identical ($\\Delta = 0.01$)", 3.5), ("heterogeneous ($\\Delta = 0.2$)", 0.8)]):
            ax = plane((0, 40, 10), (0, ymax, ymax / 2), width=5.6, height=3.8, at=pt(-3.4 + 6.8 * col, -0.3), xlabel="t", ylabel="A")
            axs.append(ax)
            self.add(prose(lab, font_size=24, color=MUTED).next_to(ax, m.UP, buff=0.1))
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=1.0)
        for col, ax in enumerate(axs):
            rm = np.column_stack([d["tm"], d[f"rm{col}"]])[::10]
            self.play(m.Create(curve(ax, rm, color=BLUE, width=3)), run_time=1.0)
        t1 = prose("blue: rate model $\\dot r = -r + F$", font_size=24, color=BLUE).to_edge(m.DOWN, buff=0.6)
        self.play(m.FadeIn(t1))
        self.next_slide("rate model")
        for col, ax in enumerate(axs):
            r = np.column_stack([d["tc"], np.minimum(d[f"r{col}"], 3.5 if col == 0 else 0.8)])
            self.play(m.Create(curve(ax, r, color=MAGENTA, width=3)), run_time=3)
        t2 = prose("magenta: the spiking network. Both end at the same rate; only the network shows the volleys.", font_size=24, color=MAGENTA).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(t2))
        self.wait(HOLD)
        self.next_slide("volleys")
        self.clear()

    def why(self):
        h = heading("Why: the population remembers when the step came")
        ax = plane((-1.5, 1.5, 1.5), (-1.5, 1.5, 1.5), width=4.6, height=4.6, at=pt(-3.6, -0.5), xlabel="", ylabel="", ticks=False)
        circ = m.Circle(radius=ax.c2p(1, 0)[0] - ax.c2p(0, 0)[0], color=MUTED, stroke_width=3).move_to(ax.c2p(0, 0))
        spike = m.Dot(ax.c2p(-1, 0), radius=0.12, color=ORANGE)
        # inside the circle, right of the dot: the neurons move on the circle, the inside stays free
        sl = prose("spike at $\\theta = \\pi$", font_size=22, color=ORANGE).next_to(spike, m.RIGHT, buff=0.2)
        self.play(m.FadeIn(h), m.Create(circ), m.FadeIn(spike), m.FadeIn(sl), run_time=1.0)
        rng = np.random.default_rng(1)
        N = 40
        eta_same = 0.7 + 0.01 * rng.standard_cauchy(N).clip(-5, 5)
        eta_diff = 0.7 + 0.2 * rng.standard_cauchy(N).clip(-5, 5)
        T = m.ValueTracker(0.0)
        th0 = -0.5
        def pos(etas):
            tt = T.get_value()
            etas = np.clip(etas, 0.05, None)
            th = 2 * np.arctan(np.sqrt(etas) * np.tan(np.sqrt(etas) * tt + np.arctan(np.tan(th0 / 2) / np.sqrt(etas))))
            ph = np.sqrt(etas) * tt / np.pi
            return th, ph
        def dots(etas, col, shift):
            th, ph = pos(etas)
            ang = 2 * np.pi * (ph + (th0 + np.pi) / (2 * np.pi)) - np.pi
            return m.VGroup(*[m.Dot(ax.c2p(np.cos(a), np.sin(a)) + shift, radius=0.07, color=col) for a in ang])
        g1 = m.always_redraw(lambda: dots(eta_same, MAGENTA, np.array([0, 0, 0])))
        self.add(g1)
        t1 = prose("all start at rest together:\nthey run around the cycle\nas a clump, firing together", font_size=24, color=MAGENTA).move_to(pt(3.6, 1.2))
        self.play(m.FadeIn(t1))
        self.play(T.animate.set_value(12), run_time=6, rate_func=m.linear)
        self.next_slide("clump")
        self.remove(g1)
        T.set_value(0)
        g2 = m.always_redraw(lambda: dots(eta_diff, TEAL, np.array([0, 0, 0])))
        self.add(g2)
        t2 = prose("different speeds: the clump\nspreads out after a few laps\n(asynchronous firing)", font_size=24, color=TEAL).move_to(pt(3.6, -1.2))
        self.play(m.FadeIn(t2))
        self.play(T.animate.set_value(12), run_time=6, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("spread")
        self.clear()

    def validity(self):
        self.steps("Gerstner's validity condition for rate models", [
            (r"\langle\Delta t_{\rm isi}\rangle\;\frac{\dot A(t)}{A(t)} \ll 1", "activity must change little within one interspike interval"),
            (r"\text{volleys: } \dot A/A \text{ huge}", "fails: rate models miss volleys and synchrony"),
            (r"\text{asynchronous: } \dot A \approx 0", "holds: rate models describe asynchronous firing well"),
        ], eq_size=36)

    def add_cable(self):
        """Item 12: a passive Y-tree turns an input spike into a delayed, broadened, smaller somatic PSP (kappa)."""
        d = data("ch13_cable")
        h = heading("Why $\\kappa$ has a rise time: a passive dendrite")
        self.play(m.FadeIn(h), run_time=0.6)
        xy = d["tree_xy"]                                    # mesh vertices of the Y-tree (um)
        tipU = xy[np.argmax(xy[:, 1])]; tipD = xy[np.argmin(xy[:, 1])]
        S = 0.0055                                           # um -> scene units
        o = pt(-6.4, 0.2)
        P = lambda p: o + np.array([p[0] * S, p[1] * S, 0])
        jn = np.array([200.0, 0.0])
        tree = m.VGroup(m.Line(P([0, 0]), P(jn), color=MUTED, stroke_width=14),
                        m.Line(P(jn), P(tipU), color=MUTED, stroke_width=10),
                        m.Line(P(jn), P(tipD), color=MUTED, stroke_width=10))
        soma = m.Dot(P([0, 0]), radius=0.16, color=INK)
        sl = prose("soma", font_size=26, color=MUTED).next_to(soma, m.DOWN, buff=0.15)
        self.play(m.Create(tree), m.FadeIn(soma), m.FadeIn(sl), run_time=1.2)
        eq = tex(r"\tau\,\partial_t V = \lambda^2\partial_x^2 V - V + I_{\rm syn}", font_size=34).move_to(pt(-3.6, -2.3))
        self.play(m.Write(eq), run_time=1.0)
        ax = plane((0, 30, 10), (0, 3.5, 1), width=5.6, height=4.2, at=pt(2.5, -0.2), xlabel="t\\,(\\mathrm{ms})",
                   ylabel="V_{\\rm soma}\\,(\\mathrm{mV})")
        self.play(m.Create(ax), run_time=0.8)
        self.next_slide("tree and cable equation")
        cols = [INK, BLUE, TEAL, GREEN, ORANGE, MAGENTA]
        t = d["t_ms"]; sel = t <= 30
        for k, X in enumerate(d["dists"]):
            if k in (1, 3):
                continue
            if X <= 0.2:
                p = np.array([X * 1000.0, 0.0])
            else:                                            # along the upper daughter, electrotonic -> physical
                fr = (X - 0.2) / 0.8
                p = jn + fr * (tipU - jn)
            mk = m.Triangle(color=cols[k], fill_opacity=1).scale(0.13).rotate(np.pi).move_to(P(p) + np.array([0, 0.22, 0]))
            lab = prose(f"$X = {X:.1f}$", font_size=20, color=cols[k]).next_to(mk, m.UP, buff=0.08)
            self.play(m.FadeIn(mk), m.FadeIn(lab), run_time=0.4)
            self.trace(ax, np.column_stack([t[sel], d["psp_mV"][k][sel]])[::4], color=cols[k], run_time=1.6)
        msg = prose("farther out: later, broader, smaller.\nThe kernel's shape is geometry plus $\\tau$ (Rall, 1967).", font_size=26,
                    color=YELLOW).move_to(pt(2.5, -3.1))
        self.play(m.FadeIn(msg), run_time=0.6)
        self.wait(HOLD)
        self.next_slide("PSPs vs distance")
        self.clear()

    def add_rall(self):
        """Item 12: Rall's 3/2 rule -- a matched tree is electrically one cylinder."""
        d = data("ch13_cable")
        h = heading("Rall's rule (1959): a matched tree is one cable")
        self.play(m.FadeIn(h), run_time=0.6)
        o = pt(-5.8, 0.6)
        jn = o + np.array([1.0, 0, 0])
        a = m.Line(o, jn, color=MUTED, stroke_width=16)
        b1 = m.Line(jn, jn + np.array([3.0, 1.3, 0]), color=MUTED, stroke_width=11)
        b2 = m.Line(jn, jn + np.array([3.0, -1.3, 0]), color=MUTED, stroke_width=11)
        self.play(m.Create(m.VGroup(a, b1, b2)), run_time=1.0)
        rule = tex(r"d_0^{3/2} = d_1^{3/2} + d_2^{3/2}", font_size=36).move_to(pt(-3.6, -1.3))
        self.play(m.Write(rule), run_time=1.0)
        self.next_slide("3/2 rule")
        cyl = m.Line(jn, jn + np.array([3.3, 0, 0]), color=TEAL, stroke_width=16)
        why = prose("conductances add at the branch point,\nso the daughters merge into one cylinder\n(equal electrotonic lengths, sealed ends)",
                    font_size=22, color=MUTED).move_to(pt(-3.6, -2.6))
        self.play(m.Transform(m.VGroup(b1, b2), cyl), m.FadeIn(why), run_time=1.6)
        ax = plane((0, 30, 10), (0, 1, 0.5), width=5.4, height=4.0, at=pt(2.4, -0.2), xlabel="t\\,(\\mathrm{ms})",
                   ylabel="V_{\\rm soma}")
        self.play(m.Create(ax), run_time=0.8)
        t = d["t_ms"]; sel = t <= 30
        cyl_c = curve(ax, np.column_stack([t[sel], d["cyl_mV"][sel]])[::6], color=TEAL, width=7)
        self.play(m.Create(cyl_c), run_time=1.2)
        names = list(d["rall_names"])
        cols = {0: INK, 2: MAGENTA, 3: ORANGE}
        labs = {0: "matched tree", 2: "daughters too thick", 3: "unequal lengths"}
        y = 1.6
        for k in (0, 2, 3):
            c = curve(ax, np.column_stack([t[sel], d["rall_mV"][k][sel]])[::4], color=cols[k], width=3)
            self.play(m.Create(c), run_time=1.0)
            self.add(prose(labs[k], font_size=20, color=cols[k]).move_to(pt(4.0, y)))
            y -= 0.4
            if k == 0:
                self.add(prose("cylinder (series)", font_size=20, color=TEAL).move_to(pt(4.0, 2.0)))
                self.next_slide("matched = cylinder")
        self.wait(HOLD)
        self.next_slide("mismatched trees differ")
        self.clear()
