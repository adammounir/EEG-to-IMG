"""MSE and CLIP as two landscapes, for a toy encoder with two weights (style/landscape.py).

    manim -qh scenes/loss_landscapes.py LossLandscapes
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403
from PIL import Image as PImage  # noqa: E402

from style import *  # noqa: E402,F403
import style.landscape as L  # noqa: E402

rgb = lambda c: np.array(ManimColor(c).to_rgb())
late = lambda a, b=1.: squish_rate_func(smooth, a, b)


# ======================================================================= loss landscapes
class LossLandscapes(VideoScene):
    """Illustration. Floor: the two weights of a toy encoder. Height: the loss (formulas of losses.py)."""

    H = 2.7
    TICKS = {"mse": (0, 1, 2), "clip": (0, 5, 10)}
    PATH = "#7CC4F2"

    def setup(self):
        super().setup()
        self.names = ("zebra", "cat", "pizza")  # right image first, same order as L.Y
        tex = {k: np.array(Photo(k).src.resize((384, 384), PImage.LANCZOS)) for k in self.names}
        self.r = L.Renderer(config.pixel_width, config.pixel_height, tuple(rgb(C.bg)), tex)
        f = {k: v(self.r.x, self.r.y) for k, v in L.LOSS.items()}
        self.top = {k: v.max() for k, v in f.items()}
        self.h = {k: self.H * v / v.max() for k, v in f.items()}
        self.path = {}
        for k in f:
            p = L.descent(k); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            u = np.linspace(0, d[-1], 500)
            self.path[k] = np.stack([np.interp(u, d, p[:, i]) for i in (0, 1)], 1)
        self.t = {k: ValueTracker(v) for k, v in dict(fade=0, cards=0, dots=0, tip=0, rise=0, morph=0, split=0, a=0, b=0,
                                                      clock=0, axis=0, lab=0).items()}
        self.main, self.left = L.Plot(), L.Plot()

    def v(self, k): return self.t[k].get_value()

    def fill(self, q, h, name, prog):
        q.h, q.hmax = h, self.H
        n = int(round(prog * 499)); q.trail, q.trail_rgb = self.path[name][:n + 1], rgb(self.PATH)
        if self.v("tip") < .5: q.trail = None
        c, d, cols = self.v("cards"), self.v("dots"), [rgb(C.image)] + [rgb("#C9D1DB")] * 2
        q.cards = [] if c < .03 else [(*y, .12 + .62 * c, .86 * c, k, col) for y, k, col in zip([L.BEST, *L.Y[1:]], self.names, cols)]
        q.points = [] if d < .03 else [(*L.BEST, .36 * d, cols[0])]
        q.axis = self.v("axis"); q.ticks = [self.H * k / self.top[name] for k in self.TICKS[name]]

    def draw(self, im=None):
        m, s, rise = self.v("morph"), self.v("split"), self.v("rise")
        main, left = self.main, self.left
        main.place, left.place = (.49 * s, .04 - .04 * s, 1.02 - .34 * s), (-.47, 0, .68)
        main.fade, left.fade = self.v("fade"), max(0., 2 * s - 1)
        main.surf = min(1., 3 * rise)
        on = "clip" if m > .5 else "mse"
        self.fill(main, rise * (self.h["mse"] * (1 - m) + self.h["clip"] * m) + 1e-4, on, self.v("b" if m > .5 else "a"))
        self.fill(left, self.h["mse"], "mse", self.v("a"))
        theta = -1.80 + .24 * np.sin(.3 * self.v("clock") - 1.3)  # at most 5 degrees per second
        px = self.r.render([main, left][:2 if left.fade > 0 else 1], theta, .42 - .09 * rise, 9.6 + .9 * rise * (1 - s), (0, 0, .2 + (.85 - .12 * (1 - s)) * rise))
        if im is not None:
            im.pixel_array = px
        return px

    def screen(self, q, p):
        u = self.r.project(q, p)
        return P(u[0] * config.frame_width / 2, u[1] * config.frame_height / 2)

    def axis_labels(self, q, name):
        g = VGroup(*[text(str(v), Size.LABEL, C.text) for v in self.TICKS[name]], text("loss", Size.LABEL, C.text))

        def place(m):
            o = self.v("lab")
            for k in m:
                k.set_fill(opacity=o).set_stroke(opacity=o, background=True)
            for k, v in zip(m[:-1], self.TICKS[name]):
                z = self.H * v / self.top[name]
                k.next_to(self.screen(q, np.array([L.X0, L.Y0, z]) - .1 * self.r.right), LEFT, buff=.08)
            m[-1].next_to(self.screen(q, [L.X0, L.Y0, self.H * 1.08]), UP, buff=.1)
        return g.set_stroke(C.bg, 5, background=True).add_updater(place).set_z_index(6)

    def construct(self):
        t, main, left = self.t, self.main, self.left
        im = ImageMobject(self.draw()).set_z_index(-5)
        im.height = config.frame_height; im.move_to(ORIGIN); im.add_updater(self.draw)
        t["clock"].add_updater(lambda m, dt: m.increment_value(dt))
        self.add(t["clock"], im)
        lab = lambda v, a=0., b=1.: t["lab"].animate(rate_func=late(a, b)).set_value(v)
        # 1. what the floor is; then the photos leave
        c = Caption("Floor: two weights of a toy encoder. Photos: the image it finds there.")
        self.play(t["fade"].animate.set_value(1), FadeIn(c), t["cards"].animate(rate_func=late(.4)).set_value(1), run_time=1.2)
        self.wait(2.2)
        goal = text("right image", Size.LABEL, C.image).set_stroke(C.bg, 6, background=True).set_z_index(6)
        goal.add_updater(lambda m: m.move_to(self.screen(main, [*L.BEST, float(self.r.at(main.h, L.BEST)) + .05]) + P(0, -.34)))
        self.play(t["cards"].animate.set_value(0), t["dots"].animate(rate_func=late(.5)).set_value(1), FadeIn(goal, rate_func=late(.6)),
                  FadeOut(c), run_time=.9)
        # 2. MSE
        f = lambda s: math(s, 40, C.text).move_to(P(Layout.RIGHT, 3.3), RIGHT).set_z_index(6)
        toy = text("toy encoder, two weights", Size.LABEL, C.muted).move_to(P(0, 3.4)).set_z_index(6)
        name = lambda s, col: text(s, Size.SECTION, col, bold=True).move_to(P(Layout.LEFT, 3.3), LEFT).set_z_index(6)
        n1, f1, c1 = name("MSE", C.mse), f(r"\lVert z - y \rVert^2"), Caption(r"\mse{MSE}: the slope leads to the right image, the peaks are the wrong ones.")
        l1 = self.axis_labels(main, "mse"); self.add(l1)
        self.play(t["rise"].animate.set_value(1), t["axis"].animate.set_value(1), lab(1, .6),
                  *[FadeIn(m, rate_func=late(.2, .8)) for m in (n1, f1, c1, toy)], run_time=1.6)
        t["tip"].set_value(1)
        self.play(t["a"].animate(rate_func=linear).set_value(1), run_time=3)
        self.wait(1.2)
        # 3. CLIP
        n2, c2 = name("CLIP", C.clip), Caption(r"\clip{CLIP}: flat as soon as the right image wins, sharper peaks.")
        f2 = f(r"-\log \frac{e^{z \cdot y / \tau}}{\sum_j e^{z \cdot y_j / \tau}}")
        self.play(t["a"].animate.set_value(0), lab(0), run_time=.5)
        self.remove(l1); l2 = self.axis_labels(main, "clip"); self.add(l2)
        self.play(t["morph"].animate.set_value(1), *[FadeOut(m, rate_func=late(0, .35)) for m in (n1, f1, c1)],
                  *[FadeIn(m, rate_func=late(.45)) for m in (n2, f2, c2)], lab(1, .6), run_time=1.6)
        self.play(t["b"].animate(rate_func=linear).set_value(1), run_time=2.6)
        self.wait(1.8)
        # 4. side by side
        n3 = text("MSE", Size.SECTION, C.mse, bold=True).move_to(P(-3.34, 3.3))
        n4 = text("CLIP", Size.SECTION, C.clip, bold=True).move_to(P(3.5, 3.3))
        self.play(*[FadeOut(m, rate_func=late(0, .25)) for m in (c2, goal, f2)], lab(0, 0, .25),
                  t["split"].animate.set_value(1), t["b"].animate.set_value(0), FadeOut(n2, rate_func=late(0, .25)), FadeIn(n4, rate_func=late(.5)),
                  FadeIn(n3, rate_func=late(.5)), run_time=1.3)
        self.remove(l2)
        self.add(self.axis_labels(left, "mse"), self.axis_labels(main, "clip"))
        c3 = Caption(r"Same start: \mse{MSE} goes on to the right image, \clip{CLIP} stops once it wins.")
        self.play(lab(1), FadeIn(c3), run_time=.4)
        self.play(t["a"].animate(rate_func=linear).set_value(1), t["b"].animate(rate_func=linear).set_value(1), run_time=3)
        self.wait(2.4)
