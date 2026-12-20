"""What the results parts (5, 6, 7) share: where a number comes from, and the charts that show it.

Every number on screen comes with a small card that says what was compared to get it:
    image_card   the photo really seen (white frame) and a generated image, compared through a frozen network
    vector_card  the true vector (white) and a predicted one, compared in CLIP space
and with its dataset. The charts grow from chance, so that longer always means better.
All numbers are those of the report (docs/report/sec/4_results.tex and 5_discussion.tex, branch julien).
"""
from __future__ import annotations

from space3d import *  # noqa: F403
from space3d import Space3D

COLOR = {"plain": PLAIN, "MLP": MLP, "snapping": SNAP}


def alive(sp):
    """Draw a space at once and keep it turning during waits (Manim only redraws in a wait for ``dt`` updaters)."""
    sp.draw()
    sp.add_updater(lambda m, dt: None)
    return sp


def judge_net(center, s=1.0, color=C.frozen):
    """A frozen network drawn small: three slabs, narrowing (as DINOv2 in part 3)."""
    g = Group()
    for k, (h, w) in enumerate(((1.0, .16), (.78, .2), (.56, .24))):
        v = Vol(center[0] - .5 * s + .38 * s * k, center[1], w * s, h * s, h * .7 * s, color, maps=3)
        g.add(v)
    return g


def image_card(center, judge, gen="things_flamingo_mlp", gen_color=MLP, seen="things_flamingo_seen", s=1.0, sub=None):
    """The seen photo and a generated image, both read by the same frozen network."""
    c = np.array(center, float)
    a = tile(seen, .95 * s, c + P(-1.55, .1) * s, TRUE, 3)
    b = tile(gen, .95 * s, c + P(1.55, .1) * s, gen_color, 3)
    net = judge_net(c + P(0, .1) * s, .9 * s)
    ar = VGroup(arrow(c + P(-1.0, .1) * s, c + P(-.55, .1) * s, C.muted), arrow(c + P(1.0, .1) * s, c + P(.55, .1) * s, C.muted))
    name = label(judge, C.text, Size.CAPTION).move_to(c + P(0, -.78) * s)
    g = Group(a, b, net, ar, name)
    if sub:
        g.add(label(sub).next_to(name, DOWN, buff=.1))
    g.parts = (a, b, net, ar, name)
    return g


def vector_card(center, gen_color=MLP, s=1.0, sub="CLIP space"):
    """The true vector of the seen photo and a predicted one, compared directly in CLIP space."""
    c = np.array(center, float)
    ph = tile("things_flamingo_seen", .8 * s, c + P(-1.3, .55) * s, TRUE, 3)
    t = column(TRUE, c[0] - .75 * s, c[1] - .15 * s, .62 * s, seed=42)
    p = column(gen_color, c[0] + .55 * s, c[1] - .15 * s, .62 * s, seed=43)
    eq = math(r"\approx\,?", Size.BODY, C.muted).move_to(c + P(0, -.15) * s)
    a = arrow(c + P(-1.3, .1) * s, c + P(-.85, -.05) * s, C.muted)
    name = label(sub, C.text, Size.CAPTION).move_to(c + P(0, -1.05) * s)
    return Group(ph, a, t, eq, p, name)


def source(dataset, center):
    """The dataset a number comes from, as a small heading."""
    return label(dataset, C.muted, Size.CAPTION).move_to(center)


class HChart(VGroup):
    """Horizontal bars from ``lo`` (chance) to the value, on a thin axis with a few ticks.

    rows are added one by one with ``row``; ``ceiling`` draws the dashed line of the true vector."""

    def __init__(self, lo, hi, x0, x1, y_axis, ticks, fmt="{:.1f}", chance=None):
        super().__init__()
        self.ax, g = gauge(lo, hi, x0, x1, y_axis, [(t, fmt.format(t)) for t in ticks])
        self.lo, self.x0, self.x1, self.y_axis = lo, x0, x1, y_axis
        self.base = g
        self.add(g)
        self.chance = VGroup()
        if chance:
            ln = DashedLine(self.ax(lo), self.ax(lo) + 3.6 * UP, color=C.muted, stroke_width=2, dash_length=.07)
            self.chance = VGroup(ln, label(chance).next_to(ln, UP, buff=.1))
            self.add(self.chance)

    def row(self, name, v, y, color, fmt="{:.3f}", h=.42, name_color=C.text):
        r = bar(self.ax, self.lo, v, y, color, h=h)
        n = label(name, name_color, Size.CAPTION).next_to(P(self.x0, y), LEFT, buff=.25) if name else VMobject().move_to(P(self.x0, y))
        t = text(fmt.format(v), Size.CAPTION, C.text).next_to(r, RIGHT, buff=.15)
        g = VGroup(n, r, t)
        g.bar, g.name, g.val = r, n, t
        return g

    def ceiling(self, v, name, top):
        x = self.ax(v)[0]
        ln = DashedLine(P(x, self.y_axis), P(x, top), color=TRUE, stroke_width=2.2, dash_length=.08)
        return VGroup(ln, label(name, C.text).next_to(ln, UP, buff=.1))


def show_row(g, run=Time.ENTER):
    """Animations: the name, the bar growing from chance, then its value."""
    return [FadeIn(g.name, run_time=run * .6), GrowFromEdge(g.bar, LEFT, run_time=run, rate_func=Ease.ENTER),
            FadeIn(g.val, shift=.1 * RIGHT, run_time=run, rate_func=late(.6))]


def lit_wall(wall, k, color, alpha=None):
    """A wall of the 200 test images with ``k`` of them framed in ``color`` (top-1 hits), the others dim."""
    light = np.full(wall.n, .28)
    rng = np.random.default_rng(len(wall.thumb) + k)
    hits = rng.choice(wall.n, k, replace=False)
    light[hits] = 1.
    frames = VGroup(*[Square(wall.side + .03, stroke_color=color, stroke_width=2.5).move_to(wall.pos(i)) for i in hits])
    return light, frames.set_z_index(3), hits
