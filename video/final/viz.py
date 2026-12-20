"""Results drawn from where they come from (Adam, 20 Dec): no bar charts, the scores grow out of the latent space.

    Space      the CLIP / DINOv2 space of space3d.py, plus the angle between two vectors as an arc, with its cosine
    Tally      a 2-way score counted by its comparisons: 200 cells, each one "was the generated image closer to its
               own photo than to another one?"; chance lights half of them, the true vector all of them
    Ladder     the seen image and a generated one read by the same frozen network: each metric is a link between the
               two copies at one depth, which lights up when the two images get closer
    number     a live number in the video font (DecimalNumber with the Times template)

Every number shown is from the report (docs/report on the julien branch). Where the vectors stand in a space, and
which cells of a tally light up, are illustrations: the real spaces have 1024 dimensions, the real comparisons are
many more than 200.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

from results_kit import *  # noqa: F403
from space3d import Space3D
from style.theme import TEMPLATE


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def slerp(u, v, t):
    om = np.arccos(np.clip(u @ v, -1, 1))
    if om < 1e-4:
        return u
    return (np.sin((1 - t) * om) * u + np.sin(t * om) * v) / np.sin(om)


class _Digits(MathTex):
    def __init__(self, *a, **k):
        super().__init__(*a, tex_template=TEMPLATE, **k)


def number(v=0., places=3, size=Size.CAPTION, color=None, unit_=None):
    """A number that can change while it is on screen, in the font of the video."""
    d = DecimalNumber(v, num_decimal_places=places, mob_class=_Digits, font_size=size, unit=unit_,
                      group_with_commas=False)
    return d.set_color(color or C.text)


# ------------------------------------------------------------------------------------------------ space with angles
class Space(Space3D):
    """Space3D, plus arcs: the angle between two vectors, drawn at radius ``r`` from the origin, its wedge lightly
    filled. ``arc_point`` gives where to put the cosine."""

    def __init__(self, scene, center, scale=1.0, **kw):
        self.arcs = []
        super().__init__(scene, center, scale, **kw)

    def tip(self, name):
        a = self.v[name]
        return self.at(name) * a.grow.get_value()

    def screen(self, name):
        return self.proj(self.tip(name))[0]

    def arc(self, a, b, color=C.text, r=1.3, width=3.2, fill=.13):
        k = SimpleNamespace(a=a, b=b, show=ValueTracker(0), color=ManimColor(color), r=r, width=width, fill=fill)
        self.arcs.append(k)
        return k

    def arc_point(self, k, t=.5, extra=.55):
        u, v = unit(self.tip(k.a)), unit(self.tip(k.b))
        return self.proj(slerp(u, v, t) * (k.r + extra))[0]

    def draw(self):
        super().draw()
        op = self.op.get_value()
        o = self.proj((0, 0, 0))[0]
        for k in self.arcs:
            w = k.show.get_value()
            if w <= .01:
                continue
            ta, tb = self.tip(k.a), self.tip(k.b)
            if np.linalg.norm(ta) < .05 or np.linalg.norm(tb) < .05:
                continue
            u, v = unit(ta), unit(tb)
            pts = [self.proj(slerp(u, v, t) * k.r)[0] for t in np.linspace(0, w, 30)]
            self.lines.add(Polygon(o, *pts, stroke_width=0).set_fill(k.color, k.fill * op),
                           VMobject().set_points_as_corners(pts).set_stroke(k.color, k.width, op))


def alive_space(sp):
    sp.draw()
    return sp


def arc_value(sp, k, fn, color=None, places=2, size=Size.CAPTION, extra=.55, t=.5, prefix=None):
    """The cosine of an arc, following it. ``fn()`` gives the value to show (from the report, not the geometry)."""
    d = number(fn(), places, size, color or k.color)
    g = VGroup(d)
    if prefix:
        p = text(prefix, size * .85, C.muted)
        g = VGroup(p, d)

    def upd(m):
        d.set_value(fn())
        if prefix:
            g.arrange(RIGHT, buff=.1)
        m.move_to(sp.arc_point(k, t, extra))
        m.set_opacity(min(1., k.show.get_value() * 1.5) * sp.op.get_value())

    g.add_updater(upd)
    upd(g)
    return g


def tip_value(sp, name, fn, color, places=3, size=Size.CAPTION, off=(.55, .25)):
    """A number riding at the tip of a vector."""
    d = number(fn(), places, size, color)

    def upd(m):
        m.set_value(fn())
        m.move_to(sp.screen(name) + P(*off))
        m.set_opacity(float(np.clip((sp.v[name].grow.get_value() - .6) / .4, 0, 1)) * sp.op.get_value())

    d.add_updater(upd)
    upd(d)
    return d


# ------------------------------------------------------------------------------------------------ the 2-way tally
class Tally(VGroup):
    """200 comparisons. Cells light in reading order: the first 100 are what chance wins (2-way chance = 0.5),
    the next ones what the method wins above chance, the whole grid is the true vector (1.0).

    ``win(v, color)``: the animation that lights the cells up to the score ``v``; the counter follows."""

    def __init__(self, center, cols=20, rows=10, cell=.2, gap=.05, places=3):
        super().__init__()
        self.cols, self.rows, self.n = cols, rows, cols * rows
        st = cell + gap
        c = np.array(center, float)
        self.W, self.H = cols * st - gap, rows * st - gap
        self.cells = VGroup()
        for i in range(self.n):
            r, q = divmod(i, cols)
            sq = RoundedRectangle(width=cell, height=cell, corner_radius=cell * .18, stroke_width=0,
                                  fill_color=C.surface, fill_opacity=1)
            self.cells.add(sq.move_to(c + P(-self.W / 2 + cell / 2 + q * st, self.H / 2 - cell / 2 - r * st)))
        self.add(self.cells)
        self.lit = 0
        self.c, self.cell, self.st = c, cell, st
        y_mid = c[1]                                 # 100 cells = the top 5 rows of 10
        self.chance_line = DashedLine(P(c[0] - self.W / 2 - .15, y_mid), P(c[0] + self.W / 2 + .15, y_mid),
                                      dash_length=.08).set_stroke(C.text, 2, .8)
        self.chance_lab = label("chance").next_to(self.chance_line, RIGHT, buff=.12)
        self.true_lab = label("true vector", C.text).next_to(self.cells, DOWN, buff=.14).align_to(self.cells, RIGHT)
        self.score = ValueTracker(0)

    def k(self, v):
        return int(round(v * self.n))

    def win(self, v, color, run_time=1.0, lag=.6, counter=True):
        """Light the cells from the current count to ``v``, in ``color``."""
        k0, k1 = self.lit, self.k(v)
        self.lit = k1
        cells = [self.cells[i] for i in range(k0, k1)]
        an = [LaggedStart(*[c.animate.set_fill(color, 1) for c in cells], lag_ratio=lag / max(1, len(cells)) * 4,
                          run_time=run_time)] if cells else []
        if counter:
            an.append(self.score.animate(run_time=run_time, rate_func=linear).set_value(v))
        return an

    def recolor(self, k0, k1, color, run_time=.6):
        return [self.cells[i].animate(run_time=run_time).set_fill(color, 1) for i in range(k0, k1)]

    def outline(self, k0, k1, color=C.muted):
        """Dashed outline of the cells k0..k1 (a rectangle per row they cover)."""
        g = VGroup()
        while k0 < k1:
            r = k0 // self.cols
            e = min(k1, (r + 1) * self.cols)
            a, b = self.cells[k0], self.cells[e - 1]
            box_ = Rectangle(width=b.get_right()[0] - a.get_left()[0] + .08, height=self.cell + .08)
            box_.move_to((a.get_left() + b.get_right()) / 2)
            g.add(DashedVMobject(box_.set_stroke(color, 2), num_dashes=max(8, int(box_.width * 7))))
            k0 = e
        return g

    def counter(self, color, size=Size.SECTION, places=3):
        d = number(0, places, size, color)
        d.add_updater(lambda m: m.set_value(self.score.get_value()))
        return d


# ------------------------------------------------------------------------------------------------ depths of a frozen net
NAMES = [["PixCorr", "SSIM"], ["AlexNet(2)"], ["AlexNet(5)"], ["Inception", "CLIP", "EffNet", "SwAV"]]


class Ladder(Group):
    """The seen photo (top) and a generated image (bottom), each read by the same frozen network.

    ``links[k]`` joins the two copies at depth k (pixels, then deeper and deeper features); ``tags[k][j]`` is the
    name of each metric measured there."""

    def __init__(self, seen, gen, gen_color, x0=-4.2, yt=1.55, yb=-1.55, sz=1.25, names=NAMES):
        super().__init__()
        self.top = tile(seen, sz, P(x0, yt), TRUE, 3)
        self.bot = tile(gen, sz, P(x0, yb), gen_color, 3)
        self.yt, self.yb, self.sz = yt, yb, sz
        stages = {}
        for row, yy in (("t", yt), ("b", yb)):
            v1 = Vol(x0 + 1.7, yy, .3, 1.05, .85, C.frozen, maps=4)
            v2 = Vol(x0 + 3.7, yy, .42, .7, .6, C.frozen, maps=6)
            v3 = Vol(x0 + 5.65, yy, .16, 1.15, .3, C.frozen, rows=9)
            wires = VGroup(*[Line(P(x0 + sz / 2 + .05, yy + dy), v1.front(0, .5 + dy * .8)) for dy in (-.35, 0, .35)],
                           *[Line(v1.side(1, v), v2.front(0, .5)) for v in (.15, .5, .85)],
                           *[Line(v2.side(1, v), v3.front(0, v)) for v in (.2, .5, .8)]).set_stroke(C.frozen, 1.1, .5)
            stages[row] = (v1, v2, v3, wires)
        self.stages = stages
        xs = [x0, stages["t"][0].get_center()[0], stages["t"][1].get_center()[0], stages["t"][2].get_center()[0]]
        self.xs = xs
        self.links, self.tags, self.marks = VGroup(), [], VGroup()
        for k, (x, ns) in enumerate(zip(xs, names)):
            top_ = yt - (sz / 2 + .08 if k == 0 else stages["t"][k - 1].h / 2 + .05)
            bot_ = yb + (sz / 2 + .08 if k == 0 else stages["b"][k - 1].h / 2 + .35)
            words = VGroup(*[text(w, Size.LABEL, C.text) for w in ns])
            words.arrange(DOWN, buff=.07 if len(ns) > 2 else .1)
            flat = list(words)
            words.move_to(P(x, (yt + yb) / 2))
            ln = VGroup(Line(P(x, top_), P(x, words.get_top()[1] + .1)), Line(P(x, words.get_bottom()[1] - .1), P(x, bot_)))
            self.links.add(ln.set_stroke(C.text, 2, .85))
            self.tags.append(flat)
        self.frz = frozen_tag().move_to(P(stages["t"][1].get_center()[0], yt + 1.05))
        self.add(self.top, self.bot, *[m for r in "tb" for m in stages[r][:3]], *[stages[r][3] for r in "tb"],
                 self.links, *[w for ws in self.tags for w in ws], self.frz)

    def build(self, run=1.2):
        """Animations: the two images, the two copies of the network, then the links from pixels to deep features."""
        st = self.stages
        return [FadeIn(self.top, shift=.15 * DOWN), FadeIn(self.bot, shift=.15 * UP),
                *[FadeIn(m, shift=.1 * RIGHT, rate_func=late(.1 + .1 * j, .5 + .1 * j)) for r in "tb" for j, m in enumerate(st[r][:3])],
                Create(st["t"][3], rate_func=late(.2, .7)), Create(st["b"][3], rate_func=late(.2, .7)), FadeIn(self.frz, rate_func=late(.4)),
                *[Create(self.links[k], rate_func=late(.45 + .12 * k, .75 + .08 * k)) for k in range(4)],
                *[FadeIn(w, rate_func=late(.5 + .12 * k, .8 + .06 * k)) for k in range(4) for w in self.tags[k]]]

    def flow(self, color=C.text):
        """One pass through both copies (a flash along the wires)."""
        return [ShowPassingFlash(self.stages[r][3].copy().set_stroke(color, 2.4, 1), time_width=.6) for r in "tb"]

    def verdict(self, k, j, mark, color):
        """Mark metric j of depth k: a check, an equal sign or an arrow down, in ``color``; the name takes the colour."""
        w = self.tags[k][j]
        if mark == "check":
            m = CheckMark(.22)
            m[0].set_fill(color, 1)
        else:
            m = math({"same": "=", "down": r"\downarrow", "up": r"\uparrow"}[mark], Size.LABEL, color)
        m.next_to(w, RIGHT, buff=.08)
        self.marks.add(m)
        return [w.animate.set_color(color), FadeIn(m, scale=.5)]

    def tighten(self, k, color, width=5.0):
        """The link at depth k: the two images agree more there."""
        return self.links[k].animate.set_stroke(color, width, 1)

    def loosen(self, k, width=1.0):
        return self.links[k].animate.set_stroke(C.muted, width, .5)


def wall_fill(wall, k, color, order=None, width=2.4):
    """Frames on k cells of a wall (in reading order by default), and the light of each cell."""
    idx = np.arange(wall.n) if order is None else np.asarray(order)
    ks = idx[:k]
    light = np.full(wall.n, .25)
    light[ks] = 1.
    fr = VGroup(*[Square(wall.side + .03, stroke_color=color, stroke_width=width).move_to(wall.pos(i)) for i in ks]).set_z_index(3)
    return light, fr


# ---------------------------------------------------------------------------------------------- the manifold
class Manifold(Space3D):
    """A curved sheet that turns slowly: the place of CLIP space where the vectors of real photos lie. Photos stand on
    it; predicted vectors are glowing points above it, with a dashed drop to the sheet. ``sheet`` (0..1) opens the
    sheet from its middle; ``p.drop`` (0..1) brings a point down onto the sheet, ``p.slide`` moves where it lands.
    The shape is an illustration: the real set of image vectors lives in 1024 dimensions."""

    N, U = 16, 3.3

    def __init__(self, scene, center, scale=1.0, yaw=-32.0, spin=3.0, pitch=30.0, color=None, h=None):
        self.tint = ManimColor(color or C.image)
        self.h = h or (lambda u, v: 1.05 * np.sin(.85 * u + .4) * np.cos(.7 * v - .2) + .45 * np.exp(-((u + 1.2) ** 2 + (v - 1.4) ** 2) / 1.2))
        self.sheet, self.photos_, self.dots_, self.glow = ValueTracker(0), [], [], ValueTracker(0)
        super().__init__(scene, center, scale, yaw, spin, pitch)

    def S(self, u, v, lift=0.):
        return np.array((u, v, self.h(u, v) + lift))

    def photo(self, image, u, v, size=.62, frame=None):
        """A real photo standing on the sheet at (u, v). ``image``: a report name or a PIL image."""
        if isinstance(image, str):
            im = tile(image, size, ORIGIN)
        else:
            im = ImageMobject(np.asarray(image.convert("RGBA")))
            im.scale_to_fit_height(size)
        im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        fr = Square(size, stroke_color=frame or self.tint, stroke_width=2)
        g = Group(im, fr)
        g.uv, g.size, g.light = (u, v), size, ValueTracker(1)
        g.alpha = im.pixel_array[..., 3].astype(float) / 255
        self.photos_.append(g)
        self.add(g)
        return g

    def point(self, u, v, lift, color=None, r=.085, ring=None):
        p = SimpleNamespace(u=u, v=v, lift=lift, color=ManimColor(color or C.transformer), r=r, ring=ring, show=ValueTracker(0),
                            drop=ValueTracker(0), slide=np.zeros(2), stem=ValueTracker(1), light=ValueTracker(1))
        self.dots_.append(p)
        return p

    def where(self, p):
        e = p.drop.get_value()
        u, v = np.array((p.u, p.v)) + e * p.slide
        return self.S(u, v, p.lift * (1 - e)), self.S(u, v)

    def draw(self):
        op, s, sh = self.op.get_value(), self.cs.get_value(), self.sheet.get_value()
        g = VGroup()
        if sh > 0:
            us = np.linspace(-self.U, self.U, self.N + 1)
            quads = []
            light = unit((-.4, -.6, 1))
            for i in range(self.N):
                for j in range(self.N):
                    c = (us[i] + us[i + 1]) / 2, (us[j] + us[j + 1]) / 2
                    reach = np.hypot(*c) / (self.U * 1.42)
                    a = float(np.clip((sh * 1.5 - reach) / .5, 0, 1))         # opens from the middle
                    if a <= 0:
                        continue
                    W = [self.S(us[i], us[j]), self.S(us[i + 1], us[j]), self.S(us[i + 1], us[j + 1]), self.S(us[i], us[j + 1])]
                    n = unit(np.cross(W[1] - W[0], W[3] - W[0]))
                    pr = [self.proj(w) for w in W]
                    depth = np.mean([f for _, f in pr])
                    edge = min(i, j, self.N - 1 - i, self.N - 1 - j)
                    fade = (.35, .7, 1)[min(edge, 2)]                             # soft rim
                    k = .25 + .75 * abs(n @ light)
                    quads.append((depth, [q for q, _ in pr], k * (1 if (i + j) % 2 else .86), a * fade))
            quads.sort(key=lambda t: t[0])
            for depth, pts, k, a in quads:
                col = interpolate_color(ManimColor(C.bg), self.tint, min(1, .1 + .4 * k + .35 * self.glow.get_value()))
                g.add(Polygon(*pts, stroke_color=self.tint, stroke_width=.7 * (.5 + .5 * s), stroke_opacity=.45 * a * op,
                              fill_color=col, fill_opacity=.7 * a * op))
        # drops first, then points and photos by depth
        items = []
        for p in self.dots_:
            w = p.show.get_value()
            if w <= .01:
                continue
            top, base = self.where(p)
            (q, f), (b, _) = self.proj(top), self.proj(base)
            o = op * w * p.light.get_value()
            if np.linalg.norm(q - b) > .06 and p.stem.get_value() > 0:
                g.add(DashedLine(b, q, dash_length=.08, stroke_color=p.color, stroke_width=2.6, stroke_opacity=.9 * o * p.stem.get_value()))
                g.add(Ellipse(width=.22 * s * f, height=.08 * s * f, stroke_width=0, fill_color=p.color,
                              fill_opacity=.55 * o * p.stem.get_value()).move_to(b))
            m = VGroup(Dot(q, 2.6 * p.r * s * f * w, color=p.color, fill_opacity=.18 * o),
                       Dot(q, 1.7 * p.r * s * f * w, color=p.color, fill_opacity=.3 * o),
                       Dot(q, p.r * s * f * w, color=p.color, fill_opacity=o))
            if p.ring is not None:   # a thin light ring, for a dark hue that would sink into the sheet
                m.add(Circle(radius=1.15 * p.r * s * f * w, stroke_color=p.ring, stroke_width=2, stroke_opacity=o).move_to(q))
            items.append((f, m))
        for f, m in sorted(items, key=lambda t: t[0]):
            g.add(m)
        self.lines.become(g)
        for im in self.photos_:
            u, v = im.uv
            reach = np.hypot(u, v) / (self.U * 1.42)
            a = float(np.clip((sh * 1.5 - reach - .25) / .4, 0, 1)) * im.light.get_value() * op
            base, f = self.proj(self.S(u, v))
            h = max(im.size * s * f * (.6 + .4 * a), .02)
            im[0].scale_to_fit_height(h).move_to(base + (h / 2 + .03) * UP)
            im[1].scale_to_fit_height(h + .03).move_to(im[0])
            im[0].pixel_array[..., 3] = (im.alpha * 255 * a).astype("u1")
            im[1].set_stroke(opacity=a)


# ---------------------------------------------------------------------------------------------- MindEye metrics
# Report, Table 1 (docs/report/sec/4_results.tex, branch julien). Order: PixCorr, SSIM, AlexNet(2), AlexNet(5),
# Inception, CLIP, EffNet, SwAV. EffNet and SwAV are distances (lower is better): the chart puts every metric between
# chance (bottom) and the true vector (top), so that up always means "closer to the seen image".
METRICS = ["PixCorr", "SSIM", "AlexNet(2)", "AlexNet(5)", "Inception", "CLIP", "EffNet", "SwAV"]
TABLE = {
    "things": {
        "plain": [.086, .312, .716, .783, .645, .666, .942, .624],
        "snap": [.091, .323, .713, .800, .696, .735, .897, .578],
        "mlp30": [.088, .305, .762, .840, .706, .753, .910, .589],
        "mlp": [.088, .294, .753, .843, .715, .758, .908, .584],
        "chance": [.052, .279, .5, .5, .5, .5, .980, .696],
        "true": [.245, .350, .931, .991, .999, 1.000, .388, .267]},
    "alljoined": {
        "plain": [.066, .234, .641, .701, .623, .647, .946, .567],
        "snap": [.080, .240, .664, .745, .685, .692, .876, .514],
        "mlp": [.067, .265, .689, .777, .691, .714, .918, .556],
        "chance": [.033, .220, .5, .5, .5, .5, .979, .637],
        "true": [.214, .281, .920, .981, .996, .999, .425, .244]},
}


def mosaic(name, n=7, size=.62, frame=TRUE):
    """The photo as n x n big pixels: what low-level metrics compare (pixels, edges, colours)."""
    im = PImage.open(REPORT / f"{name}.png").convert("RGB").resize((n, n), PImage.BOX)
    a = np.asarray(im.resize((n * 8, n * 8), PImage.NEAREST))
    a = a.copy()
    a[::8, :] = (np.asarray(ManimColor(C.bg).to_rgb()) * 255).astype("u1")      # thin lines between the pixels
    a[:, ::8] = (np.asarray(ManimColor(C.bg).to_rgb()) * 255).astype("u1")
    m = ImageMobject(a)
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    m.scale_to_fit_height(size)
    return Group(m, Square(size + .03, stroke_color=frame, stroke_width=2).move_to(m))


class MetricChart(Group):
    """MindEye's 8 metrics, one lane each, from chance (bottom) to the true vector (top), in two panels:
    low-level (the photo as pixels) and high-level (what is in the photo). A method is a row of dots; going from one
    method to another, each dot slides up or down along an arrow, so gains and losses read at a glance.

        ch = MetricChart("things", P(0, -.3), image="things_flamingo_seen", word="flamingo")
        self.play(*ch.build()); self.play(*ch.place("plain", PLAIN)); self.play(*ch.go("plain", "mlp", MLP))
    """

    def __init__(self, dataset, center, w=10.2, h=3.5, image="things_flamingo_seen", word="flamingo", icons=True):
        super().__init__()
        self.T = TABLE[dataset]
        c = np.array(center, float)
        self.c, self.h = c, h
        gap = .55
        step = (w - gap) / 8
        self.xs = [c[0] - w / 2 + step * (i + .5) + (gap if i >= 4 else 0) for i in range(8)]
        self.y0, self.y1 = c[1] - h / 2, c[1] + h / 2
        self.panels = VGroup()
        for g, x0, x1 in ((0, self.xs[0] - step / 2, self.xs[3] + step / 2), (1, self.xs[4] - step / 2, self.xs[7] + step / 2)):
            r = RoundedRectangle(width=x1 - x0, height=h + 1.05, corner_radius=.14, stroke_width=0, fill_color=C.surface,
                                 fill_opacity=.55).move_to(P((x0 + x1) / 2, c[1] - .2))
            self.panels.add(r)
        self.tracks = VGroup(*[Line(P(x, self.y0), P(x, self.y1)).set_stroke(C.line, 2.2, .7) for x in self.xs])
        x_a, x_b = self.xs[0] - step / 2 + .1, self.xs[7] + step / 2 - .1
        self.roof = VGroup(*[DashedLine(P(p.get_left()[0] + .12, self.y1), P(p.get_right()[0] - .12, self.y1), dash_length=.07)
                             .set_stroke(TRUE, 1.8, .8) for p in self.panels])
        self.floor = VGroup(*[DashedLine(P(p.get_left()[0] + .12, self.y0), P(p.get_right()[0] - .12, self.y0), dash_length=.07)
                              .set_stroke(C.line, 1.8, .9) for p in self.panels])
        self.ends = VGroup(label("true vector", C.text).next_to(P(x_b, self.y1), RIGHT, buff=.2),
                           label("chance").next_to(P(x_b, self.y0), RIGHT, buff=.2))
        self.names = VGroup(*[label(n_, C.text).scale(.86).move_to(P(x, self.y0 - .36)) for n_, x in zip(METRICS, self.xs)])
        # what each panel compares
        lo_t = VGroup(text("low-level", Size.CAPTION, C.text), label("pixels, edges, colours")).arrange(DOWN, buff=.05)
        hi_t = VGroup(text("high-level", Size.CAPTION, C.text), label("objects, meaning")).arrange(DOWN, buff=.05)
        self.heads = VGroup(lo_t, hi_t)
        self.icons = Group()
        if icons:
            lo_i = mosaic(image, 7, .58)
            hi_i = Group(tile(image, .58, ORIGIN, TRUE, 2), label(rf"``{word}''", C.text).scale(.8))
            hi_i[1].next_to(hi_i[0], RIGHT, buff=.1)
            self.icons = Group(lo_i, hi_i)
        for k, (t_, p) in enumerate(zip(self.heads, self.panels)):
            row = Group(self.icons[k], t_).arrange(RIGHT, buff=.3) if icons else Group(t_)
            row.next_to(p, UP, buff=.16)
        self.dots, self.arrows = {}, VGroup()
        self.marks = VGroup()
        self.add(self.panels, self.tracks, self.roof, self.floor, self.ends, self.names, self.heads, self.icons)

    def y(self, i, v):
        f = (v - self.T["chance"][i]) / (self.T["true"][i] - self.T["chance"][i])
        return self.y0 + (self.y1 - self.y0) * float(np.clip(f, -.05, 1))

    def pos(self, method, i):
        return P(self.xs[i], self.y(i, self.T[method][i]))

    def build(self, run=1.2):
        return [FadeIn(self.panels, rate_func=late(0, .5)), Create(self.tracks, lag_ratio=.08, rate_func=late(.1, .7)),
                Create(self.roof, rate_func=late(.3, .8)), Create(self.floor, rate_func=late(.3, .8)),
                FadeIn(self.ends, rate_func=late(.5)), FadeIn(self.names, rate_func=late(.4)),
                FadeIn(self.heads, shift=.1 * DOWN, rate_func=late(.3, .8)), FadeIn(self.icons, scale=.8, rate_func=late(.4, .9))]

    def place(self, method, color, lag=.08):
        d = VGroup(*[marker(self.pos(method, i), color, r=.105) for i in range(8)])
        self.dots[method] = d
        return [LaggedStart(*[FadeIn(m, scale=.4) for m in d], lag_ratio=lag)]

    def go(self, a, b, color, lanes=range(8), keep=.35):
        """Each dot of ``a`` (in ``lanes``) slides to ``b``: an arrow grows from the old place, the old dot stays faint."""
        lanes = list(lanes)
        nd = self.dots.get(b) or VGroup(*[marker(self.pos(b, i), color, r=.105) for i in range(8)])
        self.dots[b] = nd
        an = []
        for i in lanes:
            p0, p1 = self.pos(a, i), self.pos(b, i)
            if abs(p1[1] - p0[1]) > .16:
                ar = Arrow(p0, p1, buff=.1, color=color, stroke_width=5, tip_shape=StealthTip, tip_length=.2,
                           max_tip_length_to_length_ratio=.6, max_stroke_width_to_length_ratio=99).set_z_index(4)
                self.arrows.add(ar)
                an.append(GrowArrow(ar))
            an.append(TransformFromCopy(self.dots[a][i], nd[i]))
            an.append(self.dots[a][i].animate.set_fill(opacity=keep).set_stroke(opacity=keep))
        return an

    def verdict(self, i, kind, color):
        """Above lane i: a check (better in every subject), = (no change) or an arrow down (worse)."""
        x = self.xs[i]
        if kind == "check":
            m = CheckMark(.26)
            m[0].set_fill(color, 1)
        else:
            m = math({"same": "=", "down": r"\downarrow"}[kind], Size.CAPTION, color)
        m.move_to(P(x, self.y1 + .2))
        self.marks.add(m)
        return [FadeIn(m, scale=.5), self.names[i].animate.set_color(color)]


def method_key(items, center=None, s=1.0):
    """The colours of the methods, as the vectors are drawn in the spaces: a short arrow and its name, side by side.
    ``items``: (colour, name) pairs. Sits low on the screen, small, in the muted text colour."""
    g = VGroup()
    for col, name in items:
        a = Arrow(ORIGIN, .42 * s * RIGHT + .16 * s * UP, buff=0, color=col, stroke_width=4.5, tip_shape=StealthTip,
                  tip_length=.15 * s, max_tip_length_to_length_ratio=.5, max_stroke_width_to_length_ratio=99)
        g.add(VGroup(a, label(name, C.muted).scale(.95 * s)).arrange(RIGHT, buff=.14))
    g.arrange(RIGHT, buff=.45)
    sep = Line(LEFT, RIGHT).set_stroke(C.line, 1, .6).set_width(g.width + .3).next_to(g, UP, buff=.12)
    key = VGroup(sep, g)
    key.move_to(center if center is not None else P(0, -3.72))
    key.set_z_index(20)
    return key


KEY_PM = [(PLAIN, "plain vector (encoder)"), (MLP, "after our MLP")]
