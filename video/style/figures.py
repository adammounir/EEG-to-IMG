"""Pieces of the figures: photos, 3-D layers, windows, links and arrows.

The three videos and the boards of the charter are built with these pieces, so that they always
look the same. The EEG is simulated and the weights are untrained: nothing here is a result.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from manim import *  # noqa: F403
from PIL import Image as PImage
from PIL import ImageOps

from .theme import C, Size, ramp_array, text

__all__ = [
    "P", "ASSETS", "mix", "cmap", "lines", "arrow", "curved", "elbow", "snowflake", "frozen_tag", "baseline",
    "simulate_eeg", "norm", "cnn_maps", "tokens_of", "dino_maps",
    "Img", "Photo", "Reveal", "Vol", "Tokens", "layered", "beam", "patch", "photo_frame",
]

ASSETS = Path(__file__).resolve().parents[1] / "assets"
THIN = 2.2
P = lambda x, y: np.array([x, y, 0.0])
K = np.array([0.5, 0.36, 0.0])  # depth direction
mix = lambda c, t: interpolate_color(ManimColor(C.bg), ManimColor(c), t)
cmap = lambda c: [str(mix(c, .12).to_hex()), c, C.text]



# ----------------------------------------------------------------------------- text and arrows
def lines(*rows, size=Size.STEP, side=LEFT):
    """A short sentence on one or several lines."""
    return VGroup(*[text(r, size) for r in rows]).arrange(DOWN, buff=.16, aligned_edge=side)


def baseline(m, y, first=0):
    """Put the baseline at height y, read on glyph ``first`` (1 when the text starts with a p)."""
    return m.shift(UP * (y - m.family_members_with_points()[first].get_bottom()[1]))


def arrow(a, b, color=C.text, width=THIN, buff=0.14, tip=0.155):
    return Arrow(a, b, color=color, stroke_width=width, buff=buff, tip_shape=StealthTip,
                 tip_length=tip, max_tip_length_to_length_ratio=1, max_stroke_width_to_length_ratio=99)


def curved(a, b, angle, color=C.text, width=THIN, tip=0.155):
    arc = ArcBetweenPoints(a, b, angle=angle, color=color, stroke_width=width)
    arc.add_tip(tip_shape=StealthTip, tip_length=tip)
    return arc


def elbow(a, b, color):
    """Right-angle arrow: horizontal, then vertical."""
    c = P(b[0], a[1])
    line = VMobject(stroke_color=color, stroke_width=3.2).set_points_as_corners([a, c, b])
    line.joint_type = LineJointType.MITER
    tip = StealthTip(length=.16, color=color, fill_opacity=1).rotate(angle_of_vector(b - c))
    tip.shift(b - tip.tip_point) if np.linalg.norm(tip.tip_point - b) > 1e-6 else None
    g = VGroup(line, tip); g.line, g.tip = line, tip
    return g


def snowflake(r=0.15, color=C.frozen, width=2):
    g = VGroup()
    for k in range(6):
        a = k * PI / 3 + PI / 6
        u = P(np.cos(a), np.sin(a))
        g.add(Line(ORIGIN, r * u))
        for s in (1, -1):
            v = P(np.cos(a + s * PI / 3.4), np.sin(a + s * PI / 3.4))
            g.add(Line(0.55 * r * u, 0.55 * r * u + 0.36 * r * v))
    return g.set_stroke(color, width)


def frozen_tag(size=Size.LABEL):
    return VGroup(snowflake(), text("frozen", size, C.frozen)).arrange(RIGHT, buff=0.12)


# ----------------------------------------------------------------------- data and real operations
def simulate_eeg(n=64, seed=5):
    """Synthetic trial, 0 to 1 s after onset, 120 Hz. Shape inspired by the ERP described in the
    Alljoined paper: rise after 150 ms, peak at 250-300 ms, sustained until 500 ms, then a dip.
    The next photo appears at 600-650 ms and triggers its own response."""
    rng = np.random.default_rng(seed)
    t = np.arange(120) / 120
    f = rng.normal(size=(n, 61, 2)) @ [1, 1j] / np.maximum(np.arange(61), 1) ** .9
    noise = np.fft.irfft(f, n=120, axis=1)
    if n > 16:
        k = np.hanning(7) / np.hanning(7).sum()
        noise = np.apply_along_axis(np.convolve, 0, noise, k, mode="same")
    noise /= noise.std()
    g = lambda m, s: np.exp(-.5 * ((t - m) / s) ** 2)
    one = lambda o: -.7 * g(o + .11, .02) + 2.4 * g(o + .27, .045) + 1.3 * g(o + .42, .06) - .9 * g(o + .54, .03)
    pos = np.linspace(0, 1, n)[:, None]
    gain = .2 + np.exp(-.5 * ((pos - .72) / .22) ** 2)
    x = .55 * noise + .35 * np.sin(2 * np.pi * 10 * t + 3 * pos) + gain * (one(0) + .9 * one(.625) * (t > .6))
    return x / x.std()


def norm(a):
    lo, hi = np.percentile(a, [2, 98])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def cnn_maps(X, seed=0):
    """Same operations as ShallowCNN, with untrained smooth filters."""
    rng = np.random.default_rng(seed)
    s = np.arange(25) - 12
    filt = [np.exp(-.5 * (s / 5) ** 2) * np.cos(2 * np.pi * f * s / 120 + p)
            for f, p in zip(np.linspace(2, 30, 40), rng.uniform(0, 6.28, 40))]
    v1 = np.stack([[np.correlate(ch, w, "valid") for ch in X] for w in filt])          # 40 x 64 x 96
    sp = np.stack([np.convolve(rng.normal(size=74), np.hanning(11), "valid") for _ in range(40)])
    v2 = np.einsum("fet,fe->ft", v1, sp)                                               # 40 x 96
    v2 = (v2 - v2.mean(1, keepdims=True)) / v2.std(1, keepdims=True)
    elu = np.where(v2 > 0, v2, np.exp(np.minimum(v2, 0)) - 1)
    v3 = np.stack([elu[:, i * 5:i * 5 + 25].mean(1) for i in range(15)], 1)            # 40 x 15
    return v1, v2, v3


def tokens_of(P0, dim, seed, layers=2):
    """Linear projection then attention layers, untrained weights. Returns tokens and attentions."""
    rng = np.random.default_rng(seed)
    T = P0 @ rng.normal(size=(P0.shape[1], dim)); T = (T - T.mean()) / T.std()
    out, att = [T], []
    for _ in range(layers):
        A = np.stack([rng.dirichlet(np.full(len(T), .55)) for _ in T])
        T = .45 * T + A @ T @ rng.normal(size=(dim, dim)) / dim ** .5
        T = (T - T.mean()) / T.std()
        out.append(T); att.append(A)
    return out, att


def dino_maps(src, N=6):
    """Patches of a photo, then attention layers with untrained weights."""
    im = np.array(src.convert("L").resize((60, 60), PImage.LANCZOS)) / 255.
    pix = im.reshape(N, 60 // N, N, 60 // N).transpose(0, 2, 1, 3).reshape(N * N, -1)
    gy, gx = np.mgrid[0:N, 0:N] / (N - 1)  # every patch also knows its position, as in a ViT
    pix = np.hstack([pix, 1.2 * gx.reshape(-1, 1), 1.2 * gy.reshape(-1, 1)])
    return tokens_of(pix + .02, 8, 4, layers=2)


# ----------------------------------------------------------------------- pictures on faces
class Img(ImageMobject):
    """Image pinned on four points (UL, UR, DL, DR)."""

    def __init__(self, values, stops, corners):
        super().__init__(ramp_array(values, stops))
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        self.pin(corners)

    def pin(self, corners):
        self.points = np.array(corners, dtype=float)
        return self


class Photo(ImageMobject):
    """Real photo (COCO, CC BY, see assets/CREDITS.md) cropped to a square, pinned on four points."""

    def __init__(self, name="zebra", size=1.25, center=ORIGIN):
        src = PImage.open(ASSETS / f"coco/{name}.jpg").convert("RGB")
        self.src = ImageOps.fit(src, (480, 480), PImage.LANCZOS)
        super().__init__(np.array(self.src.resize((360, 360), PImage.LANCZOS)))
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        self.place(size, center)

    def place(self, size, center):
        x, y, h = center[0], center[1], size / 2
        self.points = np.array([P(x - h, y + h), P(x + h, y + h), P(x - h, y - h), P(x + h, y - h)], dtype=float)
        return self

    def pin(self, corners):
        self.points = np.array(corners, dtype=float)
        return self


class Reveal(Animation):
    """Show an image column by column, as the window slides over the previous layer."""

    def __init__(self, img, **kw):
        self.full = img.pixel_array.copy()
        super().__init__(img, **kw)

    def interpolate_mobject(self, alpha):
        a = self.rate_func(alpha)
        n = self.full.shape[1]
        self.mobject.pixel_array = self.full.copy()
        self.mobject.pixel_array[:, int(round(a * n)):, 3] = 0


class Vol(Group):
    """Oblique box. ``maps`` cuts the thickness (feature maps), ``rows``/``cols`` the neurons."""

    def __init__(self, x, y, w, h, d, color, maps=0, rows=0, cols=0, base=.42, values=None, stops=None, on="side"):
        super().__init__()
        self.o, self.w, self.h, self.k, self.color_ = P(x, y - h / 2) - K * d / 2 * [0, 1, 0], w, h, K * d, color
        f = lambda pts, t: Polygon(*pts, stroke_width=0).set_fill(mix(color, t), 1)
        S, T, F = self.side, self.top, self.front
        self.faces = VGroup(f([T(0, 0), T(1, 0), T(1, 1), T(0, 1)], base + .25),
                            f([S(0, 0), S(1, 0), S(1, 1), S(0, 1)], base - .2),
                            f([F(0, 0), F(1, 0), F(1, 1), F(0, 1)], base))
        self.img = None
        if values is not None:
            c = [S(0, 1), S(1, 1), S(0, 0), S(1, 0)] if on == "side" else [T(0, 0), T(0, 1), T(1, 0), T(1, 1)]
            self.img = Img(values, stops or cmap(color), c)
        cut = VGroup()
        for i in range(1, maps):
            cut.add(Line(F(i / maps, 0), F(i / maps, 1)), Line(T(i / maps, 0), T(i / maps, 1)))
        cut.set_stroke(mix(color, 1), 1.1, .85)
        neu = VGroup()
        for i in range(1, rows):
            neu.add(Line(S(0, i / rows), S(1, i / rows)), Line(F(0, i / rows), F(1, i / rows)))
        for i in range(1, cols):
            neu.add(Line(S(i / cols, 0), S(i / cols, 1)), Line(T(0, i / cols), T(1, i / cols)))
        neu.set_stroke(C.bg, .9, .55)
        e = lambda *p: VMobject().set_points_as_corners(p)
        self.edges = VGroup(e(F(0, 0), F(1, 0), F(1, 1), F(0, 1), F(0, 0)), e(F(0, 1), T(0, 1), T(1, 1), F(1, 1)),
                            e(F(1, 0), S(1, 0), S(1, 1))).set_stroke(mix(color, 1), 1.5)
        for m in self.edges:
            m.joint_type = LineJointType.ROUND
        self.lines = VGroup(neu, cut, self.edges)
        self.add(self.faces, *([self.img] if self.img else []), self.lines)

    def front(self, u, v): return self.o + P(u * self.w, v * self.h)
    def side(self, t, v): return self.o + P(self.w, v * self.h) + self.k * t
    def top(self, u, t): return self.o + P(u * self.w, self.h) + self.k * t
    @property
    def shell(self): return Group(self.faces, self.lines)


class Tokens(Group):
    """n slabs one behind the other, one slab per token, ``rows`` neurons each."""

    def __init__(self, x, y, w, h, d, color, values, stops=None, rows=8, fill=.62, n=10):
        super().__init__()
        self.slabs = []
        for i in reversed(range(n)):
            off = K * d * (i + (1 - fill) / 2) / n
            s = Vol(0, 0, w, h, d * fill / n, color, rows=rows, base=.5, values=values[i], stops=stops)
            s.o = None
            s = Vol(x + off[0], y + off[1] - K[1] * d / 2 + K[1] * d * fill / n / 2, w, h, d * fill / n, color,
                    rows=rows, base=.5, values=values[i], stops=stops)
            self.slabs.insert(0, s); self.add(s)

    def at(self, i, v=.5): return self.slabs[i].side(.5, v)
    def outline(self, i, **kw):
        s = self.slabs[i]
        return Polygon(s.side(0, 0), s.side(1, 0), s.side(1, 1), s.side(0, 1), **kw)


def beam(corners, dst, color=C.text, width=1.5):
    """The window read in one layer, and the single neuron it feeds in the next one."""
    win = Polygon(*corners, stroke_color=color, stroke_width=2.4).set_fill(color, .22)
    ls = VGroup(*[Line(c, dst) for c in corners]).set_stroke(color, width, .75)
    return VGroup(ls, win, Dot(dst, .05, color=color)).set_z_index(5)


def patch(face, t0, t1, v0, v1):
    return [face(t0, v0), face(t1, v0), face(t1, v1), face(t0, v1)]


def layered(v, base):
    """Keeps the faces, image and lines of one box together when boxes overlap."""
    v.faces.set_z_index(base); v.img.set_z_index(base + .1); v.lines.set_z_index(base + .2)
    return v


def photo_frame(photo, color, width=7., grow=.04):
    """Frame around a photo: C.eeg = predicted image, C.correct = image really seen."""
    side = np.linalg.norm(photo.points[1] - photo.points[0]) + grow
    return Square(side, stroke_color=color, stroke_width=width).move_to(photo.points.mean(0)).set_z_index(30)
