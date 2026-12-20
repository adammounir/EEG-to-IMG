"""Shared pieces of the final video: timing on the voice, colours of the methods, real images, charts.

Every block of the script V2 is one scene. A scene starts when its voice starts and lasts until the
next block starts, so the scenes put end to end match ``audio/out_v2/soundtrack.wav``. Animations are
placed on the words of the voice with ``self.at("words")``: the times come from Whisper, run on the
assembled audio (``cues/<block>.json``), so they follow any new cut of the audio.

Every number drawn here is from the report (docs/report on the julien branch) or from
results/experiments/E16-*.  Clouds of points and vectors are illustrations and say so.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # video/
sys.path.insert(0, str(ROOT))

from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

HERE = Path(__file__).resolve().parent
CUES = HERE / "cues"
REPORT = ASSETS / "report"

# One colour = one method, in every block. The Transformer is not in the final video, so its pink
# goes to our correction. Snapping averages real image vectors: it wears the image colour.
PLAIN = C.eeg          # plain vector, from the encoder
MLP = C.transformer    # our correction
SNAP = C.image         # snapping, real training vectors
TRUE = C.correct       # the image really seen, its true vector
OTHER = C.frozen       # other baselines (ridge, prior, mean subtraction)


# ------------------------------------------------------------------------------------- timing
def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9%.\-]", "", word.lower()).strip(".-")


class Sync(VideoScene):
    """Scene timed on the voice of one block."""

    BLOCK = ""

    def setup(self):
        super().setup()
        spans = json.loads((CUES / "blocks.json").read_text())[self.BLOCK]
        self.length = spans["scene_end"] - spans["scene_start"]
        offset = spans["start"] - spans["scene_start"]
        path = CUES / f"{self.BLOCK}.json"
        words = json.loads(path.read_text()) if path.exists() else []
        self.words = [(t + offset, _norm(w)) for t, w in words]

    def T(self, phrase: str, n: int = 0) -> float:
        """Time, in this scene, of the first word of ``phrase`` (its n-th occurrence)."""
        toks = [_norm(x) for x in phrase.split()]
        W = [w for _, w in self.words]
        hits = [i for i in range(len(W) - len(toks) + 1) if W[i:i + len(toks)] == toks]
        if len(hits) <= n:
            raise KeyError(f"{self.BLOCK}: {phrase!r} not in the voice")
        return self.words[hits[n]][0]

    def at(self, cue, d: float = 0.0, n: int = 0) -> None:
        """Wait until the voice says ``cue`` (a phrase or a time in seconds), plus ``d``."""
        t = (cue if isinstance(cue, (int, float)) else self.T(cue, n)) + d
        now = self.renderer.time
        if t > now + 1e-3:
            self.wait(t - now)
        elif now - t > 0.15:
            print(f"[sync] {self.BLOCK}: {now - t:.2f} s late at {cue!r}", file=sys.stderr)

    def finish(self) -> None:
        """Fade out in the silence before the next block, then wait for it."""
        self.at(self.length - 0.75)
        if self.mobjects:
            self.play(FadeOut(Group(*self.mobjects)), run_time=0.6)
        self.at(self.length)


# ------------------------------------------------------------------------------------- images
def tile(name: str, size: float, center=ORIGIN, frame: str | None = None, width: float = 4.0):
    """Real image of the report (THINGS-EEG2 subject 4 or Alljoined-1, seen or generated)."""
    im = ImageMobject(str(REPORT / f"{name}.png"))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    im.scale_to_fit_height(size).move_to(center)
    if frame is None:
        return im
    border = Square(size + 0.03, stroke_color=frame, stroke_width=width).move_to(center)
    return Group(im, border)


def tag(content: str = "illustration") -> Tex:
    """Nothing on screen: Adam wants no "illustration" / "simulated" labels in any part (19 Dec). Kept, invisible,
    so that the scenes that still call it work; do not use it in new code."""
    return text(rf"\textit{{{content}}}", Size.LABEL, C.muted).set_opacity(0)


TEAM = ASSETS / "team"


def logo(name: str, height: float) -> Mobject:
    """An institution's logo, all white (sources and licences: assets/team/prepare.py)."""
    if name == "icm":
        m = ImageMobject(str(TEAM / "icm_white.png"))
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    else:
        m = SVGMobject(str(TEAM / "raw" / f"{name}.svg"))
        if name == "kcl":
            m.remove(m[0])                       # the red box: keep the letters
        m.set_fill(WHITE, 1).set_stroke(width=0)
    return m.scale_to_fit_height(height)


def paper(height: float) -> ImageMobject:
    """First page of Adam's paper (arXiv 2609.33880), title to Figure 1."""
    m = ImageMobject(str(TEAM / "paper_p1.png"))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    return m.scale_to_fit_height(height)


def label(content: str, color: str | None = None, size: float = Size.LABEL) -> Tex:
    return text(content, size, color or C.muted)


# ------------------------------------------------------------------------------------- charts
class Axis:
    """Maps a value to a position along a segment."""

    def __init__(self, lo, hi, a, b):
        self.lo, self.hi, self.a, self.b = lo, hi, np.array(a, float), np.array(b, float)

    def __call__(self, v):
        return self.a + (self.b - self.a) * (v - self.lo) / (self.hi - self.lo)


def bar(axis: Axis, v0: float, v1: float, y: float, color: str, h: float = 0.36):
    """Horizontal bar from value v0 to v1 at height y."""
    x0, x1 = axis(v0)[0], axis(v1)[0]
    r = Rectangle(width=max(x1 - x0, 1e-3), height=h, stroke_width=0, fill_color=color, fill_opacity=1)
    return r.move_to([(x0 + x1) / 2, y, 0])


def grow(r: Mobject, run_time: float = Time.MOVE):
    """Grow a bar from its left edge."""
    return GrowFromEdge(r, LEFT, run_time=run_time, rate_func=Ease.ENTER)


def value(v: float, fmt: str = "{:.3f}", color: str | None = None, size: float = Size.CAPTION) -> Tex:
    return text(fmt.format(v), size, color or C.text)


def gauge(lo: float, hi: float, x0: float, x1: float, y: float, ticks, size: float = Size.LABEL):
    """Thin axis with a few ticks and their labels, under a chart."""
    ax = Axis(lo, hi, [x0, y, 0], [x1, y, 0])
    g = VGroup(Line(ax(lo), ax(hi), color=C.line, stroke_width=Stroke.THIN))
    for t, name in ticks:
        g.add(Line(ax(t), ax(t) + 0.1 * DOWN, color=C.line, stroke_width=Stroke.THIN))
        g.add(text(name, size, C.muted).next_to(ax(t), DOWN, buff=0.17))
    return ax, g


def marker(point, color: str, r: float = 0.11, ring: bool = False):
    d = Circle(r, stroke_color=color, stroke_width=3.5, fill_color=C.bg if ring else color, fill_opacity=1)
    return d.move_to(point).set_z_index(5)


def box(name: str, color: str, w: float = 2.1, h: float = 1.0, frozen: bool = False, sub: str | None = None):
    """Flat module of the pipeline, with its name, and the frozen tag under it."""
    r = RoundedRectangle(width=w, height=h, corner_radius=Layout.CORNER, stroke_color=color,
                         stroke_width=Stroke.NORMAL, fill_color=mix(color, .18), fill_opacity=1)
    t = text(name, Size.CAPTION, C.text)
    g = VGroup(r, t)
    if sub:
        s = text(sub, Size.LABEL, C.muted)
        VGroup(t, s).arrange(DOWN, buff=0.08).move_to(r)
        g.add(s)
    if frozen:
        g.add(frozen_tag().next_to(r, DOWN, buff=0.15))
    g.rect = r
    return g


def at_rect(g, point):
    """Move a ``box`` so that its rectangle (not its frozen tag) is centred on ``point``."""
    return g.shift(point - g.rect.get_center())


def vec(color: str, h: float = 1.3, rows: int = 10, center=ORIGIN, seed: int = 0):
    """A vector drawn as a thin 3-D column (as in the charter)."""
    vals = np.random.default_rng(seed).uniform(.15, 1, (rows, 1))
    v = Vol(0, 0, .2, h, .3, color, rows=rows, values=vals)
    return v.move_to(center)


def eeg_trace(width: float = 2.4, height: float = 1.0, n: int = 6, seed: int = 5, color: str = C.eeg):
    """A few lines of simulated EEG."""
    X = simulate_eeg(n=n, seed=seed)
    t = np.linspace(-width / 2, width / 2, X.shape[1])
    g = VGroup()
    for i in range(n):
        y = height / 2 - i * height / (n - 1)
        pts = [[t[k], y + 0.09 * X[i, k], 0] for k in range(len(t))]
        g.add(VMobject(stroke_color=color, stroke_width=1.6).set_points_smoothly(pts))
    return g


def lock(h: float = 0.42, color: str = C.muted):
    """Padlock: the test images stay closed."""
    body = RoundedRectangle(width=h * .9, height=h * .62, corner_radius=h * .08, stroke_width=0,
                            fill_color=color, fill_opacity=1)
    shackle = Arc(h * .27, 0, PI, stroke_color=color, stroke_width=h * 9).next_to(body, UP, buff=-h * .02)
    return VGroup(shackle, body)


class Pipeline(Group):
    """EEG -> encoder -> plain vector -> [MLP -> corrected vector] -> generator -> image.

    Built with the MLP in place; ``plain()`` gives the version without it (a long arrow).
    """

    def __init__(self, y: float = 0.0, image: str = "things_jelly_beans", scale: float = 1.0):
        super().__init__()
        p = lambda x: P(x, y)
        self.eeg = eeg_trace(1.25, 0.9, n=5).move_to(p(-6.0))
        self.enc = at_rect(box("Encoder", PLAIN, w=1.9, h=0.95, frozen=True), p(-3.75))
        self.v0 = vec(PLAIN, 1.1, center=p(-2.05), seed=1)
        self.mlp = at_rect(box("MLP", MLP, w=1.45, h=0.95), p(-0.55))
        self.v1 = vec(MLP, 1.1, center=p(0.95), seed=2)
        self.gen = at_rect(box("Generator", OTHER, w=2.1, h=0.95, frozen=True), p(2.95))
        self.img0 = tile(f"{image}_plain", 1.45, p(5.55), PLAIN)
        self.img1 = tile(f"{image}_mlp", 1.45, p(5.55), MLP)
        a = lambda x0, x1: arrow(p(x0), p(x1), C.muted)
        self.a_eeg = a(-5.3, -4.72)
        self.a_enc = a(-2.78, -2.25)
        self.a_long = a(-1.85, 1.88)
        self.a_mlp = (a(-1.85, -1.3), a(0.2, 0.72), a(1.25, 1.88))
        self.a_gen = a(4.02, 4.8)
        self.add(self.eeg, self.a_eeg, self.enc, self.a_enc, self.v0, self.gen, self.a_gen)
        if scale != 1:
            self.scale(scale)

    def base(self):
        return Group(self.eeg, self.a_eeg, self.enc, self.a_enc, self.v0, self.a_long, self.gen, self.a_gen, self.img0)

    def with_mlp(self):
        return Group(self.eeg, self.a_eeg, self.enc, self.a_enc, self.v0, *self.a_mlp, self.mlp, self.v1,
                     self.gen, self.a_gen, self.img1)


# ------------------------------------------------------------------------------------- 3-D brain
from style.brain import Brain  # noqa: E402
from style.scalp import XY as _EEG_XY  # noqa: E402

_GL: dict = {}   # one GPU renderer per size in pixels (kept outside the mobject: mobjects are deep-copied)


class Brain3D(ImageMobject):
    """The 3-D cortex of the charter (fsaverage5), lobes in their colours, turning one way only.

    The angle follows the scene clock, so the brain keeps turning during waits and fades. Its opacity
    is held in ``op`` (an image's own opacity would also show its transparent square).
    ``lit`` (0..1) lights the lobes; ``dots`` are the electrodes, on the side facing us.
    """

    SPEED = 20.0      # degrees per second, always the same way
    PITCH, ZOOM = 14.0, 0.88   # small enough that no angle leaves the square

    def __init__(self, scene, height: float, center, lit: float = 1.0, yaw: float = -60.0,
                 electrodes: bool = True, dot: float | None = None):
        px = int(round(height * config.pixel_height / config.frame_height))
        if px not in _GL:
            _GL[px] = Brain(px, {k: np.array(ManimColor(c).to_rgb()) for k, c in LOBES.items()})
        super().__init__(np.zeros((px, px, 4), "u1"))
        self.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        self.set_height(height).move_to(center)
        self.px, self.yaw0, self.t0, self.op = px, yaw, scene.renderer.time, 1.0
        self.lit, self.show = ValueTracker(lit), ValueTracker(1.0)
        gl = _GL[px]
        mm = gl.mm
        self.mid = (mm.max(0) + mm.min(0)) / 2
        o = np.array([0., -18., 8.])                       # about the middle of the head, in mm
        th, ph = np.linalg.norm(_EEG_XY, axis=1) * PI / 2, np.arctan2(_EEG_XY[:, 1], _EEG_XY[:, 0])
        d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
        r = ((mm - o) @ d.T).max(0) + 7.                   # just outside the cortex, in each direction
        self.el = (o + d * r[:, None] - self.mid) / 88.     # same units as the renderer
        self.dots = VGroup(*[Dot(radius=dot or height * .013, color=C.eeg) for _ in self.el]) if electrodes else VGroup()
        self.draw(self.t0)
        # always redrawn: an invisible brain must clear its pixels, or the last full-opacity frame
        # (the one drawn here, at op 1) shows for one frame when a FadeIn starts at op 0
        scene.add_updater(lambda dt, b=self: b.draw(scene.renderer.time))
        # an updater of its own (empty) makes Manim redraw the brain while other things animate,
        # instead of freezing it in the static background
        self.add_updater(lambda m, dt: None)
        self.dots.add_updater(lambda m, dt: None)

    def draw(self, t: float):
        if self.op <= 1e-3:              # hidden: nothing to render, nothing to show
            self.pixel_array[..., 3] = 0
            for d in self.dots:
                d.set_opacity(0)
            return
        gl, lv = _GL[self.px], self.lit.get_value()
        yaw = self.yaw0 + self.SPEED * (t - self.t0)
        im = gl.render({k: lv * v for k, v in (("occipital", 1.), ("temporal", .8), ("parietal", .7))}, yaw, self.PITCH, self.ZOOM)
        im[..., 3] = (im[..., 3] * self.op).astype("u1")
        self.pixel_array = im
        # electrodes: same rotation as the shader
        y, p = np.radians(yaw), np.radians(self.PITCH)
        eye = np.array([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)])
        rr = np.cross([0, 0, 1], eye); rr /= np.linalg.norm(rr); u = np.cross(eye, rr)
        w = self.el @ np.array([rr, u, eye]).T
        c, h = self.get_center(), self.height / 2
        n, sh = len(self.dots), self.show.get_value()
        for k, (dt_, (x, yy, z)) in enumerate(zip(self.dots, w)):
            dt_.move_to(c + h * self.ZOOM * (x * RIGHT + yy * UP))
            on = np.clip((sh * (n + 8) - k) / 8, 0, 1)
            dt_.set_opacity(self.op * on * float(np.clip(z * 6 + .3, 0, 1)))

    # fades act on ``op``, never on the pixels
    def set_opacity(self, alpha, family=True):
        self.op = float(alpha)
        return self

    def fade(self, darkness=.5, family=True):
        return self.set_opacity(1 - darkness)

    def interpolate_color(self, m1, m2, alpha):
        self.op = m1.op + (m2.op - m1.op) * alpha
        return self


def brain3d(scene, height: float, center, **kw) -> Group:
    """The rotating brain and its electrodes, as one group to fade and move."""
    b = Brain3D(scene, height, center, **kw)
    g = Group(b, b.dots)
    g.brain = b
    return g
