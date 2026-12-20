"""Act 2 of report/narrative.md: link 1, the signal (E3 occlusion maps).

The values are real: normalised drop when one scalp region or one 100 ms window is swapped with
another image's EEG, mean over the 10 subjects of THINGS-EEG2 (results/experiments/E3-maps.md on
the julien branch). Regions follow occlusion.py (10-10 name prefix). The head layout is the 64
BioSemi positions of style/scalp.py; THINGS-EEG2's 63 channels use the same names and regions.

    manim -qh scenes/signal.py Signal
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403
from style.brain import Brain  # noqa: E402
from style.scalp import NAMES, XY  # noqa: E402

PREFIX = {"Fp": "prefrontal", "AF": "prefrontal", "F": "frontal", "FC": "fronto-central", "FT": "temporal",
          "T": "temporal", "TP": "temporal", "C": "central", "CP": "centro-parietal", "P": "parietal",
          "PO": "parieto-occipital", "O": "occipital", "I": "occipital"}
# (encoder, generated image), E3-maps.md
DROP = {"parieto-occipital": (0.80, 0.86), "occipital": (0.85, 0.79), "parietal": (0.77, 0.78),
        "temporal": (0.37, 0.39), "centro-parietal": (0.20, 0.12), "central": (0.09, 0.03),
        "fronto-central": (0.04, -0.09), "frontal": (0.04, -0.04), "prefrontal": (0.02, -0.02)}
WINDOWS_MS = [50, 150, 250, 350, 450, 550]  # centres of the 100 ms windows, 0-600 ms
TIME_DROP = [(0.02, -0.01), (0.28, 0.19), (0.31, 0.16), (0.20, 0.18), (0.12, 0.08), (0.09, -0.00)]
REGION = [PREFIX[n.rstrip("0123456789z")] for n in NAMES]
VMAX = 0.9


rgb = lambda c: np.array(ManimColor(c).to_rgb())


def project(brain, values, width=0.2):
    """Scalp map (one value per electrode) seen on the cortex below it.

    Each vertex takes the scalp value straight above it: its direction from the centre of the head,
    in the same azimuthal projection as the electrode layout (1 = level of the ears).
    """
    d = brain.mm - [0, -18, 5]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = np.arccos(np.clip(d[:, 2], -1, 1)) / (PI / 2)
    phi = np.arctan2(d[:, 1], d[:, 0])
    xy = np.stack([r * np.cos(phi), r * np.sin(phi)], 1)
    k = lambda a, b: np.exp(-.5 * ((a[:, None] - b[None]) ** 2).sum(-1) / (2 * width) ** 2)
    w = np.linalg.solve(k(XY, XY) + .02 * np.eye(len(XY)), np.asarray(values, float))
    return np.clip(k(xy, XY) @ w / VMAX, 0, 1)


class BrainView:
    """A 3-D cortex coloured by one map, drawn by an updater so that it can turn."""

    def __init__(self, values, colour, centre, size, yaw):
        H = config.pixel_height / config.frame_height
        self.brain = Brain(int(size * H), {"occipital": rgb(colour), "temporal": rgb(colour), "parietal": rgb(colour)})
        zero = np.zeros(len(self.brain.mm))
        self.brain.blobs = {"occipital": project(self.brain, values), "temporal": zero, "parietal": zero}
        self.level, self.yaw, self.fade = ValueTracker(0), ValueTracker(yaw), ValueTracker(0)
        self.centre, self.size = centre, size
        self.img = ImageMobject(np.zeros((8, 8, 4), "u1")).add_updater(self.draw)

    def draw(self, m):
        o = self.fade.get_value()
        if o <= 0:
            m.pixel_array = np.zeros((8, 8, 4), "u1")
        else:
            px = self.brain.render({"occipital": self.level.get_value()}, self.yaw.get_value(), 14, 1.1)
            px[..., 3] = (px[..., 3] * o).astype("u1")
            m.pixel_array = px
        c, h = self.centre, self.size / 2
        m.points = np.array([c + P(-h, h), c + P(h, h), c + P(-h, -h), c + P(h, -h)])


class Signal(VideoScene):
    def construct(self):
        title = place_title(text("Link 1: the signal", Size.SECTION, bold=True))
        tag = text(r"\textit{real maps, 10 subjects}", Size.LABEL, C.muted).to_corner(UR, buff=0.5).shift(DOWN * 0.08)

        # 1. the method: swap the back of the head with another image's EEG
        mask = [1.0 if r in ("parieto-occipital", "occipital") else 0.0 for r in REGION]
        one = BrainView([VMAX * m for m in mask], C.wrong, P(0, -0.1), 4.6, -40)
        self.add(one.img)
        self.play(enter(title), FadeIn(tag), one.fade.animate.set_value(1), run_time=Time.ENTER)
        self.play(one.yaw.animate.set_value(-20), run_time=1.2, rate_func=Ease.MOVE)
        cap = Caption("Swap one region with another image's EEG. How much is lost?")
        self.play(enter(cap), one.level.animate.set_value(1), one.yaw.animate.set_value(0), run_time=1.5)
        self.play(one.yaw.animate.set_value(15), run_time=Time.READ, rate_func=Ease.LINEAR)
        self.play(leave(cap), one.fade.animate.set_value(0), run_time=Time.ENTER)
        self.remove(one.img)

        # 2. the two maps, real values, two brains turning together
        cl, cr = P(-3.3, -0.25), P(3.3, -0.25)
        enc = BrainView([DROP[x][0] for x in REGION], C.eeg, cl, 4.4, -60)
        gen = BrainView([DROP[x][1] for x in REGION], C.eeg, cr, 4.4, -60)
        lab_e = text("prediction", Size.CAPTION, C.cnn).move_to(P(cl[0], 2.25))
        lab_g = text("generated image", Size.CAPTION, C.image).move_to(P(cr[0], 2.25))
        key = VGroup(Dot(radius=0.09, color="#666B78"), text("nothing lost", Size.LABEL, C.muted),
                     Dot(radius=0.09, color=C.eeg), text("much lost", Size.LABEL, C.muted)).arrange(RIGHT, buff=0.15)
        key[2].shift(RIGHT * 0.3); key[3].shift(RIGHT * 0.3)
        key.move_to(P(0, -2.45))
        self.add(enc.img, gen.img)
        self.play(enc.fade.animate.set_value(1), gen.fade.animate.set_value(1), FadeIn(lab_e), FadeIn(lab_g),
                  enc.yaw.animate.set_value(-40), gen.yaw.animate.set_value(-40), run_time=Time.MOVE)
        self.play(enc.level.animate.set_value(0.75), gen.level.animate.set_value(0.75), FadeIn(key),
                  enc.yaw.animate.set_value(-15), gen.yaw.animate.set_value(-15), run_time=2.0)
        cap = Caption("Both rely on the back of the brain: the visual cortex.")
        self.play(enter(cap), enc.yaw.animate.set_value(10), gen.yaw.animate.set_value(10), run_time=Time.ENTER)
        self.play(enc.yaw.animate.set_value(45), gen.yaw.animate.set_value(45), run_time=3.5, rate_func=Ease.MOVE)
        self.play(leave(cap, lab_e, lab_g, key, title, tag), enc.fade.animate.set_value(0), gen.fade.animate.set_value(0))
        self.remove(enc.img, gen.img)

        # 3. time windows
        title2 = place_title(text("Link 1: the signal", Size.SECTION, bold=True))
        self.add(title2, tag)
        ax = Axes(x_range=[0, 600, 100], y_range=[-0.05, 0.35, 0.1], x_length=9, y_length=4.2,
                  axis_config={"color": C.line, "stroke_width": Stroke.NORMAL, "include_tip": False},
                  ).move_to(P(-0.3, -0.05))
        xl = VGroup(*[text(f"{t}", Size.LABEL, C.muted).next_to(ax.c2p(t, -0.05), DOWN, buff=0.15)
                      for t in range(0, 601, 100)])
        xt = text("ms after the image appears", Size.LABEL, C.muted).next_to(xl, DOWN, buff=0.15)
        band = Rectangle(width=ax.c2p(400, 0)[0] - ax.c2p(100, 0)[0], height=ax.y_length,
                         fill_color=C.text, fill_opacity=0.07, stroke_width=0)
        band.move_to(ax.c2p(250, 0.15))
        yt = text("lost when masked", Size.LABEL, C.muted).next_to(ax.c2p(0, 0.35), UP, buff=0.15)
        self.play(Create(ax), FadeIn(xl), FadeIn(xt), FadeIn(yt))
        curves = VGroup()
        for k, color, name in ((0, C.cnn, "prediction"), (1, C.image, "generated image")):
            pts = [ax.c2p(t, v[k]) for t, v in zip(WINDOWS_MS, TIME_DROP)]
            line = VMobject(stroke_color=color, stroke_width=Stroke.NORMAL).set_points_as_corners(pts)
            marks = VGroup(*[Dot(p, 0.07, color=color) for p in pts])
            end = text(name, Size.LABEL, color).next_to(pts[-1], RIGHT, buff=0.2).shift(UP * 0.22 * k)
            curves.add(VGroup(line, marks, end))
            self.play(Create(line), LaggedStart(*[FadeIn(m) for m in marks], lag_ratio=0.15), FadeIn(end),
                      run_time=1.6)
        self.play(FadeIn(band))
        cap = Caption("Both peak 100 to 400 ms after the image appears.")
        self.play(enter(cap))
        self.wait(Time.READ)
        cap2 = Caption("Same signal for both: the image is not lost here.")
        self.play(swap(cap, cap2))
        self.wait(Time.READ)
        self.play(leave(*self.mobjects))
