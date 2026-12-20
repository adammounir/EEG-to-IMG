"""Act 4 of report/narrative.md: link 3, the hand-off between the encoder and the generator.

The cloud of vectors is an illustration (2-D, made-up positions): it says so on screen. The
scores and the generated images are real (E2, E5, E6 on THINGS-EEG2, subject 4 for the images;
results/experiments/ on the julien branch).

    manim -qh scenes/handoff.py Handoff
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

RESULTS = ASSETS / "results"
CLOUD_CENTER = P(-1.4, -0.05)
K = 20  # neighbours averaged by snapping (E5)

# Real DINOv2 2-way scores, THINGS-EEG2, 10 subjects (narrative, acts 1 and 4).
SCORES = [("Plain prediction", 0.636, C.eeg), ("Snapping", 0.714, C.image),
          ("Learned correction", 0.724, C.text)]
COLUMNS = [7, 0, 4, 3]  # examples of subject 4, taken from E6-E7-sub4.jpg
ROWS = [("seen", "Seen"), ("plain", "Plain"), ("snap", "Snapped"), ("mlp", "Learned")]


def cloud(seed=2):
    """Three clusters of 2-D points standing for training-image vectors (illustration)."""
    rng = np.random.default_rng(seed)
    centers = {"animals": (-3.4, 0.45), "food": (2.3, 0.9), "objects": (-0.4, -1.35)}
    pts, names = [], {}
    for name, (x, y) in centers.items():
        pts.append(rng.normal([x, y], [0.62, 0.4], size=(55, 2)))
        names[name] = P(x, y + (1.15 if y > 0 else -1.15))
    return np.vstack(pts), names


class Handoff(VideoScene):
    def construct(self):
        self.caption = None
        self.cloud_part()
        self.scores_part()
        self.images_part()

    # ------------------------------------------------------------------ helpers
    def say(self, content, wait=Time.READ):
        new = Caption(content)
        if self.caption is None:
            self.play(enter(new))
        else:
            self.play(swap(self.caption, new))
        self.caption = new
        self.wait(wait)

    def clear(self):
        self.play(leave(*self.mobjects))
        self.caption = None

    # ------------------------------------------------------------------ 1. the cloud
    def cloud_part(self):
        title = place_title(text("Link 3: the hand-off", Size.SECTION, bold=True))
        tag = text(r"\textit{illustration, 2-D}", Size.LABEL, C.muted)
        tag.to_corner(UR, buff=0.5).shift(DOWN * 0.08)
        pts, names = cloud()
        dots = VGroup(*[Dot(P(x, y), 0.05, color=mix(C.image, 0.55)) for x, y in pts])
        labels = VGroup(*[text(n, Size.LABEL, C.muted).move_to(p) for n, p in names.items()])

        self.play(enter(title), FadeIn(tag))
        self.play(LaggedStart(*[FadeIn(d, scale=0.5) for d in dots], lag_ratio=0.01, run_time=2))
        self.play(FadeIn(labels))
        self.say(r"Each dot: a real \img{image vector}, what the generator was trained on.")

        # the seen image: a test image, so not one of the dots
        true = P(-3.05, 0.3)
        seen = VGroup(Circle(0.13, color=C.correct, stroke_width=Stroke.NORMAL).move_to(true),
                      Dot(true, 0.04, color=C.correct))
        seen_l = text("seen image", Size.LABEL).next_to(seen, DOWN, buff=0.12)
        seen_l.add_background_rectangle(C.bg, 0.85, buff=0.04)
        self.play(Create(seen[0]), FadeIn(seen[1]), FadeIn(seen_l))
        self.wait(Time.HOLD)

        # the prediction: right area, off the cloud
        z = P(-5.3, 2.0)
        pred = Dot(z, 0.11, color=C.eeg).set_z_index(5)
        pred_l = text("EEG prediction", Size.LABEL, C.eeg).next_to(pred, UP, buff=0.15)
        self.play(FadeIn(pred, scale=2), FadeIn(pred_l))
        self.say(r"The \eeg{prediction} lies off the cloud.")

        # snapping: 20 nearest neighbours, then their mean
        d = np.linalg.norm(pts - z[:2], axis=1)
        near = np.argsort(d)[:K]
        rays = VGroup(*[Line(z, dots[i].get_center(), stroke_width=1.2, color=C.eeg, stroke_opacity=0.5)
                        for i in near])
        hi = [dots[i].animate.set_color(C.image).scale(1.5) for i in near]
        self.play(LaggedStart(*[Create(r) for r in rays], lag_ratio=0.04), *hi, run_time=1.6)
        self.wait(Time.HOLD)

        mean = pts[near].mean(0)
        snap = P(*mean)
        snap_dot = VGroup(Dot(snap, 0.12, color=C.image),
                          Circle(0.2, color=C.image, stroke_width=Stroke.NORMAL).move_to(snap)).set_z_index(5)
        snap_l = text("snapped", Size.LABEL, C.image).next_to(snap_dot, UP + LEFT, buff=0.08)
        snap_l.add_background_rectangle(C.bg, 0.85, buff=0.04)
        self.play(*[r.animate.put_start_and_end_on(dots[i].get_center(), snap) for r, i in zip(rays, near)],
                  run_time=Time.MOVE)
        dim = [dots[i].animate.set_color(mix(C.image, 0.55)).scale(1 / 1.5) for i in near]
        self.play(FadeIn(snap_dot, scale=2), FadeOut(rays), FadeIn(snap_l), *dim)
        self.say(r"Snapping: the mean of its 20 nearest training images.")

        trail = DashedLine(z, snap, color=C.eeg, stroke_width=Stroke.THIN, dash_length=0.08)
        self.play(Create(trail), pred.animate.move_to(snap).set_opacity(0.0), FadeOut(pred_l),
                  run_time=Time.MOVE)
        self.wait(Time.HOLD)

        # learned correction
        z2 = P(-1.6, 2.1)
        pred2 = Dot(z2, 0.11, color=C.eeg).set_z_index(5)
        target = P(-2.85, 0.5)
        mlp = curved(z2, target, -0.6, color=C.text, width=Stroke.NORMAL)
        mlp_l = text("MLP", Size.LABEL).next_to(mlp, RIGHT, buff=0.12)
        self.play(FadeOut(trail), FadeIn(pred2, scale=2), FadeOut(snap_l))
        self.play(Create(mlp), FadeIn(mlp_l), run_time=Time.MOVE)
        self.say("Or a learned correction (MLP).")
        self.clear()

    # ------------------------------------------------------------------ 2. the scores
    def scores_part(self):
        title = place_title(text("Images rated by DINOv2 (2-way)", Size.SECTION, bold=True))
        tag = text(r"\textit{THINGS-EEG2, 10 subjects}", Size.LABEL, C.muted)
        tag.to_corner(UR, buff=0.5).shift(DOWN * 0.08)
        x0, x1, y = -5.2, 5.2, -1.2
        X = lambda s: x0 + (s - 0.5) / 0.5 * (x1 - x0)
        axis = Line(P(x0, y), P(x1, y), color=C.line, stroke_width=Stroke.NORMAL)
        ends = VGroup()
        for s, name in ((0.5, "chance"), (1.0, "perfect decoder")):
            tick = Line(P(X(s), y - 0.12), P(X(s), y + 0.12), color=C.line, stroke_width=Stroke.NORMAL)
            ends.add(tick, text(f"{s:.1f}", Size.LABEL, C.muted).next_to(tick, DOWN, buff=0.12),
                     text(name, Size.LABEL, C.muted).next_to(tick, DOWN, buff=0.5))
        self.play(enter(title), FadeIn(tag), Create(axis), FadeIn(ends))
        self.wait(Time.HOLD)

        bars = []
        for k, (name, s, color) in enumerate(SCORES):
            h = 0.55
            yy = y + 0.55 + (len(SCORES) - 1 - k) * (h + 0.32)
            bar = Rectangle(width=X(s) - x0, height=h, fill_color=color, fill_opacity=0.9, stroke_width=0)
            bar.move_to(P(x0, yy), aligned_edge=LEFT)
            val = text(f"{s:.3f}", Size.CAPTION).next_to(bar, RIGHT, buff=0.15)
            lab = text(name, Size.LABEL, C.bg).move_to(bar.get_left() + RIGHT * 0.15, aligned_edge=LEFT)
            bars.append(VGroup(bar, lab, val))
        lines_ = ["Plain prediction: every subject above chance, far from the ceiling.",
                  "Snapping: better images in every subject, with no training.",
                  "Learned correction: the best images on THINGS-EEG2."]
        for b, sentence in zip(bars, lines_):
            self.play(GrowFromEdge(b[0], LEFT), FadeIn(b[1]), FadeIn(b[2]), run_time=Time.MOVE)
            self.wait(Time.HOLD)
        self.say(r"Same gain on Alljoined, another headset: 0.633 $\to$ 0.712.")
        self.clear()

    # ------------------------------------------------------------------ 3. real images
    def images_part(self):
        title = place_title(text("What the generator draws", Size.SECTION, bold=True))
        tag = text(r"\textit{real outputs, subject 4}", Size.LABEL, C.muted)
        tag.to_corner(UR, buff=0.5).shift(DOWN * 0.08)
        size, gap = 1.25, 0.1
        xs = [-1.6 + (size + gap) * c for c in range(len(COLUMNS))]
        ys = [1.95 - (size + gap) * r for r in range(len(ROWS))]
        rows = []
        for (key, name), y in zip(ROWS, ys):
            row = Group(text(name, Size.CAPTION, C.text if key == "seen" else C.muted)
                        .move_to(P(-2.45, y), aligned_edge=RIGHT))
            for c, x in zip(COLUMNS, xs):
                im = ImageMobject(str(RESULTS / f"sub4_{c}_{key}.jpg")).set_resampling_algorithm(
                    RESAMPLING_ALGORITHMS["bicubic"])
                im.scale_to_fit_height(size).move_to(P(x, y))
                row.add(im)
                if key == "seen":
                    row.add(photo_frame(im, C.correct, width=4))
            rows.append(row)
        self.play(enter(title), FadeIn(tag), FadeIn(rows[0]))
        self.wait(Time.HOLD)
        self.play(FadeIn(rows[1], shift=DOWN * 0.2))
        self.wait(Time.HOLD)
        self.play(FadeIn(rows[2], shift=DOWN * 0.2))
        self.wait(Time.HOLD)
        self.play(FadeIn(rows[3], shift=DOWN * 0.2))
        self.say("The scene becomes realistic. The exact object is still lost.")
        self.wait(Time.HOLD)
