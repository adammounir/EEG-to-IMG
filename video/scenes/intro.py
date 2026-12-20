"""Opening of the video: the hook (real seen vs generated pairs) and the pipeline with its four links.

The seen and generated images are real (E2, plain pipeline, THINGS-EEG2; results/experiments/
figures/E2-grid.jpg on the julien branch). The EEG matrix is simulated and says so.

    manim -qh scenes/intro.py Hook
    manim -qh scenes/intro.py Pipeline
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

RESULTS = ASSETS / "results"
# (row, pair) in E2-grid.jpg: the category survives, the object does not.
PAIRS = [(3, 2), (5, 1), (7, 0), (1, 2), (2, 0), (2, 3)]


def tile(name, size, center):
    im = ImageMobject(str(RESULTS / f"{name}.jpg"))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    return im.scale_to_fit_height(size).move_to(center)


def framed(name, size, center, color):
    im = tile(name, size, center)
    return Group(im, photo_frame(im, color, width=5))


class Hook(VideoScene):
    """Seen images on top, one continuous EEG strip in the middle, generated images below.

    Each seen image drives its own stretch of EEG; that stretch drops down and becomes the image
    generated from it. The EEG is simulated (it says so); the images are real.
    """

    N_CH = 3

    def construct(self):
        title = text("Which image are you looking at?", Size.TITLE, bold=True)
        self.play(enter(title))
        self.wait(Time.HOLD)
        self.play(leave(title))

        size, step = 1.7, 2.16
        xs = [-5.4 + i * step for i in range(len(PAIRS))]
        y_seen, y_eeg, y_gen = 2.05, 0.05, -1.95
        tags = VGroup(text("seen", Size.LABEL, C.text), text("EEG", Size.LABEL, C.eeg),
                      text("from EEG", Size.LABEL, C.eeg))
        for t, y in zip(tags, (y_seen, y_eeg, y_gen)):
            t.rotate(PI / 2).move_to(P(-6.72, y))
        sim = text(r"\textit{simulated EEG, real images}", Size.LABEL, C.muted).to_corner(UR, buff=0.3)

        # one long EEG strip: one simulated trial per image, side by side
        trials = [simulate_eeg(n=24, seed=10 + i)[[15, 18, 21]] for i in range(len(PAIRS))]
        X = np.concatenate(trials, axis=1)
        X = X / np.abs(X).max() * 0.6
        n = X.shape[1]
        xx = np.linspace(xs[0] - step / 2, xs[-1] + step / 2, n)
        offs = [0.42, 0.0, -0.42]
        per = n // len(PAIRS)

        def piece(i, color=C.eeg, width=2.2):
            sl = slice(i * per, (i + 1) * per + 1)
            return VGroup(*[VMobject(stroke_color=color, stroke_width=width).set_points_smoothly(
                [P(x, y_eeg + o + 0.36 * v) for x, v in zip(xx[sl], X[ch, sl])]) for ch, o in enumerate(offs)])

        self.play(FadeIn(tags[1]), FadeIn(sim))
        for i, (x, (r, p)) in enumerate(zip(xs, PAIRS)):
            slow = i == 0
            seen = framed(f"e2_{r}_{p}_seen", size, P(x, y_seen), C.correct)
            gen = framed(f"e2_{r}_{p}_gen", size, P(x, y_gen), C.eeg)
            wave = piece(i)
            light = piece(i, C.text, 3.2)
            beam = arrow(P(x, y_seen - size / 2 - 0.05), P(x, y_eeg + 0.72), C.text, buff=0)
            anims = [FadeIn(seen, shift=DOWN * 0.15)] + ([FadeIn(tags[0])] if slow else [])
            self.play(*anims, run_time=0.8 if slow else 0.35)
            self.play(GrowArrow(beam), run_time=0.6 if slow else 0.25)
            self.play(Create(wave, lag_ratio=0), FadeOut(beam), run_time=1.6 if slow else 0.6, rate_func=Ease.LINEAR)
            # the stretch of EEG flows down and becomes the generated image
            self.play(FadeIn(light, run_time=0.2))
            anims = [light.animate.move_to(P(x, y_gen)).scale(0.5).set_stroke(opacity=0),
                     FadeIn(gen, scale=0.5, shift=DOWN * 0.6)] + ([FadeIn(tags[2])] if slow else [])
            self.play(*anims, run_time=1.2 if slow else 0.55)
            if slow:
                self.wait(Time.HOLD)
        cap = Caption("The category often survives. The exact object rarely does.")
        self.play(enter(cap))
        self.wait(Time.READ + 1)
        self.play(leave(*self.mobjects))


class Pipeline(VideoScene):
    """EEG -> encoder -> CLIP vector -> generator -> image, then the four links where information can be lost."""

    def construct(self):
        y = 0.55
        # seen photo and EEG
        seen = framed("e2_3_2_seen", 1.5, P(-5.9, y), C.correct)
        X = norm(simulate_eeg(seed=5))
        w, h, c = 1.25, 1.5, P(-3.75, y)
        eeg = Img(X, eeg_colormap(), [c + P(-w / 2, h / 2), c + P(w / 2, h / 2),
                                      c + P(-w / 2, -h / 2), c + P(w / 2, -h / 2)])
        sim = text(r"\textit{simulated}", Size.LABEL, C.muted).next_to(eeg, UP, buff=0.1)
        # encoder, vector, generator, image
        enc = Vol(-2.3, y, 0.9, 1.25, 1.0, C.cnn, maps=6, rows=6, cols=6)
        rng = np.random.default_rng(3)
        vec = Vol(-0.05, y, 0.2, 1.75, 0.42, C.image, rows=14, base=0.62, values=rng.uniform(0.1, 0.85, (14, 1)))
        gen = Vol(2.35, y, 1.1, 1.35, 1.0, C.frozen, maps=4, rows=5, cols=5, base=0.45)
        snow = frozen_tag().next_to(gen, UP, buff=0.15)
        out = framed("e2_3_2_gen", 1.5, P(5.6, y), C.eeg)

        def name(m, s, color=C.text):
            return text(s, Size.LABEL, color).move_to(P(m.get_center()[0], y - 1.25))

        names = VGroup(name(seen, "seen image"), name(eeg, "EEG", C.eeg), name(enc, "ShallowCNN", C.cnn),
                       name(vec, "CLIP vector", C.image), name(gen, "SDXL-Turbo"), name(out, "generated", C.eeg))
        stages = [seen, eeg, enc, vec, gen, out]
        gaps = [(stages[i].get_right() + RIGHT * 0.12, stages[i + 1].get_left() + LEFT * 0.12) for i in range(5)]
        gaps = [(P(a[0], y), P(b[0], y)) for a, b in gaps]
        arrows = VGroup(*[arrow(a, b) for a, b in gaps])

        for i, st in enumerate(stages):
            extra = [FadeIn(sim)] if st is eeg else [FadeIn(snow)] if st is gen else []
            anims = [FadeIn(st), FadeIn(names[i]), *extra]
            if i:
                anims.insert(0, GrowArrow(arrows[i - 1]))
            self.play(*anims, run_time=Time.ENTER)
        self.wait(Time.HOLD)

        # one pulse goes through the whole chain
        path = Line(P(-5.15, y), P(4.85, y))
        pulse = Dot(radius=0.09, color=C.text).set_z_index(10)
        self.play(MoveAlongPath(pulse, path), run_time=2.2, rate_func=Ease.MOVE)
        self.play(FadeOut(pulse))

        # the four links
        spots = [eeg, enc, arrows[3], gen]
        words = ["signal", "encoder", "hand-off", "generator"]
        links = VGroup()
        for k, (m, wd) in enumerate(zip(spots, words)):
            x = m.get_center()[0]
            disc = Circle(0.26, color=C.text, stroke_width=Stroke.NORMAL).move_to(P(x, -1.7))
            num = text(str(k + 1), Size.CAPTION).move_to(disc)
            lab = text(wd, Size.CAPTION).next_to(disc, DOWN, buff=0.15)
            links.add(VGroup(disc, num, lab))
        self.play(LaggedStart(*[FadeIn(l, shift=UP * 0.2) for l in links], lag_ratio=0.35), run_time=2.2)
        self.wait(Time.HOLD)
        cap = Caption("Where is the information lost?")
        self.play(enter(cap))
        self.wait(Time.READ)
        # each link lights up in turn: the plan of the video
        for l in links:
            self.play(Indicate(l, color=C.text, scale_factor=1.15), run_time=0.7)
        self.wait(Time.HOLD)


# E2, image DINOv2 2-way per subject (THINGS-EEG2, results/experiments/E2-baseline.md)
E2_SUBJECTS = [0.589, 0.620, 0.646, 0.658, 0.673, 0.633, 0.615, 0.612, 0.676, 0.642]


class Gap(VideoScene):
    """Act 1: the plain pipeline is above chance in every subject, far from the ceiling (E2)."""

    def construct(self):
        title = place_title(text("How good is it?", Size.SECTION, bold=True))
        tag = text(r"\textit{real, THINGS-EEG2, 10 subjects}", Size.LABEL, C.muted)
        tag.to_corner(UR, buff=0.5).shift(DOWN * 0.08)
        x0, x1, y = -5.4, 5.4, -0.3
        X = lambda s: x0 + (s - 0.5) / 0.5 * (x1 - x0)
        ax = VGroup(Line(P(x0, y), P(x1, y), color=C.line, stroke_width=Stroke.NORMAL))
        for s, lab in ((0.5, "chance"), (1.0, "perfect")):
            t = Line(P(X(s), y - 0.12), P(X(s), y + 0.12), color=C.line, stroke_width=Stroke.NORMAL)
            ax.add(t, text(f"{s:.1f}", Size.LABEL, C.muted).next_to(t, DOWN, buff=0.12),
                   text(lab, Size.LABEL, C.muted).next_to(t, DOWN, buff=0.48))
        what = text("image identified against another one (2-way, DINOv2)", Size.LABEL, C.muted)
        what.move_to(P(0, y - 1.25))
        self.play(enter(title), FadeIn(tag), Create(ax), FadeIn(what))

        rng = np.random.default_rng(0)
        dots = VGroup(*[Dot(P(X(s), y + 0.45 + 0.28 * rng.uniform(-1, 1)), 0.09, color=C.eeg)
                        for s in E2_SUBJECTS])
        subj = text("one dot = one subject", Size.LABEL, C.eeg).move_to(P(X(0.64), y + 1.25))
        self.play(LaggedStart(*[FadeIn(d, shift=DOWN * 0.4) for d in dots], lag_ratio=0.12),
                  FadeIn(subj), run_time=1.8)
        mean = 0.636
        mline = DashedLine(P(X(mean), y), P(X(mean), y + 0.95), color=C.text, stroke_width=Stroke.NORMAL)
        mlab = text("0.636", Size.BODY).next_to(mline, DOWN, buff=0.08).shift(DOWN * 0.0)
        mlab.move_to(P(X(mean), y - 0.45))
        self.play(Create(mline), FadeIn(mlab))
        ceil = Dot(P(X(1.0), y + 0.45), 0.13, color=C.correct)
        ceil_l = text("true image vector", Size.LABEL).next_to(ceil, UP, buff=0.2).shift(LEFT * 0.6)
        self.play(FadeIn(ceil, scale=2), FadeIn(ceil_l))
        brace = BraceBetweenPoints(P(X(mean) + 0.1, y + 1.15), P(X(1.0) - 0.1, y + 1.15), UP, color=C.wrong)
        gap_l = text("the gap", Size.CAPTION, C.wrong).next_to(brace, UP, buff=0.1)
        self.play(GrowFromCenter(brace), FadeIn(gap_l))
        cap = Caption("Every subject is above chance. All are far from the ceiling.")
        self.play(enter(cap))
        self.wait(Time.READ + 0.5)
        self.play(leave(*self.mobjects))
