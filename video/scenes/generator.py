"""Act 5 of report/narrative.md: link 4, the generator keeps only part of its input (E10).

Numbers are real (results/experiments/E10-invert.md on the julien branch):
- E6's MLP vectors: 2-way 0.93 in CLIP space, their images 0.72 (DINOv2 2-way), THINGS-EEG2 test;
- cosine between the generated image's CLIP embedding and the input vector: 0.385;
- test-time loop, step 0.25, 330 validation images of subject 0: cosine to the target
  0.385 / 0.350 / 0.258 / 0.082 at steps 0 / 1 / 2 / 4, images 0.682 / 0.672 / 0.574 / 0.520.
The angles are drawn from those cosines; the 2-D picture itself is a sketch and says so.

    manim -qh scenes/generator.py Generator
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

GAP = [("MLP vectors, in CLIP space", 0.928, C.image), ("their images", 0.724, C.eeg)]
LOOP = [(0, 0.385, 0.682), (1, 0.350, 0.672), (2, 0.258, 0.574), (4, 0.082, 0.520)]


def tag(s):
    return text(rf"\textit{{{s}}}", Size.LABEL, C.muted).to_corner(UR, buff=0.5).shift(DOWN * 0.08)


class Generator(VideoScene):
    def construct(self):
        self.caption = None
        self.gap_part()
        self.angle_part()

    def say(self, content, wait=Time.READ):
        new = Caption(content)
        self.play(enter(new) if self.caption is None else swap(self.caption, new))
        self.caption = new
        self.wait(wait)

    def clear(self):
        self.play(leave(*self.mobjects))
        self.caption = None

    # ------------------------------------------------------------- 1. vectors vs images
    def gap_part(self):
        title = place_title(text("Link 4: the generator", Size.SECTION, bold=True))
        self.play(enter(title), FadeIn(tag("real, THINGS-EEG2, 10 subjects")))
        x0, x1, y = -4.6, 5.0, -1.3
        X = lambda s: x0 + (s - 0.5) / 0.5 * (x1 - x0)
        ax = VGroup(Line(P(x0, y), P(x1, y), color=C.line, stroke_width=Stroke.NORMAL))
        for s, lab in ((0.5, "0.5 chance"), (1.0, "1.0 perfect")):
            t = Line(P(X(s), y - 0.1), P(X(s), y + 0.1), color=C.line, stroke_width=Stroke.NORMAL)
            ax.add(t, text(lab, Size.LABEL, C.muted).next_to(t, DOWN, buff=0.1))
        bars = []
        for k, (name, s, color) in enumerate(GAP):
            yy = 1.0 - k * 1.15
            bar = Rectangle(width=X(s) - x0, height=0.7, fill_color=color, fill_opacity=0.9, stroke_width=0)
            bar.move_to(P(x0, yy), aligned_edge=LEFT)
            lab = text(name, Size.CAPTION, C.bg).move_to(bar.get_left() + RIGHT * 0.2, aligned_edge=LEFT)
            val = text(f"{s:.2f}", Size.BODY).next_to(bar, RIGHT, buff=0.18)
            bars.append(VGroup(bar, lab, val))
        self.play(Create(ax))
        self.play(GrowFromEdge(bars[0][0], LEFT), FadeIn(bars[0][1]), FadeIn(bars[0][2]), run_time=Time.MOVE)
        self.wait(Time.HOLD)
        self.play(GrowFromEdge(bars[1][0], LEFT), FadeIn(bars[1][1]), FadeIn(bars[1][2]), run_time=Time.MOVE)
        # the part lost inside the generator
        a, b = bars[1][0].get_right(), P(X(GAP[0][1]), bars[1][0].get_center()[1])
        lost = Rectangle(width=b[0] - a[0], height=0.7, stroke_color=C.wrong, stroke_width=Stroke.NORMAL,
                         fill_opacity=0).move_to((a + b) / 2)
        lost.set_stroke(opacity=1)
        lost_l = text("lost in the generator", Size.LABEL, C.wrong).next_to(lost, DOWN, buff=0.12)
        self.play(Create(lost), FadeIn(lost_l), bars[1][2].animate.next_to(lost, RIGHT, buff=0.18))
        self.say("Even corrected, information is lost inside the generator.")
        self.clear()

    # ------------------------------------------------------------- 2. input vs output angle
    def angle_part(self):
        title = place_title(text("What the image keeps of its input", Size.SECTION, bold=True))
        self.play(enter(title), FadeIn(tag("real cosines, 2-D sketch")))
        o = P(-3.4, -1.95)
        L = 3.15
        base = 12 * DEGREES
        ang = lambda c: base + np.arccos(c)

        def ray(theta, color):
            return Arrow(o, o + L * np.array([np.cos(theta), np.sin(theta), 0]), buff=0, color=color,
                         stroke_width=Stroke.THICK, max_tip_length_to_length_ratio=0.08)

        v = ray(base, C.image)
        v_l = text("MLP vector", Size.CAPTION, C.image).next_to(v.get_end(), RIGHT, buff=0.15)
        theta = ValueTracker(ang(LOOP[0][1]))
        out = always_redraw(lambda: ray(theta.get_value(), C.eeg))
        out_l = always_redraw(lambda: text("generated image", Size.CAPTION, C.eeg).next_to(
            out.get_end(), UP, buff=0.12))
        arc = always_redraw(lambda: Arc(radius=1.1, start_angle=base, angle=theta.get_value() - base,
                                        arc_center=o, color=C.text, stroke_width=Stroke.NORMAL))
        cos = ValueTracker(LOOP[0][1])
        cos_l = always_redraw(lambda: text(f"cosine {cos.get_value():.3f}", Size.CAPTION).move_to(
            o + 1.55 * np.array([np.cos((base + theta.get_value()) / 2), np.sin((base + theta.get_value()) / 2), 0])
            + RIGHT * 0.75))

        self.play(GrowArrow(v), FadeIn(v_l))
        self.play(FadeIn(out), FadeIn(out_l), Create(arc), FadeIn(cos_l))
        self.say("A generated image keeps only part of its input.")

        # the test-time loop: push the input toward the target, the output drifts away
        panel_x = 3.6
        step_t = ValueTracker(0)
        score = ValueTracker(LOOP[0][2])
        step_l = always_redraw(lambda: text(f"step {int(round(step_t.get_value()))}", Size.BODY).move_to(
            P(panel_x, 1.0)))
        score_l = always_redraw(lambda: VGroup(
            text("image score", Size.LABEL, C.muted),
            text(f"{score.get_value():.2f}", Size.BODY, C.eeg)).arrange(DOWN, buff=0.1).move_to(P(panel_x, -0.2)))
        chance = text("chance 0.50", Size.LABEL, C.muted).move_to(P(panel_x, -0.95))
        self.say("Correct the input at test time, step after step...", wait=Time.HOLD)
        self.play(FadeIn(step_l), FadeIn(score_l), FadeIn(chance))
        for step, c, s in LOOP[1:]:
            self.play(theta.animate.set_value(ang(c)), cos.animate.set_value(c), score.animate.set_value(s),
                      step_t.animate.set_value(step), run_time=Time.MOVE + 0.3, rate_func=Ease.MOVE)
            self.wait(0.4)
        self.say("...and the image drifts away, down to chance.")
        self.say(r"Next step: fine-tune the generator itself on EEG predictions.")
        self.wait(Time.HOLD)
        self.clear()
