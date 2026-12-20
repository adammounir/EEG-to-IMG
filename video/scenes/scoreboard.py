"""Act 6 and conclusion of report/narrative.md: the papers' metrics (E11), then the four links.

High-level share = mean of Inception, CLIP, EffNet-B and SwAV, each rescaled from chance (0 %) to
the generator's ceiling with the true embedding (100 %). Values from report/narrative.md, Act 6
(results/benchmark.md on the julien branch).

    manim -qh scenes/scoreboard.py Scoreboard
    manim -qh scenes/scoreboard.py Conclusion
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

# (method, THINGS-EEG2 %, Alljoined %, colour)
SHARE = [("Plain", 21, 20, C.eeg),
         ("Snapping", 31, 32, C.image),
         ("Learned correction", 32, 25, C.text),
         ("DINOv2 encoder + snapping", 34, 32, C.transformer)]


class Scoreboard(VideoScene):
    def construct(self):
        title = place_title(text("The papers' 8 metrics agree", Size.SECTION, bold=True))
        tag = text(r"\textit{real, high-level metrics}", Size.LABEL, C.muted)
        tag.to_corner(UR, buff=0.5).shift(DOWN * 0.08)
        self.play(enter(title), FadeIn(tag))

        h, gap, top = 0.5, 0.28, 1.45
        ys = [top - k * (h + gap) for k in range(len(SHARE))]
        names = VGroup(*[text(n, Size.LABEL, c).move_to(P(-2.55, y), aligned_edge=RIGHT)
                         for (n, _, _, c), y in zip(SHARE, ys)])
        panels = []
        for k, (x0, name) in enumerate(((-2.2, "THINGS-EEG2"), (2.3, "Alljoined"))):
            w = 3.2
            X = lambda s, x0=x0, w=w: x0 + s / 40 * w
            y_ax = ys[-1] - h / 2 - 0.15
            ax = VGroup(Line(P(x0, y_ax), P(x0 + w, y_ax), color=C.line, stroke_width=Stroke.NORMAL))
            for s in (0, 20, 40):
                t = Line(P(X(s), y_ax - 0.08), P(X(s), y_ax + 0.08), color=C.line, stroke_width=Stroke.NORMAL)
                ax.add(t, text(f"{s} \\%", Size.LABEL, C.muted).next_to(t, DOWN, buff=0.1))
            head = text(name, Size.CAPTION, bold=True).move_to(P(x0 + w / 2, top + 0.65))
            bars = []
            for (n, a, b, c), y in zip(SHARE, ys):
                s = (a, b)[k]
                bar = Rectangle(width=X(s) - x0, height=h, fill_color=c, fill_opacity=0.9, stroke_width=0)
                bar.move_to(P(x0, y), aligned_edge=LEFT)
                val = text(f"{s} \\%", Size.LABEL).next_to(bar, RIGHT, buff=0.12)
                bars.append(VGroup(bar, val))
            panels.append((head, ax, bars))
        scale = text(r"0 \% = chance, 100 \% = the generator fed the true image vector", Size.LABEL, C.muted)
        scale.move_to(P(0.6, ys[-1] - h / 2 - 0.95))

        self.play(FadeIn(names), *[FadeIn(p[0]) for p in panels], *[Create(p[1]) for p in panels], FadeIn(scale))
        for i in range(len(SHARE)):
            anims = []
            for _, _, bars in panels:
                anims += [GrowFromEdge(bars[i][0], LEFT), FadeIn(bars[i][1])]
            self.play(*anims, run_time=Time.MOVE)
            if i == 0:
                self.wait(Time.HOLD)
        # the gains come from the hand-off: bracket the jump from plain to the corrected rows
        rows = VGroup(names[1:], *[b for _, _, bars in panels for b in bars[1:]])
        left, right = rows.get_left()[0] - 0.2, rows.get_right()[0] + 0.3
        hand = RoundedRectangle(corner_radius=0.08, width=right - left, height=rows.height + 0.28,
                                color=C.image, stroke_width=Stroke.NORMAL).move_to(P((left + right) / 2, rows.get_center()[1]))
        self.play(Create(hand))
        cap = Caption(r"The clear gains all come from the \img{hand-off}.")
        self.play(enter(cap))
        self.wait(Time.READ + 0.5)
        self.play(leave(*self.mobjects))


class Conclusion(VideoScene):
    """The four links again, each with its verdict."""

    def construct(self):
        title = place_title(text("Following the information", Size.SECTION, bold=True))
        self.play(enter(title))
        xs = [-4.8, -1.6, 1.6, 4.8]
        words = ["signal", "encoder", "hand-off", "generator"]
        verdicts = [["same signal", "for both"], [r"$\times 2$ retrieval,", "same images"],
                    ["every clear gain", "on both datasets"], ["keeps part", "of its input"]]
        colors = [C.muted, C.muted, C.image, C.wrong]
        y = 1.2
        chain = VGroup(*[arrow(P(xs[i] + 0.45, y), P(xs[i + 1] - 0.45, y), C.line) for i in range(3)])
        links, notes = VGroup(), VGroup()
        for k, (x, wd, v, col) in enumerate(zip(xs, words, verdicts, colors)):
            disc = Circle(0.32, color=col if k >= 2 else C.text, stroke_width=Stroke.NORMAL).move_to(P(x, y))
            num = text(str(k + 1), Size.CAPTION).move_to(disc)
            lab = text(wd, Size.CAPTION, bold=k == 2).next_to(disc, DOWN, buff=0.18)
            links.add(VGroup(disc, num, lab))
            note = VGroup(*[text(s, Size.LABEL, col if k >= 2 else C.muted) for s in v]).arrange(DOWN, buff=0.08)
            notes.add(note.move_to(P(x, y - 1.6)))
        self.play(LaggedStart(*[FadeIn(l, shift=UP * 0.2) for l in links], lag_ratio=0.25),
                  Create(chain), run_time=1.8)
        for k in range(4):
            extra = []
            if k == 2:
                extra = [links[k][0].animate.set_fill(C.image, 0.25)]
            self.play(FadeIn(notes[k], shift=DOWN * 0.15), Indicate(links[k], color=links[k][0].get_color(),
                                                                       scale_factor=1.1), *extra)
            self.wait(Time.HOLD)
        next_l = text("next limit", Size.LABEL, C.wrong).next_to(links[3], UP, buff=0.35)
        self.play(FadeIn(next_l, shift=DOWN * 0.1))
        cap = Caption(r"Fix the \img{hand-off}. The generator is the next limit.")
        self.play(enter(cap))
        self.wait(Time.READ + 1)
        self.play(leave(*self.mobjects))
