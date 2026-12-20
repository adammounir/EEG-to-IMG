"""Act 3 of report/narrative.md: link 2, the encoder. A better encoder is not enough (E7).

Every number is real (results/experiments/E7-bridge.md on the julien branch, THINGS-EEG2,
10 subjects, 200 test images). The images are real (subject 4, E6-E7-sub4.jpg). The EEG
picture is simulated and says so.

    manim -qh scenes/encoder.py Encoder
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

RESULTS = ASSETS / "results"
DINO = C.transformer  # DINOv2 is a vision transformer: its vectors wear the transformer colour

# E7, averaged test retrieval: top-1 among 200 images (chance 0.5 %)
TOP1 = [("CLIP", 16.05, C.image), ("DINOv2", 34.20, DINO)]
# E7, 2-way identification of the predictions once in CLIP space
IN_CLIP = [("CLIP encoder", 0.811, C.image), ("DINOv2 + mapper", 0.724, DINO)]
# E7, images judged by Inception-v3 (DINOv2 would favour the DINOv2 route)
IMAGES = [("plain", "CLIP encoder", 0.583, C.image), ("dino", "DINOv2 encoder", 0.577, DINO)]
COLUMNS = [7, 0, 4, 3]


def tag(s):
    return text(rf"\textit{{{s}}}", Size.LABEL, C.muted).to_corner(UR, buff=0.5).shift(DOWN * 0.08)


def mini_eeg(center, w=0.8, h=0.95, seed=5):
    c = center
    X = norm(simulate_eeg(seed=seed))
    return Img(X, eeg_colormap(), [c + P(-w / 2, h / 2), c + P(w / 2, h / 2),
                                   c + P(-w / 2, -h / 2), c + P(w / 2, -h / 2)])


def vector(x, y, color, seed):
    rng = np.random.default_rng(seed)
    return Vol(x, y, 0.16, 1.05, 0.3, color, rows=9, base=0.62, values=rng.uniform(0.1, 0.85, (9, 1)))


def hbars(rows, x0, x1, lo, hi, y_top, fmt, h=0.5, gap=0.35):
    """Horizontal bars on one shared axis [lo, hi], labels inside, values at the end."""
    X = lambda s: x0 + (s - lo) / (hi - lo) * (x1 - x0)
    out = []
    for k, (name, s, color) in enumerate(rows):
        y = y_top - k * (h + gap)
        bar = Rectangle(width=X(s) - x0, height=h, fill_color=color, fill_opacity=0.9, stroke_width=0)
        bar.move_to(P(x0, y), aligned_edge=LEFT)
        lab = text(name, Size.LABEL, C.bg).move_to(bar.get_left() + RIGHT * 0.15, aligned_edge=LEFT)
        val = text(fmt(s), Size.CAPTION).next_to(bar, RIGHT, buff=0.15)
        out.append(VGroup(bar, lab, val))
    return out, X


def axis(x0, x1, y, ticks, X):
    g = VGroup(Line(P(x0, y), P(x1, y), color=C.line, stroke_width=Stroke.NORMAL))
    for s, lab in ticks:
        t = Line(P(X(s), y - 0.1), P(X(s), y + 0.1), color=C.line, stroke_width=Stroke.NORMAL)
        g.add(t, text(lab, Size.LABEL, C.muted).next_to(t, DOWN, buff=0.1))
    return g


class Encoder(VideoScene):
    def construct(self):
        self.caption = None
        self.retrieval_part()
        self.mapper_part()
        self.images_part()

    def say(self, content, wait=Time.READ):
        new = Caption(content)
        self.play(enter(new) if self.caption is None else swap(self.caption, new))
        self.caption = new
        self.wait(wait)

    def clear(self):
        self.play(leave(*self.mobjects))
        self.caption = None

    # ------------------------------------------------------------- 1. retrieval doubles
    def retrieval_part(self):
        title = place_title(text("Link 2: the encoder", Size.SECTION, bold=True))
        self.play(enter(title), FadeIn(tag("real, THINGS-EEG2, 10 subjects")))

        ys = [1.15, -0.55]
        chains = []
        for (name, _, color), y, seed in zip(TOP1, ys, (5, 6)):
            eeg = mini_eeg(P(-5.9, y), seed=seed)
            enc = Vol(-4.75, y, 0.6, 0.85, 0.7, C.cnn, maps=4, rows=4, cols=4)
            vec = vector(-3.25, y, color, seed)
            lab = text(name, Size.LABEL, color).next_to(vec, DOWN, buff=0.12)
            a1 = arrow(P(-5.42, y), P(-4.82, y))
            a2 = arrow(P(-3.9, y), P(-3.38, y))
            chains.append(Group(eeg, a1, enc, a2, vec, lab))
        sim = text(r"\textit{simulated}", Size.LABEL, C.muted).next_to(chains[0][0], UP, buff=0.1)

        x0, x1 = -1.6, 5.4
        bars, X = hbars(TOP1, x0, x1, 0, 40, ys[0], lambda s: f"{s:.0f} \\%", h=0.62, gap=ys[0] - ys[1] - 0.62)
        ax = axis(x0, x1, -1.25, [(0, "0 \\%"), (20, "20 \\%"), (40, "40 \\%")], X)
        what = text("finds the seen image among 200 (top-1)", Size.LABEL, C.muted).next_to(ax, DOWN, buff=0.45)

        self.play(FadeIn(chains[0]), FadeIn(sim))
        self.play(FadeIn(chains[1]))
        self.play(Create(ax), FadeIn(what))
        for b in bars:
            self.play(GrowFromEdge(b[0], LEFT), FadeIn(b[1]), FadeIn(b[2]), run_time=Time.MOVE)
        two = text(r"$\times 2$", Size.SECTION, DINO, bold=True).next_to(bars[1][2], RIGHT, buff=0.35)
        self.play(FadeIn(two, scale=1.4))
        self.say(r"Decoding into \tfm{DINOv2} finds the seen image twice as often.")
        self.play(leave(*bars, ax, what, two, chains[0], sim, self.caption))
        self.caption = None
        self.dino_chain = chains[1]

    # ------------------------------------------------------------- 2. the mapper
    def mapper_part(self):
        y = 1.0
        ch = self.dino_chain
        self.play(ch.animate.shift(UP * (y - ch[2].get_center()[1])), run_time=Time.MOVE)
        ch_right = ch[4].get_right()[0]
        mapper = RoundedRectangle(corner_radius=0.1, width=1.1, height=0.75, color=C.text,
                                  stroke_width=Stroke.NORMAL).move_to(P(ch_right + 1.05, y))
        m_lab = text("mapper", Size.LABEL).move_to(mapper)
        clip_vec = vector(mapper.get_right()[0] + 0.75, y, C.image, 9)
        clip_lab = text("CLIP", Size.LABEL, C.image).next_to(clip_vec, DOWN, buff=0.12)
        gen = Vol(clip_vec.get_right()[0] + 1.25, y, 0.85, 1.0, 0.75, C.frozen, maps=4, rows=4, cols=4, base=0.45)
        snow = frozen_tag().next_to(gen, UP, buff=0.12)
        g_lab = text("generator", Size.LABEL).next_to(gen, DOWN, buff=0.12)
        a1 = arrow(P(ch_right + 0.05, y), mapper.get_left())
        a2 = arrow(mapper.get_right(), P(clip_vec.get_left()[0] - 0.02, y))
        a3 = arrow(P(clip_vec.get_right()[0] + 0.2, y), P(gen.get_left()[0] - 0.02, y))
        for anims in ([GrowArrow(a1), FadeIn(mapper), FadeIn(m_lab)],
                      [GrowArrow(a2), FadeIn(clip_vec), FadeIn(clip_lab)],
                      [GrowArrow(a3), FadeIn(gen), FadeIn(snow), FadeIn(g_lab)]):
            self.play(*anims, run_time=Time.ENTER)
        self.say(r"The generator only reads \img{CLIP}. A mapper translates.")

        # identity kept once in CLIP space
        x0, x1 = -1.6, 5.4
        bars, X = hbars(IN_CLIP, x0, x1, 0.5, 1.0, -0.7, lambda s: f"{s:.2f}", h=0.55, gap=0.3)
        ax = axis(x0, x1, -1.95, [(0.5, "0.5 chance"), (1.0, "1.0")], X)
        head = text("in CLIP space (2-way)", Size.LABEL, C.muted).move_to(P(-4.2, -1.12))
        self.play(Create(ax), FadeIn(head))
        for b in bars:
            self.play(GrowFromEdge(b[0], LEFT), FadeIn(b[1]), FadeIn(b[2]), run_time=Time.MOVE)
        self.play(Indicate(VGroup(mapper, m_lab), color=C.wrong, scale_factor=1.12))
        self.play(mapper.animate.set_stroke(C.wrong), m_lab.animate.set_color(C.wrong), run_time=Time.FAST)
        self.say("After the mapper, the advantage is gone.")
        self.clear()

    # ------------------------------------------------------------- 3. the images
    def images_part(self):
        title = place_title(text("Better retrieval, same images", Size.SECTION, bold=True))
        self.play(enter(title), FadeIn(tag("real outputs, subject 4")))
        size, gap = 1.3, 0.1
        xs = [-2.4 + (size + gap) * c for c in range(len(COLUMNS))]
        rows_spec = [("seen", "Seen", None, C.text)] + [(k, n, s, c) for k, n, s, c in IMAGES]
        ys = [1.6 - (size + gap + 0.08) * r for r in range(3)]
        groups = []
        for (key, name, score, color), y in zip(rows_spec, ys):
            g = Group(text(name, Size.CAPTION, color).move_to(P(-3.25, y), aligned_edge=RIGHT))
            for c, x in zip(COLUMNS, xs):
                im = ImageMobject(str(RESULTS / f"sub4_{c}_{key}.jpg")).set_resampling_algorithm(
                    RESAMPLING_ALGORITHMS["bicubic"])
                im.scale_to_fit_height(size).move_to(P(x, y))
                g.add(im)
                if key == "seen":
                    g.add(photo_frame(im, C.correct, width=4))
            if score is not None:
                g.add(text(f"{score:.3f}", Size.BODY, color).move_to(P(xs[-1] + size / 2 + 1.25, y)))
            groups.append(g)
        judge = VGroup(text("image score", Size.LABEL, C.muted), text("2-way, Inception", Size.LABEL, C.muted))
        judge.arrange(DOWN, buff=0.08).move_to(P(xs[-1] + size / 2 + 1.25, ys[1] + 0.85))
        self.play(FadeIn(groups[0]))
        self.play(FadeIn(groups[1], shift=DOWN * 0.2), FadeIn(judge))
        self.play(FadeIn(groups[2], shift=DOWN * 0.2))
        self.say("Twice the retrieval. No better images.")
        self.wait(Time.HOLD)
        self.clear()
