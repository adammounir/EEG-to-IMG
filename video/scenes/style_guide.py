"""Graphic charter: one board per topic.

The boards reuse the code of the three videos (last frame, or the same pieces), so the charter
follows the videos: change a piece in style/ or in a scene, render again, and both change.

    manim -s -qh -a scenes/style_guide.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from eeg_timeline import EEGTimeline  # noqa: E402
from loss_landscapes import LossLandscapes  # noqa: E402
from pipeline_train_test import BANK, Net, PipelineTraining, PipelineTrainTest, veil, vectors  # noqa: E402
from style import *  # noqa: E402,F403


# ------------------------------------------------------------------------------ helpers
def code(name, size=Size.LABEL):
    """Name of a component, in typewriter font."""
    return text(rf"\texttt{{{name}}}", size, C.muted)


def snapshot(*mobjects, width=6.0):
    """Picture of a full frame, at reduced size: strokes and text shrink with it."""
    cam = Camera(background_color=C.bg)
    cam.capture_mobjects(mobjects)
    return ImageMobject(cam.pixel_array.copy()).scale_to_fit_width(width)


def framed(image):
    return Group(image, Rectangle(width=image.width, height=image.height, color=C.line, stroke_width=Stroke.THIN).move_to(image))


# -------------------------------------------------------------------------------- rules
class S01_Palette(Board):
    TITLE = "Palette: one colour, one concept"
    CAPTION = "Colour never works alone: there is always a name, a frame or an icon."

    def content(self):
        for x, (field, name, _) in zip(columns(len(ROLES)), ROLES):
            color = getattr(C, field)
            chip = RoundedRectangle(width=1.55, height=1.0, corner_radius=Layout.CORNER, fill_color=color,
                                    fill_opacity=1, stroke_width=0).move_to(P(x, 1.9))
            yield chip
            yield text(name, Size.LABEL, color, bold=True).next_to(chip, DOWN, buff=.15)
            yield text(rf"{color.lstrip('#')}\\{contrast_ratio(color, C.bg):.1f}:1", Size.LABEL, C.muted).move_to(P(x, .62))
        for y, kind in ((-.55, "deuteranopia"), (-1.2, "protanopia")):
            for x, (field, _, _) in zip(columns(len(ROLES)), ROLES):
                yield Rectangle(width=1.55, height=.28, stroke_width=0, fill_opacity=1,
                                fill_color=simulate_cvd(getattr(C, field), kind)).move_to(P(x, y))
            yield text(f"seen with {kind}", Size.LABEL, C.muted).move_to(P(Layout.LEFT + .14, y + .31), LEFT)
        key = lambda col, s: VGroup(Square(.3, stroke_color=col, stroke_width=5), text(s, Size.LABEL)).arrange(RIGHT, buff=.18)
        dots = VGroup(*[VGroup(Dot(radius=.085, color=c), text(k, Size.LABEL)).arrange(RIGHT, buff=.12) for k, c in LOBES.items()])
        row = VGroup(frozen_tag(), key(C.eeg, "predicted image"), key(C.correct, "image really seen"), dots.arrange(RIGHT, buff=.3))
        row.arrange(RIGHT, buff=.75).move_to(P(0, -2.2))
        for m in (row[0][1], row[1][1], row[2][1], *[d[1] for d in dots]):
            baseline(m, -2.28, int(m.get_tex_string()[0] == "p"))
        yield row


class S02_Typography(Board):
    TITLE = "Typography"
    CAPTION = "Times for text and maths (newtx), as in the CVPR report."

    def content(self):
        samples = [("Title", Size.TITLE, True, "Which image was seen?"),
                   ("Section", Size.SECTION, True, "From brain signal to image"),
                   ("Body", Size.BODY, False, r"One trial is a matrix $\eeg{X} \in \mathbb{R}^{64\times 120}$"),
                   ("Caption", Size.CAPTION, False, "One second of EEG, and the photo that triggered it."),
                   ("Step", Size.STEP, False, r"3. Compare $\eeg{z}$ with each $\img{y_i}$."),
                   ("Label (minimum)", Size.LABEL, False, "axis labels, units, annotations")]
        for y, (name, size, bold, sample) in zip((1.95, .95, .12, -.6, -1.22, -1.82), samples):
            yield text(f"{name}, {size}", Size.LABEL, C.muted).move_to(P(Layout.LEFT, y), LEFT)
            yield text(sample, size, bold=bold).move_to(P(-3.2, y), LEFT)
        yield text(r"Colours in equations: \texttt{\textbackslash eeg\{z\}}, \texttt{\textbackslash img\{y\}}, \dots{} \quad "
                   r"$\cos(\eeg{z}, \img{y_i})$", Size.LABEL, C.muted).move_to(P(0, -2.55))


class S03_Layout(VideoScene):
    """Zones measured with braces around a real frame."""

    def construct(self):
        _, ys = vectors()
        n = Net()
        x = Img(norm(n.X), eeg_colormap(), [P(-5.9, 2.0), P(-2.7, 2.0), P(-5.9, .25), P(-2.7, .25)])
        ph = Photo("zebra", 1.75, P(-4.3, -1.5))
        z = Vol(4.1, 1.15, .2, 1.95, .42, C.eeg, rows=16, base=.62, values=vectors()[0])
        y = Vol(4.1, -1.5, .2, 1.95, .42, C.image, rows=16, base=.62, values=ys["cat"])
        a, b = arrow(P(-2.5, 1.12), P(3.9, 1.12)), arrow(P(-3.2, -1.5), P(3.9, -1.5), C.muted)
        dino = VGroup(text("DINOv2", Size.CAPTION), frozen_tag()).arrange(RIGHT, buff=.25).move_to(P(.4, -1.1))
        shot = snapshot(place_title(text("From brain signal to image", Size.SECTION, bold=True)), x, ph, *z, *y, a, b,
                        text(r"\cnn{CNN} or \tfm{Transformer}", Size.CAPTION).move_to(P(.6, 1.5)), dino,
                        math("z", 46, C.eeg).move_to(P(5.1, 1.15)), math("y", 46, C.image).move_to(P(5.1, -1.5)),
                        Caption("Both branches give a vector in the same space."), width=Layout.WIDTH * .7)
        s, c = .7, P(-.78, .45)
        self.add(framed(shot.move_to(c)))
        at = lambda u, v: P(u, v) * s + c
        top, bottom = Layout.HEIGHT / 2, -Layout.HEIGHT / 2
        for hi, lo, name in ((top - .1, 2.7, "title"), (2.6, -2.75, "content"), (-2.85, bottom + .1, "caption")):
            br = BraceBetweenPoints(at(Layout.WIDTH / 2, lo), at(Layout.WIDTH / 2, hi), RIGHT, buff=.14, color=C.text, sharpness=1.2)
            self.add(br, text(name, Size.CAPTION).next_to(br, RIGHT, buff=.15))
        w = Layout.INNER_WIDTH / 3
        for i, name in enumerate(("input", "model", "output")):
            br = BraceBetweenPoints(at(Layout.LEFT + i * w + .08, bottom), at(Layout.LEFT + (i + 1) * w - .08, bottom), DOWN,
                                    buff=.14, color=C.muted)
            self.add(br, baseline(text(name, Size.CAPTION, C.muted).next_to(br, DOWN, buff=.12), -3.2, int(name == "input")))
        self.add(*[DashedLine(at(Layout.LEFT, v), at(Layout.RIGHT, v), color=C.line, stroke_width=1.5, dash_length=.06)
                   for v in (2.65, -2.8)])


def whole(n):
    """Every piece of the pipeline, without the loss."""
    return [n.x_img, n.x_lab, n.photo, n.either, n.arrows(), *n.cnn, n.t0, *n.ts, n.d0, n.d_photo, n.d_cut, *n.ds, *n.outs(),
            n.z, n.y, n.zl, n.yl, n.b01(.45), n.b12(.55), n.b23(.5), n.t_proj(), n.t_att(0, 3), n.t_att(1, 6),
            n.d_att(-1, 14), n.d_att(0, 15), n.d_att(1, 21), n.cl, n.tl, n.dl, n.names]


class S04_Rhythm(Board):
    TITLE = "Rhythm: one idea at a time"
    CAPTION = "Only one thing moves. The rest is darkened, and a sentence says what happens."

    def content(self):
        n = Net()
        say = (lines("1. The new EEG", "goes through the", r"encoder: we get $\eeg{z}$."),
               lines("2. DINOv2 turns", "each test image", r"into a vector $\img{y}$."))
        for x, lane, s in zip(columns(2), ("image", "eeg"), say):
            yield framed(snapshot(*whole(n), veil(lane), s.move_to(P(4.3, .75), LEFT), width=6.1).move_to(P(x, .8)))
        slow, fast = PipelineTrainTest.IMAGES[0], PipelineTrainTest.IMAGES[-1]
        rules = ((f"{Time.READ:g} s", r"to read\\a sentence"), (f"{Time.LAYER:g} s", r"per layer,\\without any stop"),
                 (rf"{slow:g} s $\rightarrow$ {fast:g} s", r"first example slow,\\the next ones faster"),
                 (f"{Time.PERIOD:g} s", r"on each period\\of the EEG"))
        for x, (value, what) in zip(columns(4), rules):
            yield text(value, Size.BODY, bold=True).move_to(P(x, -1.55))
            yield text(what, Size.LABEL, C.muted).move_to(P(x, -2.25))


# ------------------------------------------------------------------------------- pieces
class S05_Layers(Board):
    TITLE = "Layers are 3-D boxes"
    CAPTION = "Colour of the box: which network. Cells on the side: the neurons."

    def content(self):
        n = Net()
        items = ((n.c1, 1.75, "CNN", C.cnn, r"one slice =\\one feature map", "Vol"),
                 (n.ts[0], 1.75, "Transformer", C.transformer, r"one slab =\\one token", "Tokens"),
                 (n.ds[0], 1.75, "DINOv2", C.frozen, r"grey and snowflake:\\frozen", "Vol"),
                 (n.z, 1.3, "$z$", C.eeg, r"vector of\\the EEG", "Vol"), (n.y, 1.3, "$y$", C.image, r"vector of\\the image", "Vol"))
        for x, (m, k, name, color, what, kind) in zip(columns(5), items):
            yield Group(*m.submobjects).scale(k).move_to(P(x, 1.0))
            title = text(name, Size.BODY, color)
            if name == "DINOv2":
                title = VGroup(text(name, Size.BODY), snowflake()).arrange(RIGHT, buff=.15)
            yield title.move_to(P(x, -.95))
            yield text(what, Size.LABEL, C.muted).move_to(P(x, -1.65))
            yield code(kind).move_to(P(x, -2.35))


class S06_Links(Board):
    TITLE = "Windows, links and arrows"
    CAPTION = "White: what one neuron reads in the layer before. It never stops between two layers."

    def content(self):
        n = Net()
        items = (((n.c0, n.c1, n.b01(.45)), "convolution window", "beam"),
                 ((n.ts[0], n.ts[1], n.t_att(0, 3)), "attention: strong line, high weight", r"Net.t\_att"),
                 ((n.ds[0], n.ds[1], n.d_att(0, 15)), "the same for image patches", r"Net.d\_att"))
        for x, (m, what, kind) in zip(columns(3), items):
            yield Group(*m).scale(1.35).move_to(P(x, 1.25))
            yield text(what, Size.LABEL).move_to(P(x, -.2))
            yield code(kind).move_to(P(x, -.6))
        a, b, c = columns(3)
        yield arrow(P(a - 1.2, -1.6), P(a + 1.2, -1.6), C.muted)
        yield curved(P(b - 1.1, -1.75), P(b + 1.1, -1.35), -.5, C.muted)
        yield elbow(P(c - 1.1, -1.3), P(c + .9, -1.9), C.eeg)
        for x, what, kind in ((a, "data goes in", "arrow"), (b, "one encoder or the other", "curved"), (c, r"$\eeg{z}$ or $\img{y}$ goes to the loss", "elbow")):
            yield VGroup(text(what, Size.LABEL), code(kind)).arrange(RIGHT, buff=.25).move_to(P(x, -2.35))


class S07_Pipeline(PipelineTraining):
    """Last frame of the training pass."""


class S08_EEGTimeline(EEGTimeline):
    """Last frame: the whole second."""


class S09_EEGPeriod(EEGTimeline):
    """One period, opened."""

    STILL = 1


class S10_Photos(Board):
    TITLE = "Photos and vectors"
    CAPTION = "Real COCO photos, cropped to a square. Authors in assets/CREDITS.md."

    def content(self):
        zv, ys = vectors()
        for i, k in enumerate(["zebra", *BANK]):
            yield Photo(k, 1.22, P(-5.68 + 1.42 * i, 1.6))
            yield baseline(text(k, Size.LABEL, C.muted).move_to(P(-5.68 + 1.42 * i, 0)), .62, int(k[0] in "gp"))
        for x, k, what, col in ((-5.2, "dog", "predicted image", C.eeg), (-2.6, "cat", "image really seen", C.correct), (0, "pizza", "the others", None)):
            ph = Photo(k, 1.5, P(x, -1.0))
            yield ph
            if col:
                yield photo_frame(ph, col)
            else:
                ph.set_opacity(.45)
            yield baseline(text(what, Size.LABEL).move_to(P(x, 0)), -2.2, int(what[0] == "p"))
        for x, v, col, name in ((3.1, zv, C.eeg, "z"), (5.0, ys["cat"], C.image, "y")):
            yield Vol(x, -1.2, .2, 1.95, .42, col, rows=16, base=.62, values=v)
            yield math(name, 46, col).move_to(P(x - .45, -1.2))


class S11_Losses(Board):
    TITLE = "Losses"
    CAPTION = "White frames: the right pairs, on the diagonal."

    def content(self):
        matrix = SimilarityMatrix(B=5).move_to(P(-4.2, .1))
        yield matrix
        yield text(r"$s_{ij} = \cos(\eeg{z_i}, \img{y_j})$, illustrative values", Size.LABEL, C.muted).next_to(matrix, DOWN, buff=.2)
        yield EquationCard("MSE", r"\mathcal{L}_{\mathrm{MSE}} = \frac{1}{B}\sum_i \lVert \eeg{\hat z_i} - \img{\hat y_i} \rVert^2",
                           "regression: each pair on its own", C.mse, width=7.0, height=2.6).move_to(P(2.8, 1.3))
        yield EquationCard("CLIP", r"\mathcal{L}_{\mathrm{CLIP}} = -\frac{1}{B}\sum_i \log \frac{\exp(s_{ii}/\tau)}{\sum_j \exp(s_{ij}/\tau)}",
                           r"contrastive: the right image must beat the $B-1$ others", C.clip, width=7.0, height=2.6).move_to(P(2.8, -1.45))


class S12_LossLandscapes(LossLandscapes):
    """Last frame: both losses side by side."""

    def construct(self):
        super().construct()
        self.t["clock"].set_value(20)  # `-s` skips the frames: camera of the video at 20 s, clear ticks
        for _ in range(2):             # first the camera, then the labels that follow it
            for m in self.mobjects:
                m.update(0)


class S13_Ranking(PipelineTrainTest):
    """Last frame of the test: prediction, image really seen, Top-1 and Top-5."""

    def construct(self):
        zv, ys = vectors()
        vec = lambda col, v: Vol(0, 0, .2, 1.95, .42, col, rows=16, base=.62, values=v)
        bank, thumbs, z = {b: vec(C.image, ys[b]) for b in BANK}, {b: Photo(b, .31) for b in BANK}, vec(C.eeg, zv)
        self.add(*bank.values(), *thumbs.values(), z.img)
        self.ranking(Net(), bank, thumbs, z)


class S14_Results(Board):
    TITLE = "Results table"
    CAPTION = "Mean and s.d. over 3 seeds. Nothing is filled in before it is measured."

    def content(self):
        yield ResultsTable()


class S15_Cards(Board):
    TITLE = "Cards"
    CAPTION = "Full-screen cards, shown here at reduced size."

    def content(self):
        title = TitleCard("Which image are you looking at?", "Decoding seen images from EEG with a CNN and a small Transformer",
                          r"Julien Pigeon \quad Adam Mounir \quad Kenzo Dubreuil")
        for card, x, name in ((title, columns(2)[0], "TitleCard"), (SectionCard(5, "The CNN"), columns(2)[1], "SectionCard")):
            f = framed(snapshot(card, width=6.1).move_to(P(x, .4)))
            yield f
            yield code(name).next_to(f, DOWN, buff=.2)
