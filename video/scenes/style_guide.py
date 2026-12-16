"""Graphic charter: one board per topic.

Stills of all the boards:   manim -s -qh -a scenes/style_guide.py
Animated tour:              manim -ql scenes/style_guide.py StyleGuide
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manim import (  # noqa: E402
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Group,
    Line,
    Mobject,
    Rectangle,
    RoundedRectangle,
    VGroup,
)

from style import (  # noqa: E402
    ROLES,
    Block,
    C,
    Caption,
    CheckMark,
    ConvKernel,
    EEGMatrix,
    EEGTraces,
    EmbeddingVector,
    EquationCard,
    FlowArrow,
    ImageCard,
    Layout,
    PatchTokens,
    RankingList,
    ResultsTable,
    SectionCard,
    SimilarityMatrix,
    Size,
    Stroke,
    Time,
    TitleCard,
    VideoScene,
    columns,
    contrast_ratio,
    enter,
    enter_group,
    leave,
    place_title,
    set_baseline,
    simulate_cvd,
    text,
)


def code(name: str, size: float = Size.LABEL) -> Mobject:
    """Name of a component, in typewriter font."""
    return text(rf"\texttt{{{name}}}", size, C.muted)


def board(title: str, caption: str, *content: Mobject) -> Group:
    """Standard board: title zone, content, caption zone."""
    return Group(place_title(text(title, Size.SECTION, bold=True)), *content, Caption(caption))


# ------------------------------------------------------------------------------- boards
def palette() -> Group:
    swatches = VGroup()
    for x, (field, name, role) in zip(columns(len(ROLES)), ROLES):
        color = getattr(C, field)
        chip = RoundedRectangle(width=1.55, height=1.0, corner_radius=Layout.CORNER,
                                fill_color=color, fill_opacity=1, stroke_width=0)
        chip.move_to([x, 1.9, 0])
        label = text(name, Size.LABEL, color, bold=True).next_to(chip, DOWN, buff=0.15)
        info = text(rf"{color.lstrip('#')}\\{contrast_ratio(color, C.bg):.1f}:1", Size.LABEL, C.muted)
        swatches.add(VGroup(chip, label, info.move_to([x, 0.62, 0])))

    strips = VGroup()
    for y, kind in ((-0.55, "deuteranopia"), (-1.2, "protanopia")):
        for x, (field, _, _) in zip(columns(len(ROLES)), ROLES):
            strips.add(Rectangle(width=1.55, height=0.28, stroke_width=0, fill_opacity=1,
                                 fill_color=simulate_cvd(getattr(C, field), kind)).move_to([x, y, 0]))
        strips.add(text(f"seen with {kind}", Size.LABEL, C.muted)
                   .move_to([Layout.LEFT + 0.14, y + 0.31, 0], aligned_edge=LEFT))

    ours = Block("Ours", kind="ours", width=1.9, height=0.75)
    frozen = Block("Pretrained", kind="frozen", width=2.1, height=0.75)
    data = Block("Data", kind="data", width=1.9, height=0.75)
    right = VGroup(CheckMark(0.45), text("right answer", Size.LABEL)).arrange(RIGHT, buff=0.15)
    states = VGroup(ours, frozen, data, right)
    for x, item in zip(columns(4), states):
        item.move_to([x, -2.3, 0])
    frozen.shift((-2.3 - frozen.box.get_y()) * UP)
    return board("Palette: one colour, one concept",
                 "Colour never works alone: there is always a label, an icon or a border style.",
                 swatches, strips, states)


def typography() -> Group:
    samples = [
        ("Title", Size.TITLE, True, "Which image is it?"),
        ("Section", Size.SECTION, True, "The data: Alljoined-1"),
        ("Body", Size.BODY, False, r"One trial is a matrix $\eeg{X} \in \mathbb{R}^{64\times 120}$"),
        ("Caption", Size.CAPTION, False, r"The encoder maps $\eeg{X}$ to $\eeg{z} = f_\theta(\eeg{X})$"),
        ("Label (minimum)", Size.LABEL, False, "axis labels, units, annotations"),
    ]
    rows = VGroup()
    for y, (name, size, bold, sample) in zip((1.9, 0.85, 0.0, -0.75, -1.45), samples):
        meta = text(f"{name}, {size}", Size.LABEL, C.muted).move_to([Layout.LEFT, y, 0], LEFT)
        rows.add(VGroup(meta, text(sample, size, bold=bold).move_to([-3.2, y, 0], LEFT)))
    sizes = text(r"Colours in equations: \texttt{\textbackslash eeg\{z\}}, "
                 r"\texttt{\textbackslash img\{y\}}, \dots{} \quad "
                 r"$s_{ij} = \cos(\eeg{z_i}, \img{y_j})$", Size.CAPTION)
    sizes.move_to([0, -2.35, 0])
    return board("Typography", "Times for text and maths (newtx), as in the CVPR report.", rows, sizes)


def layout() -> Group:
    def zone(top: float, bottom: float, name: str) -> VGroup:
        r = Rectangle(width=Layout.INNER_WIDTH, height=top - bottom,
                      color=C.line, stroke_width=Stroke.THIN).move_to([0, (top + bottom) / 2, 0])
        return VGroup(r, text(name, Size.LABEL, C.muted).move_to(r.get_corner(UP + RIGHT)
                      + 0.15 * (LEFT + DOWN), aligned_edge=UP + RIGHT))

    top = Layout.HEIGHT / 2 - Layout.MARGIN_Y
    zones = VGroup(zone(top, 2.75, "title zone"),
                   zone(Layout.CONTENT_TOP, Layout.CONTENT_BOTTOM, "content zone"),
                   zone(-2.9, -top, "caption zone"))
    thirds = VGroup(*[
        Block(f"column {i + 1}", kind="data", width=Layout.INNER_WIDTH / 3 - 0.5, height=1.4)
        .move_to([x, 0.75, 0]) for i, x in enumerate(columns(3))
    ])
    timing = VGroup(
        text(rf"exit {Time.FAST} s", Size.CAPTION),
        text(rf"enter {Time.ENTER} s", Size.CAPTION),
        text(rf"move {Time.MOVE} s", Size.CAPTION),
        text(rf"emphasis {Time.EMPHASIS} s", Size.CAPTION),
        text(rf"hold {Time.HOLD} s", Size.CAPTION),
    )
    bars = VGroup()
    for x, item, t in zip(columns(5), timing,
                          (Time.FAST, Time.ENTER, Time.MOVE, Time.EMPHASIS, Time.HOLD)):
        set_baseline(item.move_to([x, 0, 0]), -1.55)
        bars.add(Line(ORIGIN, t * 1.2 * RIGHT, color=C.text, stroke_width=Stroke.THICK)
                 .move_to([x, -1.9, 0]))
    return board("Layout and timings", "Caption zone: one line, one idea.",
                 zones, thirds, timing, bars)


def blocks() -> Group:
    ours = Block(r"Encoder $f_\theta$", "CNN or Transformer", "ours")
    cnn = Block("CNN", "ours", "ours", C.cnn)
    transformer = Block("Transformer", "ours", "ours", C.transformer)
    loss = Block("Loss", "MSE or CLIP", "ours", (C.mse, C.clip))
    frozen = Block("DINOv2", "image model", "frozen")
    data = Block("Image", "input", "data")
    top = VGroup(ours, cnn, transformer)
    bottom = VGroup(data, frozen, loss)
    names = VGroup()
    for row, y in ((top, 1.35), (bottom, -1.15)):
        for x, b in zip(columns(3), row):
            b.shift([x - b.box.get_x(), y - b.box.get_y(), 0])
    for b, name in ((ours, 'kind="ours"'), (cnn, "color=C.cnn"),
                    (transformer, "color=C.transformer"), (data, 'kind="data"'),
                    (frozen, 'kind="frozen"'), (loss, "color=(C.mse, C.clip)")):
        names.add(code(name).next_to(b.box, DOWN, buff=0.2))
    arrows = VGroup(FlowArrow(data, frozen), FlowArrow(frozen, loss))
    return board("Blocks and arrows",
                 "Tinted and solid: written by us. Grey and dashed: pretrained and frozen.",
                 top, bottom, names, arrows)


def eeg() -> Group:
    traces = EEGTraces(n_channels=8, width=5.0, height=3.4)
    traces.shift([columns(2)[0] - traces.frame.get_x(), 0.35 - traces.frame.get_y(), 0])
    matrix = EEGMatrix(width=5.2, height=3.4)
    matrix.shift([columns(2)[1] + 0.2 - matrix.border.get_x(), 0.35 - matrix.border.get_y(), 0])
    names = VGroup(code("EEGTraces").move_to([columns(2)[0], -2.55, 0]),
                   code("EEGMatrix").move_to([columns(2)[1] + 0.2, -2.55, 0]))
    return board("EEG signal", r"The same trial, as traces and as the input matrix "
                 r"$\eeg{X} \in \mathbb{R}^{64 \times 120}$.", traces, matrix, names)


def vectors_images() -> Group:
    z = EmbeddingVector("z", color=C.eeg, seed=1)
    y = EmbeddingVector("y", color=C.image, seed=2)
    row = EmbeddingVector("z", color=C.eeg, direction=RIGHT, seed=1, dim_label=None)
    left = VGroup(z, y).arrange(RIGHT, buff=0.9).move_to([-4.6, 0.6, 0])
    row.move_to([-4.6, -2.1, 0])
    cards = VGroup(*[ImageCard(k, size=1.3, label=k) for k in ImageCard.KINDS])
    for i, card in enumerate(cards):
        card.shift([-0.4 + 1.75 * (i % 4), 1.75 - 1.95 * (i // 4), 0] - card.frame.get_center())
    right, wrong = ImageCard("sea", 1.1), ImageCard("tree", 1.1)
    marks = VGroup(VGroup(right, right.mark("correct")), code('mark("correct")'),
                   VGroup(wrong, wrong.mark("wrong")), code('mark("wrong")'))
    marks.arrange(RIGHT, buff=0.3).move_to([2.35, -2.0, 0])
    return board("Vectors and images",
                 r"Blue: from the brain. Orange: from the image. Both live in $\mathbb{R}^{1536}$.",
                 left, row, cards, marks)


def conv() -> Group:
    content = Group()
    for x, axis, progress, name in (
        (columns(2)[0] + 0.2, "time", 0.42, "temporal convolution"),
        (columns(2)[1] + 0.2, "space", 0.6, "spatial convolution"),
    ):
        matrix = EEGMatrix(width=5.2, height=2.9)
        matrix.shift([x - matrix.border.get_x(), 0.2 - matrix.border.get_y(), 0])
        kernel = ConvKernel(matrix, axis).at(progress)
        label = VGroup(text(name, Size.CAPTION, C.cnn),
                       code(f'ConvKernel(axis="{axis}")')).arrange(DOWN, buff=0.12)
        content.add(matrix, kernel, label.move_to([x, -2.35, 0]))
    return board("Convolution kernels",
                 "First: which rhythms? One filter slides over time. Then: which electrodes?", content)


def tokens() -> Group:
    patches = PatchTokens(width=11.6, patch_height=1.2)
    patches.move_to([0.0, 1.0, 0])
    arcs = patches.attention(query=4)
    names = VGroup(
        text("attention from token 5 (illustrative)", Size.LABEL, C.transformer)
        .move_to([Layout.LEFT, -2.5, 0], LEFT),
        text(r"patch: 64 electrodes $\times$ 0.1 s", Size.LABEL, C.muted)
        .move_to([Layout.RIGHT, -2.1, 0], RIGHT),
        text(r"token: 128 dimensions", Size.LABEL, C.muted).move_to([Layout.RIGHT, -2.5, 0], RIGHT),
    )
    return board("Patches, tokens and attention",
                 "Ten patches of 0.1 s become ten tokens, and each token looks at the others.",
                 patches, arcs, names)


def losses() -> Group:
    matrix = SimilarityMatrix(B=5).move_to([-4.2, 0.1, 0])
    name = text(r"$s_{ij} = \cos(\eeg{z_i}, \img{y_j})$, illustrative values", Size.LABEL, C.muted)
    name.next_to(matrix, DOWN, buff=0.2)
    mse = EquationCard(
        "MSE",
        r"\mathcal{L}_{\mathrm{MSE}} = \frac{1}{B}\sum_i \lVert \eeg{\hat z_i} - \img{\hat y_i} \rVert^2",
        "regression: each pair on its own", C.mse, width=7.0, height=2.6,
    ).move_to([2.8, 1.3, 0])
    clip = EquationCard(
        "CLIP",
        r"\mathcal{L}_{\mathrm{CLIP}} = -\frac{1}{B}\sum_i \log "
        r"\frac{\exp(s_{ii}/\tau)}{\sum_j \exp(s_{ij}/\tau)}",
        r"contrastive: the right image must beat the $B-1$ others", C.clip, width=7.0, height=2.6,
    ).move_to([2.8, -1.45, 0])
    return board("Losses", "Thick outline: the right pairs, on the diagonal.", matrix, name, mse, clip)


def ranking() -> Group:
    ranking_list = RankingList(card=1.45).move_to([0, 0.2, 0])
    return board("Ranking and Top-k",
                 "The right image is ranked 2nd: Top-1 is wrong, Top-5 is right.", ranking_list)


def results() -> Group:
    return board("Results table", "Mean and s.d. over 3 seeds. Nothing is filled in before it is measured.",
                 ResultsTable().move_to([0, 0, 0]))


def cards() -> Group:
    title = TitleCard("Which image are you looking at?",
                      "Decoding seen images from EEG with a CNN and a small Transformer",
                      r"Julien Pigeon \quad Adam Mounir")
    section = SectionCard(5, "The CNN")
    frames = VGroup()
    for card, x in ((title, columns(2)[0]), (section, columns(2)[1])):
        frame = Rectangle(width=Layout.WIDTH, height=Layout.HEIGHT, color=C.line,
                          stroke_width=Stroke.NORMAL)
        frames.add(VGroup(frame, card).scale(0.43).move_to([x, 0.4, 0]))
    names = VGroup(code("TitleCard").next_to(frames[0], DOWN, buff=0.2),
                   code("SectionCard").next_to(frames[1], DOWN, buff=0.2))
    return board("Cards", "Full-screen cards, shown here at reduced size.", frames, names)


# ------------------------------------------------------------------------------- scenes
def _still(name: str, builder: Callable[[], Group]) -> type[VideoScene]:
    """Scene that only shows one board (made for ``manim -s``)."""

    def construct(self: VideoScene) -> None:
        self.add(builder())

    return type(name, (VideoScene,), {"construct": construct, "__module__": __name__})


BOARDS: dict[str, Callable[[], Group]] = {
    "S01_Palette": palette,
    "S02_Typography": typography,
    "S03_Layout": layout,
    "S04_Blocks": blocks,
    "S05_EEG": eeg,
    "S06_Vectors": vectors_images,
    "S07_Convolution": conv,
    "S08_Tokens": tokens,
    "S09_Losses": losses,
    "S10_Ranking": ranking,
    "S11_Results": results,
    "S12_Cards": cards,
}
globals().update({name: _still(name, builder) for name, builder in BOARDS.items()})


class StyleGuide(VideoScene):
    """Animated tour of all the boards."""

    def construct(self) -> None:
        for name, builder in BOARDS.items():
            self.next_section(name)
            title, *content, caption = builder()
            self.play(enter(title, direction=RIGHT))
            self.play(enter_group(*content))
            self.play(enter(caption))
            self.wait(Time.HOLD)
            self.play(leave(title, *content, caption))
