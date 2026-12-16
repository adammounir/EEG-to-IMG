"""Cards, tables and marks. They only use the theme: no hard-coded colour or font size.

The similarities are illustrative: nothing in this file is a result of the project.
"""

from __future__ import annotations


import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Animation,
    Circle,
    Line,
    Rectangle,
    RoundedRectangle,
    Square,
    Transform,
    VGroup,
    VMobject,
)

from .theme import (
    C,
    Layout,
    Size,
    Stroke,
    Time,
    VideoScene,
    fit_width,
    math,
    place_caption,
    place_title,
    ramp,
    set_baseline,
    text,
)

__all__ = [
    "CheckMark", "CrossMark", "SimilarityMatrix", "ResultsTable",
    "TitleCard", "SectionCard", "Caption", "EquationCard", "Board",
]


# -------------------------------------------------------------------------------- icons
class CheckMark(VGroup):
    """Right answer: neutral disc with a check mark (green is reserved for CLIP)."""

    def __init__(self, height: float = 0.36) -> None:
        disc = Circle(radius=0.5, fill_color=C.correct, fill_opacity=1, stroke_width=0)
        tick = VMobject(stroke_color=C.bg, stroke_width=Stroke.NORMAL * height / 0.3)
        tick.set_points_as_corners([[-0.24, 0.0, 0], [-0.06, -0.2, 0], [0.26, 0.2, 0]])
        super().__init__(disc, tick)
        self.scale_to_fit_height(height)


class CrossMark(VGroup):
    """Wrong answer: vermillion disc with a cross."""

    def __init__(self, height: float = 0.36) -> None:
        disc = Circle(radius=0.5, fill_color=C.wrong, fill_opacity=1, stroke_width=0)
        style = {"color": C.bg, "stroke_width": Stroke.NORMAL * height / 0.3}
        a = Line([-0.2, -0.2, 0], [0.2, 0.2, 0], **style)
        b = Line([-0.2, 0.2, 0], [0.2, -0.2, 0], **style)
        super().__init__(disc, a, b)
        self.scale_to_fit_height(height)


# -------------------------------------------------------------------------- similarities
class SimilarityMatrix(VGroup):
    """B x B matrix of s_ij = cos(z_i, y_j) for CLIP. The diagonal holds the right pairs.

    The values are illustrative.
    """

    def __init__(self, B: int = 5, cell: float = 0.72, seed: int = 4) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        self.values = rng.uniform(0.05, 0.45, (B, B))
        np.fill_diagonal(self.values, rng.uniform(0.8, 1.0, B))
        self.cells, self.diagonal = VGroup(), VGroup()
        self.row_labels, self.col_labels = VGroup(), VGroup()
        grid = [[Square(cell, fill_color=ramp(C.clip, self.values[i, j]), fill_opacity=1,
                        stroke_width=0)
                 .move_to([(j - (B - 1) / 2) * (cell + 0.05), ((B - 1) / 2 - i) * (cell + 0.05), 0])
                 for j in range(B)] for i in range(B)]
        for i in range(B):
            for j in range(B):
                self.cells.add(grid[i][j])
            self.row_labels.add(math(f"z_{i + 1}", Size.CAPTION, C.eeg)
                                .next_to(grid[i][0], LEFT, buff=0.2))
            self.col_labels.add(math(f"y_{i + 1}", Size.CAPTION, C.image)
                                .next_to(grid[0][i], UP, buff=0.2))
            border = Square(cell, stroke_color=C.correct, stroke_width=Stroke.THICK * 0.8)
            entry = math(f"s_{{{i + 1}{i + 1}}}", Size.LABEL)
            self.diagonal.add(VGroup(border, entry).move_to(grid[i][i]))
        self.grid = grid
        self.add(self.cells, self.row_labels, self.col_labels, self.diagonal)

    def row(self, i: int) -> VGroup:
        """Cells of row i (one EEG trial against all the images of the batch)."""
        return VGroup(*self.grid[i])


# ------------------------------------------------------------------------------- results
class ResultsTable(VGroup):
    """Encoder x (MSE, CLIP), Top-1 / Top-5. Cells say "to measure" until we have real numbers.

    Pass the real values with ``results``, e.g. ``{("cnn", "clip"): "12.3 / 34.5"}``, or reveal
    them on screen with ``reveal("cnn", "clip", "12.3 / 34.5")``.
    """

    ROWS = ("chance", "eegnet", "cnn", "transformer")
    COLS = ("mse", "clip")
    PLACEHOLDER = "to measure"

    def __init__(self, results: dict[tuple[str, str], str] | None = None) -> None:
        super().__init__()
        results = results or {}
        names = {"chance": "Chance level", "eegnet": "EEGNet (reference)",
                 "cnn": "CNN (ours)", "transformer": "Transformer (ours)"}
        x = {"name": -5.2, "mse": 1.2, "clip": 4.4}
        row_h, top = 0.78, 1.9
        self.entries: dict[tuple[str, str], VMobject] = {}
        self.rows: dict[str, VGroup] = {}

        header = VGroup(text("Encoder", Size.CAPTION, C.muted).move_to([x["name"], top, 0], LEFT))
        for col, name in (("mse", "MSE"), ("clip", "CLIP")):
            color = getattr(C, col)
            title = text(name, Size.BODY, color, bold=True)
            sub = text("Top-1 / Top-5", Size.LABEL, C.muted)
            header.add(VGroup(title, sub).arrange(DOWN, buff=0.08).move_to([x[col], top, 0]))
        self.header = header
        self.add(header)

        def rule(y: float, width: float) -> Line:
            return Line([-5.6, y, 0], [6.0, y, 0], color=C.line, stroke_width=width)

        self.add(rule(top + 0.55, Stroke.NORMAL), rule(top - 0.55, Stroke.THIN))
        for i, row in enumerate(self.ROWS):
            y = top - 1.05 - i * row_h
            ours = row in ("cnn", "transformer")
            label = text(names[row], Size.CAPTION, C.text if ours else C.muted)
            set_baseline(label.move_to([x["name"], y, 0], LEFT), y - 0.11)
            line = VGroup(label)
            if ours:  # colour chip of the encoder
                line.add(Square(0.18, fill_color=getattr(C, row), fill_opacity=1, stroke_width=0)
                         .move_to([x["name"] - 0.28, y, 0]))
            for col in self.COLS:
                entry = self._entry(row, col, results.get((row, col)))
                self.entries[row, col] = entry.move_to([x[col], y, 0])
                line.add(entry)
            self.rows[row] = line
            self.add(line)
        self.add(rule(top - 1.05 - len(self.ROWS) * row_h + row_h / 2 - 0.05, Stroke.NORMAL))
        self.move_to(ORIGIN)

    def _entry(self, row: str, col: str, value: str | None) -> VMobject:
        if value is not None:
            return text(value, Size.CAPTION, bold=row in ("cnn", "transformer"))
        if row == "chance":
            return math(r"1/N \;\;/\;\; 5/N", Size.CAPTION, C.muted)
        if (row, col) == ("eegnet", "mse"):
            return text("--", Size.CAPTION, C.muted)
        return text(rf"\textit{{{self.PLACEHOLDER}}}", Size.LABEL, C.muted)

    def reveal(self, row: str, col: str, value: str) -> Animation:
        """Replace a "to measure" cell by a measured value."""
        entry = self.entries[row, col]
        return Transform(entry, self._entry(row, col, value).move_to(entry), run_time=Time.ENTER)


# --------------------------------------------------------------------------------- cards
class TitleCard(VGroup):
    """Opening card: title, subtitle, authors."""

    def __init__(self, title: str, subtitle: str | None = None, authors: str | None = None) -> None:
        super().__init__(text(title, Size.TITLE, bold=True))
        if subtitle:
            self.add(text(subtitle, Size.BODY, C.muted))
        if authors:
            self.add(text(authors, Size.CAPTION, C.muted))
        for m in self:
            fit_width(m, Layout.INNER_WIDTH)
        self.arrange(DOWN, buff=Layout.GAP_M)
        if authors:
            self[-1].shift(Layout.GAP_M * DOWN)
        self.move_to(ORIGIN)


class SectionCard(VGroup):
    """Section opener: title, and a progress bar of the sections of the video."""

    def __init__(self, number: int, title: str, n_sections: int = 10) -> None:
        heading = fit_width(text(title, Size.SECTION, bold=True), Layout.INNER_WIDTH)
        steps = VGroup(*[
            Rectangle(width=0.5, height=0.07, stroke_width=0, fill_opacity=1,
                      fill_color=C.text if i < number else C.line)
            for i in range(n_sections)
        ]).arrange(RIGHT, buff=0.1)
        super().__init__(heading, steps)
        self.arrange(DOWN, buff=Layout.GAP_M).move_to(ORIGIN)


class Caption(VGroup):
    """One-line caption, already placed in the caption zone at the bottom."""

    def __init__(self, content: str) -> None:
        super().__init__(text(content, Size.CAPTION))
        place_caption(self)


class EquationCard(VGroup):
    """Panel with a name, an equation and a one-line explanation."""

    def __init__(
        self, name: str, equation: str, explanation: str,
        color: str | None = None, width: float = 6.0, height: float = 3.2,
    ) -> None:
        color = color or C.text
        panel = RoundedRectangle(
            width=width, height=height, corner_radius=Layout.CORNER,
            fill_color=C.surface, fill_opacity=1, stroke_color=color, stroke_width=Stroke.THIN,
        )
        self.name_label = text(name, Size.BODY, color, bold=True)
        self.equation = math(equation, Size.BODY)
        self.explanation = text(explanation, Size.LABEL, C.muted)
        inner = width - 2 * Layout.GAP_M
        for m in (self.name_label, self.equation, self.explanation):
            fit_width(m, inner)
        left = panel.get_corner(UP + LEFT) + Layout.GAP_M * RIGHT + 0.25 * DOWN
        self.name_label.move_to(left, aligned_edge=UP + LEFT)
        self.explanation.move_to(panel.get_bottom() + 0.22 * UP, aligned_edge=DOWN)
        middle = (self.name_label.get_center()[1] + self.explanation.get_top()[1]) / 2
        self.equation.move_to([0, middle, 0])
        super().__init__(panel, self.name_label, self.equation, self.explanation)


class Board(VideoScene):
    """Board of the charter: title zone, ``content()``, one-line caption."""

    TITLE = CAPTION = ""

    def construct(self):
        self.add(place_title(text(self.TITLE, Size.SECTION, bold=True)), Caption(self.CAPTION), *self.content())

    def content(self):
        raise NotImplementedError
