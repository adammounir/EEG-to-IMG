"""Reusable visual components. They only use the theme: no hard-coded colour or font size.

Everything that looks like data here (EEG, vectors, similarities, rankings) is synthetic and
only illustrates the method. Nothing in this file is a result of the project.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from manim import (
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UP,
    Animation,
    Arc,
    Arrow,
    Circle,
    CurvedArrow,
    DashedLine,
    DashedVMobject,
    Dot,
    Ellipse,
    Group,
    ImageMobject,
    Line,
    Mobject,
    Polygon,
    Rectangle,
    RoundedRectangle,
    Square,
    Transform,
    VGroup,
    VMobject,
)
from manim.constants import RESAMPLING_ALGORITHMS

from .theme import (
    C,
    Ease,
    Layout,
    Size,
    Stroke,
    Time,
    eeg_colormap,
    fit_width,
    math,
    place_caption,
    ramp,
    ramp_array,
    set_baseline,
    text,
)

__all__ = [
    "N_ELECTRODES", "N_TIMES", "SFREQ", "T_MIN", "T_MAX", "simulate_eeg",
    "LockIcon", "CheckMark", "CrossMark",
    "Block", "FlowArrow", "EEGTraces", "EEGMatrix", "EmbeddingVector", "ImageCard",
    "ConvKernel", "PatchTokens", "SimilarityMatrix", "RankingList", "ResultsTable",
    "TitleCard", "SectionCard", "Caption", "EquationCard",
]

# One trial of the project: 64 electrodes, -0.2 s to +0.8 s at 120 Hz.
N_ELECTRODES = 64
SFREQ = 120
T_MIN, T_MAX = -0.2, 0.8
N_TIMES = round((T_MAX - T_MIN) * SFREQ)


# ------------------------------------------------------------------------- synthetic EEG
def simulate_eeg(
    n_channels: int = N_ELECTRODES, duration: float = T_MAX - T_MIN, seed: int = 3
) -> np.ndarray:
    """Synthetic trial (n_channels, n_times), in units of its own standard deviation.

    1/f noise + a 10 Hz rhythm + an evoked response after t = 0 (peaks near 100, 170 and
    300 ms) that is stronger on some electrodes. Neighbouring electrodes look alike.
    """
    rng = np.random.default_rng(seed)
    n_times = round(duration * SFREQ)
    t = T_MIN + np.arange(n_times) / SFREQ

    # 1/f noise, then smoothed across electrodes.
    spectrum = rng.normal(size=(n_channels, n_times // 2 + 1, 2)) @ [1, 1j]
    spectrum /= np.maximum(np.arange(n_times // 2 + 1), 1) ** 0.9
    noise = np.fft.irfft(spectrum, n=n_times, axis=1)
    if n_channels >= 16:
        kernel = np.hanning(7) / np.hanning(7).sum()
        noise = np.apply_along_axis(np.convolve, 0, noise, kernel, mode="same")
    noise /= noise.std()

    position = np.linspace(0, 1, n_channels)[:, None]
    alpha = 0.45 * np.sin(2 * np.pi * 10 * t + 3 * position + 0.8) * (0.4 + position)
    evoked = sum(
        a * np.exp(-0.5 * ((t - peak) / width) ** 2)
        for a, peak, width in [(1.6, 0.10, 0.018), (-2.8, 0.17, 0.026), (2.0, 0.30, 0.060)]
    )
    gain = 0.25 + np.exp(-0.5 * ((position - 0.75) / 0.22) ** 2)
    signal = 0.65 * noise + alpha + gain * evoked
    return signal / signal.std()


# -------------------------------------------------------------------------------- icons
class LockIcon(VGroup):
    """Small padlock for frozen models."""

    def __init__(self, height: float = 0.2, color: str | None = None) -> None:
        color = color or C.frozen
        body = RoundedRectangle(
            width=1.0, height=0.8, corner_radius=0.12,
            fill_color=color, fill_opacity=1, stroke_width=0,
        )
        shackle = Arc(radius=0.3, start_angle=0, angle=np.pi, color=color, stroke_width=Stroke.NORMAL)
        shackle.next_to(body, UP, buff=-0.04)
        super().__init__(shackle, body)
        self.scale_to_fit_height(height)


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


# ------------------------------------------------------------------------------- blocks
class Block(VGroup):
    """Block of the pipeline, with the convention of Figure 1 of the proposal.

    - ``kind="ours"``: written by us. Tinted fill, solid border.
    - ``kind="frozen"``: pretrained and frozen. Grey, dashed border, "frozen" tag with a lock.
    - ``kind="data"``: an input or an output, neither trained nor frozen. Thin plain border.

    ``color`` is the concept colour of an "ours" block (default: EEG). Give two colours for a
    block that stands for two options, such as the loss (MSE or CLIP).
    """

    def __init__(
        self,
        label: str,
        sublabel: str | None = None,
        kind: str = "ours",
        color: str | Sequence[str] | None = None,
        width: float = 2.8,
        height: float = 1.4,
    ) -> None:
        super().__init__()
        shape = RoundedRectangle(width=width, height=height, corner_radius=Layout.CORNER)
        self.box: VMobject
        if kind == "ours":
            colors = [color or C.eeg] if color is None or isinstance(color, str) else list(color)
            shape.set_fill(colors if len(colors) > 1 else colors[0], opacity=0.22)
            shape.set_stroke(colors if len(colors) > 1 else colors[0], width=Stroke.NORMAL)
            shape.set_sheen_direction(RIGHT)
            self.box = shape
        elif kind == "frozen":
            fill = shape.copy().set_fill(C.frozen, opacity=0.14).set_stroke(width=0)
            border = DashedVMobject(
                shape.set_stroke(C.frozen, width=Stroke.NORMAL), num_dashes=44, dashed_ratio=0.55
            )
            self.box = VGroup(fill, border)
        elif kind == "data":
            self.box = shape.set_fill(C.surface, opacity=1).set_stroke(C.line, width=Stroke.THIN)
        else:
            raise ValueError(f"kind must be 'ours', 'frozen' or 'data', got {kind!r}")
        self.kind = kind

        self.label = VGroup(text(label, Size.BODY))
        if sublabel:
            self.label.add(text(sublabel, Size.LABEL, C.muted))
        for line in self.label:
            fit_width(line, width - 2 * Layout.GAP_S)
        # Fixed baselines, so that neighbouring blocks line up whatever their text is.
        set_baseline(self.label[0], 0.06 if sublabel else -0.13)
        if sublabel:
            set_baseline(self.label[1], -0.4)
        self.add(self.box, self.label)

        if kind == "frozen":
            tag = VGroup(LockIcon(0.22), text("frozen", Size.LABEL, C.frozen))
            tag.arrange(RIGHT, buff=0.1).next_to(shape, UP, buff=0.1)
            self.tag = tag
            self.add(tag)

    def port(self, direction: np.ndarray) -> np.ndarray:
        """Point of the border where an arrow should arrive (ignores the "frozen" tag)."""
        return self.box.get_critical_point(direction)


class FlowArrow(Arrow):
    """Arrow between two points or two components.

    ``flow(arrow)`` sends a dot of colour ``flow_color`` along it: the data that goes through.
    """

    def __init__(
        self,
        start: np.ndarray | Mobject,
        end: np.ndarray | Mobject,
        color: str | None = None,
        buff: float = 0.15,
        flow_color: str | None = None,
    ) -> None:
        self.flow_color = flow_color or C.text
        if isinstance(start, Mobject) and isinstance(end, Mobject):
            axis = end.get_center() - start.get_center()
            direction = (
                np.sign(axis[0]) * RIGHT if abs(axis[0]) >= abs(axis[1]) else np.sign(axis[1]) * UP
            )
            start = self._edge(start, direction)
            end = self._edge(end, -direction)
        super().__init__(
            start, end, buff=buff, color=color or C.muted, stroke_width=Stroke.NORMAL,
            tip_length=0.2, max_tip_length_to_length_ratio=0.5, max_stroke_width_to_length_ratio=50,
        )

    @staticmethod
    def _edge(mobject: Mobject, direction: np.ndarray) -> np.ndarray:
        if isinstance(mobject, Block):
            return mobject.port(direction)
        return mobject.get_critical_point(direction)


# ---------------------------------------------------------------------------------- EEG
class EEGTraces(VGroup):
    """Synthetic multichannel EEG, with image onset at t = 0 and a time axis.

    ``curves`` holds the traces; ``decoration`` the axis, the onset line and the labels.
    """

    def __init__(
        self,
        n_channels: int = 8,
        duration: float = T_MAX - T_MIN,
        width: float = 5.0,
        height: float = 3.0,
        show_labels: bool = True,
        seed: int = 3,
    ) -> None:
        super().__init__()
        self.duration, self.plot_width = duration, width
        full = simulate_eeg(duration=duration, seed=seed)
        picked = np.linspace(4, N_ELECTRODES - 6, n_channels).round().astype(int)
        data = full[picked]

        step = height / n_channels
        xs = np.linspace(-width / 2, width / 2, data.shape[1])
        self.curves = VGroup()
        for i, channel in enumerate(data):
            base = height / 2 - step * (i + 0.5)
            ys = base + 0.3 * step * np.clip(channel, -3.2, 3.2)
            curve = VMobject(stroke_color=C.eeg, stroke_width=Stroke.NORMAL * 0.75)
            curve.set_points_smoothly(np.stack([xs, ys, np.zeros_like(xs)], axis=1))
            self.curves.add(curve)

        self.frame = Rectangle(width=width, height=height, stroke_width=0)
        axis_y = -height / 2 - 0.1
        axis = Line([-width / 2, axis_y, 0], [width / 2, axis_y, 0],
                    color=C.line, stroke_width=Stroke.THIN)
        self.decoration = VGroup(axis)
        x0 = self._x(0.0)
        self.onset = DashedLine([x0, axis_y, 0], [x0, height / 2 + 0.1, 0],
                                color=C.image, stroke_width=Stroke.NORMAL, dash_length=0.1)
        self.decoration.add(self.onset)
        if show_labels:
            for t in np.arange(T_MIN, T_MIN + duration + 1e-6, 0.2):
                x = self._x(t)
                tick = Line([x, axis_y, 0], [x, axis_y - 0.08, 0],
                            color=C.line, stroke_width=Stroke.THIN)
                number = math(f"{t:.1f}" if abs(t) > 1e-6 else "0", Size.LABEL, C.muted)
                self.decoration.add(tick, number.next_to(tick, DOWN, buff=0.08))
            unit = text("time (s), simulated signal", Size.LABEL, C.muted)
            unit.next_to(self.decoration, DOWN, buff=0.1).set_x(0)
            onset_label = text("image onset", Size.LABEL, C.image)
            onset_label.next_to(self.onset, UP, buff=0.08)
            self.decoration.add(unit, onset_label)
        self.add(self.frame, self.decoration, self.curves)

    def _x(self, t: float) -> float:
        return -self.plot_width / 2 + (t - T_MIN) / self.duration * self.plot_width

    def x_at(self, t: float) -> float:
        """Scene x coordinate of time ``t`` (seconds), wherever the component has been moved."""
        return self.frame.get_left()[0] + (t - T_MIN) / self.duration * self.frame.width


class EEGMatrix(Group):
    """The same trial as a 64 x 120 heatmap (electrodes x time). One hue: dark = low, light = high."""

    def __init__(
        self, width: float = 4.8, height: float = 2.56, show_dims: bool = True, seed: int = 3
    ) -> None:
        super().__init__()
        self.data = simulate_eeg(seed=seed)
        self.image = _heatmap(self.data, width, height)
        self.border = Rectangle(width=width, height=height, color=C.eeg, stroke_width=Stroke.THIN)
        self.add(self.image, self.border)
        self.dims = VGroup()
        if show_dims:
            rows = text("64 electrodes", Size.LABEL, C.muted).rotate(np.pi / 2)
            cols = text("120 time steps", Size.LABEL, C.muted)
            self.dims.add(
                rows.next_to(self.border, LEFT, buff=0.15), cols.next_to(self.border, DOWN, buff=0.2)
            )
            self.add(self.dims)

    def x_at(self, t: float) -> float:
        left = self.border.get_left()[0]
        return left + (t - T_MIN) / (T_MAX - T_MIN) * self.border.width


def _heatmap(data: np.ndarray, width: float, height: float) -> ImageMobject:
    pixels = ramp_array((data + 2.4) / 4.8, eeg_colormap())
    image = ImageMobject(pixels)
    image.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return image.stretch_to_fit_width(width).stretch_to_fit_height(height)


# ------------------------------------------------------------------------------ vectors
class EmbeddingVector(VGroup):
    """A vector of R^1536 as a strip of cells, cut in the middle by dots.

    Use ``color=C.eeg`` for z and ``color=C.image`` for y. ``direction`` is DOWN (column,
    default) or RIGHT (row).
    """

    def __init__(
        self,
        name: str | None = "z",
        dim_label: str | None = "1536",
        color: str | None = None,
        n_cells: int = 9,
        cell: float = 0.26,
        direction: np.ndarray = DOWN,
        seed: int = 0,
    ) -> None:
        super().__init__()
        color = color or C.eeg
        values = np.random.default_rng(seed).uniform(0.08, 1.0, n_cells)
        cut = n_cells * 2 // 3
        self.cells = VGroup()
        strip = VGroup()
        for i, v in enumerate(values):
            if i == cut:
                strip.add(VGroup(*[Dot(radius=0.025, color=C.muted) for _ in range(3)])
                          .arrange(direction, buff=0.05))
            square = Square(cell, fill_color=ramp(color, v), fill_opacity=1,
                            stroke_color=color, stroke_width=Stroke.THIN)
            self.cells.add(square)
            strip.add(square)
        strip.arrange(direction, buff=0.05)
        self.strip = strip
        self.add(strip)
        vertical = abs(direction[1]) > 0
        if name:
            self.name_label = math(name, Size.BODY, color)
            self.name_label.next_to(strip, UP if vertical else LEFT, buff=0.15)
            self.add(self.name_label)
        if dim_label:
            self.dim_label = math(dim_label, Size.LABEL, C.muted)
            self.dim_label.next_to(strip, DOWN, buff=0.12)
            self.add(self.dim_label)


# ------------------------------------------------------------------------------- images
class ImageCard(VGroup):
    """Placeholder photo: a simple drawing in tints of the image colour. No real picture.

    ``kind`` is one of ``ImageCard.KINDS``. ``mark("correct")`` / ``mark("wrong")`` return the
    state decoration (outline + icon), already placed on the card.
    """

    KINDS = ("mountain", "sea", "house", "tree", "balloon", "flower", "road")

    def __init__(self, kind: str = "mountain", size: float = 1.6, label: str | None = None) -> None:
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"kind must be one of {self.KINDS}, got {kind!r}")
        self.kind = kind
        self.picture = VGroup(
            Square(1, fill_color=ramp(C.image, 0.16), fill_opacity=1, stroke_width=0),
            *self._draw(kind),
        )
        self.frame = Square(1, stroke_color=C.image, stroke_width=Stroke.NORMAL)
        self.add(self.picture, self.frame)
        self.scale(size)
        if label:
            self.label = text(label, Size.LABEL, C.muted).next_to(self.frame, DOWN, buff=0.12)
            set_baseline(self.label, self.frame.get_bottom()[1] - 0.32)
            self.add(self.label)

    @staticmethod
    def _draw(kind: str) -> list[VMobject]:
        """Shapes in a unit square centred on the origin."""

        def fill(shape: VMobject, value: float) -> VMobject:
            return shape.set_fill(ramp(C.image, value), opacity=1).set_stroke(width=0)

        def poly(points: list[tuple[float, float]], value: float) -> VMobject:
            return fill(Polygon(*[[x, y, 0] for x, y in points]), value)

        def disc(x: float, y: float, r: float, value: float) -> VMobject:
            return fill(Circle(radius=r).move_to([x, y, 0]), value)

        if kind == "mountain":
            return [disc(0.24, 0.26, 0.09, 1.0),
                    poly([(-0.5, -0.5), (-0.5, -0.2), (-0.15, 0.25), (0.25, -0.5)], 0.75),
                    poly([(-0.1, -0.5), (0.22, 0.02), (0.5, -0.3), (0.5, -0.5)], 0.48)]
        if kind == "sea":
            return [disc(0, 0.02, 0.2, 1.0),
                    poly([(-0.5, 0), (0.5, 0), (0.5, -0.5), (-0.5, -0.5)], 0.42),
                    *[poly([(-w, y), (w, y), (w, y - 0.04), (-w, y - 0.04)], 0.8)
                      for w, y in [(0.22, -0.1), (0.15, -0.21), (0.08, -0.32)]]]
        if kind == "house":
            return [poly([(-0.5, -0.32), (0.5, -0.32), (0.5, -0.5), (-0.5, -0.5)], 0.35),
                    poly([(-0.26, -0.32), (0.26, -0.32), (0.26, 0.06), (-0.26, 0.06)], 0.62),
                    poly([(-0.34, 0.06), (0.34, 0.06), (0, 0.36)], 1.0),
                    poly([(-0.06, -0.32), (0.07, -0.32), (0.07, -0.1), (-0.06, -0.1)], 0.16)]
        if kind == "tree":
            return [poly([(-0.5, -0.32), (0.5, -0.32), (0.5, -0.5), (-0.5, -0.5)], 0.35),
                    poly([(-0.045, -0.34), (0.045, -0.34), (0.045, 0), (-0.045, 0)], 0.55),
                    disc(-0.13, 0.05, 0.16, 0.8), disc(0.13, 0.05, 0.16, 0.8),
                    disc(0, 0.2, 0.18, 1.0)]
        if kind == "balloon":
            return [disc(0, 0.12, 0.25, 0.9),
                    fill(Ellipse(width=0.2, height=0.5).move_to([0, 0.12, 0]), 0.55),
                    poly([(-0.17, -0.06), (0.17, -0.06), (0.07, -0.24), (-0.07, -0.24)], 0.9),
                    poly([(-0.07, -0.29), (0.07, -0.29), (0.05, -0.4), (-0.05, -0.4)], 0.65)]
        if kind == "flower":
            petals = [disc(0.17 * np.cos(a), 0.1 + 0.17 * np.sin(a), 0.115, 0.75)
                      for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
            return [poly([(-0.02, -0.5), (0.02, -0.5), (0.02, 0), (-0.02, 0)], 0.5),
                    *petals, disc(0, 0.1, 0.1, 1.0)]
        return [poly([(-0.5, 0), (0.5, 0), (0.5, -0.5), (-0.5, -0.5)], 0.32),  # road
                poly([(-0.36, -0.5), (0.36, -0.5), (0.04, 0), (-0.04, 0)], 0.7),
                *[poly([(-w, y), (w, y), (w * 0.7, y + h), (-w * 0.7, y + h)], 0.16)
                  for w, y, h in [(0.035, -0.46, 0.14), (0.022, -0.25, 0.1), (0.012, -0.1, 0.06)]]]

    def mark(self, state: str) -> VGroup:
        """Right answer: thick neutral outline + check. Wrong answer: vermillion outline + cross."""
        correct = state == "correct"
        border = self.frame.copy().set_stroke(
            C.correct if correct else C.wrong, width=Stroke.THICK if correct else Stroke.NORMAL
        )
        icon = CheckMark() if correct else CrossMark()
        icon.move_to(self.frame.get_corner(UP + RIGHT))
        return VGroup(border, icon)


# ------------------------------------------------------------------------------ kernels
class ConvKernel(VGroup):
    """Window of a convolution over an ``EEGMatrix`` or an ``EEGTraces``.

    - ``axis="time"``: temporal convolution, a window of ``span`` seconds that slides over time.
      The same filter is applied to every electrode separately.
    - ``axis="space"``: spatial convolution, one time step but all the electrodes at once; the
      tint of the cells stands for the weight given to each electrode.

    Place it with the constructor, then animate with ``slide()``.
    """

    def __init__(
        self,
        target: EEGMatrix | EEGTraces,
        axis: str = "time",
        span: float = 0.2,
        show_label: bool = True,
    ) -> None:
        super().__init__()
        if axis not in ("time", "space"):
            raise ValueError(f"axis must be 'time' or 'space', got {axis!r}")
        area = target.border if isinstance(target, EEGMatrix) else target.frame
        if axis == "time":
            width = target.x_at(T_MIN + span) - target.x_at(T_MIN)
            self.window = Rectangle(width=width, height=area.height + 0.16)
            self.window.set_fill(C.cnn, opacity=0.28).set_stroke(C.cnn, width=Stroke.THICK * 0.75)
            label = rf"{span:g} s, each electrode separately"
        else:
            n = 16
            weights = np.abs(np.sin(np.linspace(0.3, 5.2, n))) ** 1.5
            cells = VGroup(*[
                Rectangle(width=0.2, height=(area.height + 0.16) / n, stroke_width=0,
                          fill_color=ramp(C.cnn, 0.15 + 0.85 * w), fill_opacity=1)
                for w in weights
            ]).arrange(DOWN, buff=0)
            outline = Rectangle(width=0.2, height=cells.height, color=C.cnn,
                                stroke_width=Stroke.NORMAL)
            self.window = VGroup(cells, outline)
            label = "one time step, all 64 electrodes"
        self.add(self.window)
        if show_label:
            self.label = text(label, Size.LABEL, C.text)
            # Above the "image onset" label when the target is a set of traces.
            self.label.next_to(self.window, UP, buff=0.1 if isinstance(target, EEGMatrix) else 0.42)
            self.add(self.label)
        self._left = area.get_left()[0] + self.window.width / 2
        self._right = area.get_right()[0] - self.window.width / 2
        offset = self.get_center() - self.window.get_center()
        self.move_to([self._left, area.get_center()[1], 0] + offset)

    def at(self, progress: float) -> ConvKernel:
        """Move to a position between 0 (start of the trial) and 1 (end)."""
        x = self._left + progress * (self._right - self._left)
        return self.shift((x - self.window.get_center()[0]) * RIGHT)

    def slide(self, progress: float = 1.0, run_time: float = 2 * Time.MOVE) -> Animation:
        """Slide along time, at constant speed."""
        x = self._left + progress * (self._right - self._left)
        shift = (x - self.window.get_center()[0]) * RIGHT
        return self.animate(run_time=run_time, rate_func=Ease.LINEAR).shift(shift)


# ------------------------------------------------------------------------------- tokens
class PatchTokens(Group):
    """EEG trial cut in 10 patches of 0.1 s, each one projected to a token, plus attention.

    Parts, to be animated one after the other: ``patches``, ``links``, ``tokens``,
    ``positions``. ``attention(query)`` builds the attention arcs of one token.
    """

    def __init__(
        self, n_patches: int = 10, width: float = 10.0, patch_height: float = 1.3, seed: int = 3
    ) -> None:
        super().__init__()
        self.n_patches = n_patches
        pitch = width / n_patches
        data = simulate_eeg(seed=seed)
        self.patches = Group()
        self.links, self.tokens, self.positions = VGroup(), VGroup(), VGroup()
        for i, piece in enumerate(np.array_split(data, n_patches, axis=1)):
            x = (i - (n_patches - 1) / 2) * pitch
            image = _heatmap(piece, pitch * 0.82, patch_height).move_to([x, 0, 0])
            border = Rectangle(width=pitch * 0.82, height=patch_height,
                               color=C.eeg, stroke_width=Stroke.THIN).move_to(image)
            self.patches.add(Group(image, border))

            token = RoundedRectangle(
                width=pitch * 0.66, height=pitch * 0.66, corner_radius=0.1,
                fill_color=ramp(C.transformer, 0.3), fill_opacity=1,
                stroke_color=C.transformer, stroke_width=Stroke.NORMAL,
            ).move_to([x, -patch_height / 2 - 1.2, 0])
            name = math(f"t_{{{i + 1}}}", Size.LABEL).move_to(token)
            self.tokens.add(VGroup(token, name))
            self.links.add(FlowArrow(border.get_bottom(), token.get_top(), buff=0.08))
            position = math(f"+\\,p_{{{i + 1}}}", Size.LABEL, C.muted)
            self.positions.add(position.next_to(token, DOWN, buff=0.1))
        self.add(self.patches, self.links, self.tokens, self.positions)

    def attention(self, query: int = 4, seed: int = 1) -> VGroup:
        """Arcs from one token (0-based) to the others. Thicker and brighter = more attention."""
        rng = np.random.default_rng(seed)
        weights = rng.dirichlet(np.full(self.n_patches, 0.7))
        weights = weights / weights.max()
        y = self.positions.get_bottom()[1] - 0.1
        start = np.array([self.tokens[query].get_x(), y, 0])
        arcs = VGroup()
        for j, w in enumerate(weights):
            if j == query:
                continue
            end = np.array([self.tokens[j].get_x(), y, 0])
            angle = (1 if j > query else -1) * (0.95 - 0.04 * abs(j - query))
            arc = CurvedArrow(start, end, angle=angle, tip_length=0.14,
                              color=C.transformer, stroke_width=1 + 5 * w)
            arc.set_opacity(0.3 + 0.7 * w)
            arc.set_fill(opacity=0)
            arc.tip.set_fill(C.transformer, opacity=0.3 + 0.7 * w)
            arcs.add(arc)
        return arcs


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


class RankingList(VGroup):
    """Test images sorted by similarity with z, with the Top-1 and Top-5 windows.

    ``true_rank`` is the rank (1-based) of the image that was really seen. The default is the
    example of the proposal: ranked 2nd, so Top-1 is wrong and Top-5 is right.
    """

    def __init__(
        self,
        kinds: Sequence[str] = ImageCard.KINDS,
        true_rank: int = 2,
        similarities: Sequence[float] | None = None,
        card: float = 1.25,
        gap: float = 0.32,
    ) -> None:
        super().__init__()
        self.true_rank = true_rank
        n = len(kinds)
        sims = list(similarities) if similarities else list(np.linspace(0.92, 0.25, n))
        self.cards, self.ranks, self.bars = VGroup(), VGroup(), VGroup()
        for i, kind in enumerate(kinds):
            image = ImageCard(kind, size=card).move_to([i * (card + gap), 0, 0])
            self.cards.add(image)
            self.ranks.add(text(str(i + 1), Size.LABEL, C.muted).next_to(image, UP, buff=0.14))
            track = Rectangle(width=card, height=0.12, fill_color=C.surface, fill_opacity=1,
                              stroke_width=0).next_to(image, DOWN, buff=0.16)
            bar = Rectangle(width=card * sims[i], height=0.12, fill_color=C.muted, fill_opacity=1,
                            stroke_width=0).move_to(track, aligned_edge=LEFT)
            self.bars.add(VGroup(track, bar))
        self.truth = self.cards[true_rank - 1].mark("correct")
        self.windows = VGroup(
            self._window(1, self.ranks.get_top()[1] + 0.18),
            self._window(5, self.ranks.get_top()[1] + 0.82),
        )
        self.axis_label = text(r"cosine similarity with $\eeg{z}$ (illustrative)", Size.LABEL, C.muted)
        self.axis_label.next_to(self.bars, DOWN, buff=0.14, aligned_edge=LEFT)
        self.add(self.cards, self.ranks, self.bars, self.windows, self.axis_label, self.truth)
        self.move_to(ORIGIN)

    def _window(self, k: int, y: float) -> VGroup:
        """Bracket over the k best images, with the verdict for this trial."""
        left = self.cards[0].get_left()[0]
        right = self.cards[min(k, len(self.cards)) - 1].get_right()[0]
        bracket = VMobject(stroke_color=C.text, stroke_width=Stroke.NORMAL)
        bracket.set_points_as_corners(
            [[left, y - 0.1, 0], [left, y, 0], [right, y, 0], [right, y - 0.1, 0]]
        )
        icon = CheckMark(0.32) if self.true_rank <= k else CrossMark(0.32)
        label = VGroup(text(f"Top-{k}", Size.LABEL), icon).arrange(RIGHT, buff=0.12)
        label.next_to(bracket, UP, buff=0.1)
        return VGroup(bracket, label)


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
