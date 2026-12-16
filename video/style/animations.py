"""Standard animations. Every scene uses these, so the whole video has the same rhythm."""

from __future__ import annotations

from manim import (
    DOWN,
    UP,
    Animation,
    AnimationGroup,
    Dot,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    Mobject,
    Scene,
    Succession,
    SurroundingRectangle,
    Transform,
    UpdateFromAlphaFunc,
    VMobject,
    there_and_back,
)

from .components import EEGMatrix, EEGTraces, FlowArrow
from .theme import C, Ease, Layout, Stroke, Time

__all__ = [
    "enter", "enter_group", "leave", "swap", "emphasize", "outline",
    "flow", "traces_to_matrix", "section_transition",
]

SHIFT = 0.25  # distance of the slide that goes with a fade


def enter(*mobjects: Mobject, direction=UP, run_time: float = Time.ENTER) -> Animation:
    """Standard entrance: fade with a small slide."""
    return AnimationGroup(
        *[FadeIn(m, shift=SHIFT * direction) for m in mobjects],
        run_time=run_time, rate_func=Ease.ENTER,
    )


def enter_group(*mobjects: Mobject, direction=UP, run_time: float = Time.MOVE) -> Animation:
    """Entrance of several items, one after the other."""
    return LaggedStart(
        *[FadeIn(m, shift=SHIFT * direction, rate_func=Ease.ENTER) for m in mobjects],
        lag_ratio=Time.LAG, run_time=run_time,
    )


def leave(*mobjects: Mobject, direction=UP, run_time: float = Time.FAST) -> Animation:
    """Standard exit: shorter than the entrance."""
    return AnimationGroup(
        *[FadeOut(m, shift=SHIFT * direction) for m in mobjects],
        run_time=run_time, rate_func=Ease.EXIT,
    )


def swap(old: Mobject, new: Mobject) -> Animation:
    """Replace a caption (or a small label) by another one, without overlap."""
    return Succession(leave(old), enter(new, run_time=Time.ENTER - Time.FAST / 2))


def emphasize(mobject: Mobject, scale: float = 1.08) -> Animation:
    """Short pulse. Changes the size only: the colour keeps its meaning."""
    return mobject.animate(run_time=Time.EMPHASIS, rate_func=there_and_back).scale(scale)


def outline(mobject: Mobject, color: str | None = None, buff: float = 0.12) -> SurroundingRectangle:
    """Outline to draw attention on something. Animate it with ``Create`` / ``leave``."""
    return SurroundingRectangle(
        mobject, color=color or C.text, buff=buff,
        corner_radius=Layout.CORNER, stroke_width=Stroke.NORMAL,
    )


def flow(*arrows: FlowArrow, run_time: float = Time.MOVE) -> Animation:
    """A dot travels along each arrow: "data goes through here"."""

    def travel(arrow: FlowArrow) -> Animation:
        start, end = arrow.get_start(), arrow.get_end()
        dot = Dot(start, radius=0.11, color=arrow.flow_color, fill_opacity=0)

        def update(mobject: Mobject, alpha: float) -> None:
            mobject.move_to(start + alpha * (end - start))
            mobject.set_opacity(min(1.0, 6 * alpha, 6 * (1 - alpha)))

        return UpdateFromAlphaFunc(dot, update, rate_func=Ease.MOVE, introducer=True, remover=True)

    return AnimationGroup(*[travel(a) for a in arrows], run_time=run_time)


def traces_to_matrix(traces: EEGTraces, matrix: EEGMatrix) -> Succession:
    """Each trace flattens into a row of the heatmap, then the full 64 x 120 matrix appears."""
    rows: list[VMobject] = []
    n = len(traces.curves)
    for i in range(n):
        y = matrix.image.get_top()[1] - matrix.image.height * (i + 0.5) / n
        rows.append(Line(
            [matrix.image.get_left()[0], y, 0], [matrix.image.get_right()[0], y, 0],
            color=C.eeg, stroke_width=Stroke.NORMAL,
        ))
    return Succession(
        AnimationGroup(
            FadeOut(traces.decoration),
            *[Transform(curve, row) for curve, row in zip(traces.curves, rows)],
            run_time=Time.MOVE, rate_func=Ease.MOVE,
        ),
        # Curve by curve: they are usually on screen without their parent group.
        AnimationGroup(FadeIn(matrix), *[FadeOut(c) for c in traces.curves], run_time=Time.ENTER),
    )


def section_transition(scene: Scene, *new: Mobject) -> None:
    """Clear the screen, then bring the next section in."""
    if scene.mobjects:
        scene.play(leave(*scene.mobjects, direction=DOWN))
    if new:
        scene.play(enter_group(*new))
