"""Standard animations. Every scene uses these, so the whole video has the same rhythm."""

from __future__ import annotations

from manim import (
    DOWN,
    UP,
    Animation,
    AnimationGroup,
    FadeIn,
    FadeOut,
    LaggedStart,
    Mobject,
    Scene,
    Succession,
    SurroundingRectangle,
    there_and_back,
)

from .theme import C, Ease, Layout, Stroke, Time

__all__ = [
    "enter", "enter_group", "leave", "swap", "emphasize", "outline",
    "section_transition",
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


def section_transition(scene: Scene, *new: Mobject) -> None:
    """Clear the screen, then bring the next section in."""
    if scene.mobjects:
        scene.play(leave(*scene.mobjects, direction=DOWN))
    if new:
        scene.play(enter_group(*new))
