"""Theme of the video: colours, typography, layout and timings.

Single source of truth. Components and scenes never write a hex code, a font size or a
duration themselves: they read it from here.

Switch to the light theme with the environment variable ``VIDEO_THEME=light``
(or by changing ``DEFAULT_THEME`` below).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np
from manim import (
    LEFT,
    ManimColor,
    Mobject,
    Scene,
    Tex,
    TexTemplate,
    config,
    interpolate_color,
    rate_functions,
)

__all__ = [
    "C", "DARK", "LIGHT", "Palette", "THEME_NAME", "ROLES", "LOBES",
    "Size", "Layout", "Time", "Ease", "Stroke", "VideoScene",
    "text", "math", "set_baseline", "fit_width", "place_title", "place_caption", "columns",
    "ramp", "ramp_array", "eeg_colormap", "contrast_ratio", "simulate_cvd",
]

DEFAULT_THEME = "dark"
THEME_NAME = os.environ.get("VIDEO_THEME", DEFAULT_THEME)


# --------------------------------------------------------------------------- colours
@dataclass(frozen=True)
class Palette:
    """One colour = one concept, in the whole video."""

    # Neutrals
    bg: str
    surface: str  # panels, empty cells
    line: str  # axes, separators, plain borders
    muted: str  # secondary text
    text: str
    # Concepts
    eeg: str  # EEG, brain, encoder side, z
    image: str  # image, vision, DINOv2 output, y
    cnn: str
    transformer: str
    mse: str
    clip: str
    # States
    wrong: str
    correct: str  # image really seen: thick white frame, check mark, never green (green = CLIP)
    frozen: str  # pretrained and frozen: always with the snowflake and the word "frozen"


# Okabe-Ito hues. Two are adapted: CNN (the original blue is too dark on this background, and a
# simple lightening is too close to the EEG sky blue) and Transformer (the original pink is too
# close to the CLIP green for deuteranopes). Worst pair among the 7 concept colours, in
# OKLab distance x100: 15.6 in normal vision, 9.1 in simulated protanopia/deuteranopia.
DARK = Palette(
    bg="#111418", surface="#1B2027", line="#59636F", muted="#A7B0BB", text="#F2F4F7",
    eeg="#56B4E9", image="#E69F00", cnn="#4E74FF", transformer="#F77CB0",
    mse="#F0E442", clip="#009E73",
    wrong="#D55E00", correct="#FFFFFF", frozen="#98A2AE",
)

# Draft of a light theme: same hues, darkened to keep text readable. MSE and Image are too close
# there (a yellow dark enough for a white background turns brown): rework them before using it.
LIGHT = Palette(
    bg="#FBFBF9", surface="#EEF0F2", line="#9AA3AD", muted="#56606B", text="#14181D",
    eeg="#1B86C2", image="#B87400", cnn="#2440C8", transformer="#C43C7E",
    mse="#8A7F00", clip="#00785A",
    wrong="#B84300", correct="#14181D", frozen="#6C7682",
)

C: Palette = {"dark": DARK, "light": LIGHT}[THEME_NAME]

# (palette field, name, role): used by the palette board and by the README.
ROLES: list[tuple[str, str, str]] = [
    ("eeg", "EEG", r"brain signal, encoder side, $z$"),
    ("image", "Image", r"photo, DINOv2 vector $y$"),
    ("cnn", "CNN", "convolutional encoder"),
    ("transformer", "Transformer", "attention encoder"),
    ("mse", "MSE", "regression loss"),
    ("clip", "CLIP", "contrastive loss"),
    ("wrong", "Wrong", r"wrong answer, with a cross"),
]


# Areas of the cortex. Only used on the brain and its legend, never for a concept above.
LOBES = {"occipital": "#FF6F61", "temporal": "#A98BFF", "parietal": "#2FC7B5"}


def ramp(color: str, value: float) -> ManimColor:
    """Sequential one-hue ramp: 0 = panel surface, 1 = full colour."""
    return interpolate_color(ManimColor(C.surface), ManimColor(color), float(np.clip(value, 0, 1)))


def ramp_array(values: np.ndarray, stops: list[str]) -> np.ndarray:
    """Map values in [0, 1] to an RGB uint8 image, through evenly spaced colour stops."""
    rgb = np.array([ManimColor(s).to_rgb() for s in stops])
    x = np.linspace(0, 1, len(stops))
    v = np.clip(values, 0, 1)
    return (255 * np.stack([np.interp(v, x, rgb[:, k]) for k in range(3)], axis=-1)).astype(np.uint8)


def eeg_colormap() -> list[str]:
    """Heatmap stops for EEG: one hue only, because orange already means "image"."""
    middle = interpolate_color(ManimColor(C.bg), ManimColor(C.eeg), 0.5).to_hex()
    return [C.bg, middle, C.eeg, C.text]


def contrast_ratio(a: str, b: str) -> float:
    """WCAG contrast ratio between two colours (4.5 is the usual minimum for text)."""

    def luminance(h: str) -> float:
        c = np.array(ManimColor(h).to_rgb())
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        return float(c @ [0.2126, 0.7152, 0.0722])

    lo, hi = sorted((luminance(a), luminance(b)))
    return (hi + 0.05) / (lo + 0.05)


# Machado, Oliveira & Fernandes (2009), full severity, applied in linear RGB.
_CVD = {
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                   [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                     [-0.011820, 0.042940, 0.968881]],
}


def simulate_cvd(color: str, kind: str) -> ManimColor:
    """Colour as seen with ``protanopia`` or ``deuteranopia``."""
    c = np.array(ManimColor(color).to_rgb())
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    c = np.clip(np.array(_CVD[kind]) @ c, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return ManimColor.from_rgb(tuple(np.clip(c, 0, 1)))


# ------------------------------------------------------------------------ typography
class Size:
    """Font sizes. At 1080p, LABEL gives capitals of about 24 px: never go below."""

    TITLE = 72
    SECTION = 52
    BODY = 38
    CAPTION = 32
    STEP = 30  # sentence of a step, beside the figure
    LABEL = 26  # annotations inside figures: the minimum


class Stroke:
    THIN = 1.5
    NORMAL = 3.0
    THICK = 6.0


def _tex_template() -> TexTemplate:
    """Times text and maths (newtx), as in the CVPR report, plus one macro per colour.

    ``\\eeg{z}``, ``\\img{y}``, ``\\cnn{..}``, ``\\tfm{..}``, ``\\mse{..}``, ``\\clip{..}``
    colour a part of a text or of an equation.
    """
    template = TexTemplate()
    template.add_to_preamble(
        r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}\usepackage{xcolor}"
    )
    for name, value in asdict(C).items():
        template.add_to_preamble(rf"\definecolor{{{name}}}{{HTML}}{{{value.lstrip('#')}}}")
    macros = {"eeg": "eeg", "img": "image", "cnn": "cnn", "tfm": "transformer",
              "mse": "mse", "clip": "clip", "wrong": "wrong", "muted": "muted"}
    for macro, color in macros.items():
        template.add_to_preamble(rf"\newcommand{{\{macro}}}[1]{{\textcolor{{{color}}}{{#1}}}}")
    return template


TEMPLATE = _tex_template()


class VideoScene(Scene):
    """Base class of all the scenes: applies the background and the LaTeX template.

    It has to be done for each scene, because Manim restores its default configuration between
    two scenes rendered by the same command (``manim -a``).
    """

    def setup(self) -> None:
        super().setup()
        config.background_color = C.bg
        config.tex_template = TEMPLATE
        self.camera.background_color = C.bg


def text(content: str, size: float = Size.BODY, color: str | None = None, bold: bool = False) -> Tex:
    """Text in the video font. ``content`` is LaTeX, so ``$...$`` works."""
    return Tex(rf"\textbf{{{content}}}" if bold else content, font_size=size, color=color or C.text,
               tex_template=TEMPLATE)


def math(content: str, size: float = Size.BODY, color: str | None = None) -> Tex:
    """Displayed equation in the video font."""
    return Tex(rf"$\displaystyle {content}$", font_size=size, color=color or C.text,
               tex_template=TEMPLATE)


# ---------------------------------------------------------------------------- layout
class Layout:
    """Frame of 14.22 x 8 units, split in three zones: title, content, caption."""

    WIDTH = config.frame_width
    HEIGHT = config.frame_height
    MARGIN_X = 0.7
    MARGIN_Y = 0.45
    LEFT = -WIDTH / 2 + MARGIN_X
    RIGHT = WIDTH / 2 - MARGIN_X
    INNER_WIDTH = WIDTH - 2 * MARGIN_X
    TITLE_Y = HEIGHT / 2 - MARGIN_Y - 0.35
    CONTENT_TOP = 2.6
    CONTENT_BOTTOM = -2.75
    CONTENT_HEIGHT = CONTENT_TOP - CONTENT_BOTTOM
    CONTENT_CENTER = np.array([0.0, (CONTENT_TOP + CONTENT_BOTTOM) / 2, 0.0])
    CAPTION_Y = -HEIGHT / 2 + MARGIN_Y + 0.25
    # Spacings
    GAP_S = 0.15
    GAP_M = 0.35
    GAP_L = 0.7
    CORNER = 0.12


def set_baseline(mobject: Mobject, y: float) -> Mobject:
    """Put the baseline of a one-line text at height ``y``.

    Centring a text on its bounding box makes it jump when it has a "p" or an exponent. The
    bottom of the first glyph is used as the baseline, so do not start with a "p" or a "(".
    """
    first = mobject.family_members_with_points()[0]
    return mobject.shift([0, y - first.get_bottom()[1], 0])


def fit_width(mobject: Mobject, width: float) -> Mobject:
    """Shrink ``mobject`` to ``width`` if it is wider. Never enlarges."""
    if mobject.width > width:
        mobject.scale_to_fit_width(width)
    return mobject


def place_title(mobject: Mobject) -> Mobject:
    """Put ``mobject`` in the title zone, left-aligned on the margin."""
    fit_width(mobject, Layout.INNER_WIDTH)
    mobject.move_to([Layout.LEFT, Layout.TITLE_Y, 0], aligned_edge=LEFT)
    return set_baseline(mobject, Layout.TITLE_Y - 0.18)


def place_caption(mobject: Mobject) -> Mobject:
    """Put ``mobject`` in the caption zone, centred."""
    fit_width(mobject, Layout.INNER_WIDTH).move_to([0, Layout.CAPTION_Y, 0])
    return set_baseline(mobject, Layout.CAPTION_Y - 0.11)


def columns(n: int) -> list[float]:
    """x coordinates of the centres of ``n`` equal columns between the margins."""
    w = Layout.INNER_WIDTH / n
    return [Layout.LEFT + w * (i + 0.5) for i in range(n)]


# --------------------------------------------------------------------------- timings
class Time:
    """Durations in seconds."""

    FAST = 0.4  # exits, small changes
    ENTER = 0.8  # something appears
    MOVE = 1.2  # something moves, transforms or flows
    EMPHASIS = 1.0
    HOLD = 1.5  # time to read a short caption
    READ = 2.2  # time to read the sentence of a step: raise it to leave time for the voice
    LAYER = 1.35  # a window crosses one layer
    PERIOD = 3.2  # a period of the EEG stays open
    LAG = 0.12  # delay between the items of a group (lag_ratio)


class Ease:
    ENTER = staticmethod(rate_functions.ease_out_cubic)
    EXIT = staticmethod(rate_functions.ease_in_cubic)
    MOVE = staticmethod(rate_functions.smooth)
    LINEAR = staticmethod(rate_functions.linear)

