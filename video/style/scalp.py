"""Scalp seen from above, 64 electrodes (BioSemi layout of Alljoined-1), and a toy source separation."""
from __future__ import annotations

import numpy as np
from manim import *  # noqa: F403

from .figures import P, mix
from .theme import C

# name, then position from above: x to the right ear, y to the nose, 1 = level of the ears
_XY = """
Fp1 -0.32 0.97, AF7 -0.60 0.83, AF3 -0.35 0.75, F1 -0.21 0.52, F3 -0.42 0.52, F5 -0.63 0.55, F7 -0.83
0.60, FT7 -0.97 0.32, FC5 -0.75 0.29, FC3 -0.49 0.26, FC1 -0.25 0.25, C1 -0.26 -0.00, C3 -0.51 -0.00, C5
-0.77 -0.00, T7 -1.02 -0.00, TP7 -0.97 -0.32, CP5 -0.75 -0.29, CP3 -0.49 -0.26, CP1 -0.25 -0.25, P1
-0.21 -0.52, P3 -0.42 -0.52, P5 -0.63 -0.55, P7 -0.83 -0.60, P9 -1.03 -0.75, PO7 -0.60 -0.83, PO3 -0.35
-0.75, O1 -0.32 -0.97, Iz 0.00 -1.28, Oz 0.00 -1.02, POz 0.00 -0.77, Pz 0.00 -0.51, CPz 0.00 -0.26, Fpz
0.00 1.02, Fp2 0.32 0.97, AF8 0.60 0.83, AF4 0.35 0.75, AFz 0.00 0.77, Fz 0.00 0.51, F2 0.21 0.52, F4
0.42 0.52, F6 0.63 0.55, F8 0.83 0.60, FT8 0.97 0.32, FC6 0.75 0.29, FC4 0.49 0.26, FC2 0.25 0.25, FCz
0.00 0.26, Cz 0.00 0.00, C2 0.26 0.00, C4 0.51 0.00, C6 0.77 0.00, T8 1.02 0.00, TP8 0.97 -0.32, CP6
0.75 -0.29, CP4 0.49 -0.26, CP2 0.25 -0.25, P2 0.21 -0.52, P4 0.42 -0.52, P6 0.63 -0.55, P8 0.83 -0.60,
P10 1.03 -0.75, PO8 0.60 -0.83, PO4 0.35 -0.75, O2 0.32 -0.97
"""
NAMES = [e.split()[0] for e in _XY.split(",")]
XY = np.array([[float(v) for v in e.split()[1:]] for e in _XY.split(",")])
EDGE = 1.36  # radius of the head outline


def topography(x, y, width, gain=1.):
    """Smooth map of one source: value at each electrode."""
    return gain * np.exp(-.5 * ((XY - [x, y]) ** 2).sum(1) / width ** 2)


class Scalp:
    """Interpolates 64 weights on the head. Blue: positive, white: negative, dark: zero."""

    def __init__(self, n=260, width=.2):
        g = np.linspace(-EDGE, EDGE, n)
        gx, gy = np.meshgrid(g, -g)
        pts = np.stack([gx.ravel(), gy.ravel()], 1)
        k = lambda a, b: np.exp(-.5 * ((a[:, None] - b[None]) ** 2).sum(-1) / (2 * width) ** 2)
        # smooth interpolation through the electrodes (Gaussian kernel, light ridge)
        self.G = (k(pts, XY) @ np.linalg.inv(k(XY, XY) + .02 * np.eye(len(XY)))).astype("f4")
        r = np.hypot(gx, gy)
        self.alpha = (255 * np.clip((EDGE - r) / (2 * EDGE / n), 0, 1)).astype("u1")
        self.n = n
        rgb = lambda c: np.array(ManimColor(c).to_rgb())
        self.zero, self.pos, self.neg = rgb(mix(C.text, .07)), rgb(C.cnn), rgb(mix(C.text, .9))

    def pixels(self, w):
        v = np.clip(self.G @ w, -1, 1).reshape(self.n, self.n)[..., None]
        im = self.zero + np.abs(v) * (np.where(v > 0, self.pos, self.neg) - self.zero)
        return np.dstack([(255 * im).astype("u1"), self.alpha])

    @staticmethod
    def at(i, centre, radius):
        return centre + radius / EDGE * P(*XY[i])

    @staticmethod
    def outline(centre, radius):
        """Head, nose and ears."""
        st = dict(stroke_color=C.muted, stroke_width=3)
        nose = VMobject(**st).set_points_as_corners([centre + radius * P(-.13, .99), centre + radius * P(0, 1.13), centre + radius * P(.13, .99)])
        ears = [Arc(radius * .16, a, PI, arc_center=centre + radius * P(s * 1.0, 0), **st) for s, a in ((-1, PI / 2), (1, -PI / 2))]
        return VGroup(Circle(radius, **st).move_to(centre), nose, *ears)


def toy_sources(T=96, trials=60, seed=5):
    """Each electrode records a visual response (occipital) mixed with other, stronger sources.

    Returns one trial (64 x T), its hidden response, and the weights found by gradient descent on the
    other trials, from a random start (one row per kept step).
    """
    rng = np.random.default_rng(seed)
    t = (np.arange(T) + 12) / 120
    g = lambda m, s: np.exp(-.5 * ((t - m) / s) ** 2)
    evoked = -.5 * g(.16, .025) + 1.6 * g(.27, .045) + .9 * g(.42, .06) - .7 * g(.54, .04) + 1.2 * g(.87, .05)
    visual = topography(0, -.95, .33)
    others = np.stack([topography(0, 1.0, .42, 1.2), topography(-.75, .15, .4), topography(.75, .1, .4),
                       topography(.1, -.45, .5, 1.5), topography(.1, .35, .5)])
    slow = np.hanning(9) / np.hanning(9).sum()

    def noise(k):
        f = rng.normal(size=(k, T // 2 + 1, 2)) @ [1, 1j] / np.maximum(np.arange(T // 2 + 1), 2) ** .8
        x = np.fft.irfft(f, n=T, axis=1)
        x = np.apply_along_axis(np.convolve, 1, x, slow, mode="same")
        return x / x.std(1, keepdims=True)

    def trial():
        s = evoked * rng.uniform(.8, 1.2)
        return np.outer(visual, s) + 1.1 * others.T @ noise(5) + .25 * noise(64), s
    X, S = zip(*[trial() for _ in range(trials)])
    A, b = np.concatenate(X[1:], 1), np.concatenate(S[1:])
    cov, cor = A @ A.T / A.shape[1], A @ b / A.shape[1]
    w = rng.normal(size=64)
    w = np.linalg.solve(np.exp(-((XY[:, None] - XY[None]) ** 2).sum(-1) / .05) + .3 * np.eye(64), w)
    w *= .12 / np.abs(w).max()
    step, path = 1 / np.linalg.eigvalsh(cov)[-1], [w]
    for _ in range(600):
        w = w - step * (cov @ w - cor + 2e-3 * w)
        path.append(w)
    return X[0], S[0], np.array(path)
