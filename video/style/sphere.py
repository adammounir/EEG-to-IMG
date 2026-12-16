"""Unit sphere coloured by a loss: where each loss wants z when the EEG is ambiguous.

Toy example in 3 dimensions (the real vectors have 1024). Two trials have almost the same EEG, so
the encoder gives them the same z, but one photo was a dog and the other a cat. The positions of the
photos are chosen by hand; the colours and the paths are computed with the formulas of losses.py.
"""

from __future__ import annotations

import numpy as np
from manim import ManimColor

from .theme import C

__all__ = ["Sphere", "TAU0", "BALL", "ball_loss", "ball_descent"]

TAU0 = 0.07  # initial temperature in losses.py


def lonlat(lon, lat):
    a, b = np.radians([lon, lat])
    return np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])


# the two photos really seen first, then the other photos of the batch
BALL = {"dog": lonlat(-38, 8), "cat": lonlat(38, 8), "bear": lonlat(0, 34),
        "flowers": lonlat(-75, 0), "pizza": lonlat(75, 0)}
Y = np.array(list(BALL.values()))
START = lonlat(38, 58)


def ball_loss(name, z, tau=TAU0):
    """Mean loss of the two trials (dog seen, cat seen) when both get the same unit vector z."""
    s = z @ Y.T
    if name == "mse":
        return 2 - 2 * s[..., :2].mean(-1)
    m = s.max(-1)
    return np.log(np.exp((s - m[..., None]) / tau).sum(-1)) + (m - s[..., :2].mean(-1)) / tau


def ball_descent(name, n=400, tau=TAU0):
    """Gradient descent on the sphere, resampled at constant speed."""
    z, path = START, [START]
    for _ in range(20000):
        if name == "mse":
            g, lr = -2 * Y[:2].mean(0), .005
        else:
            p = np.exp((Y @ z - (Y @ z).max()) / tau); p /= p.sum()
            g, lr = (p @ Y - Y[:2].mean(0)) / tau, .002
        z = z - lr * (g - (g @ z) * z); z /= np.linalg.norm(z)
        path.append(z)
    path = np.array(path)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    out = np.stack([np.interp(np.linspace(0, d[-1], n), d, path[:, i]) for i in range(3)], 1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def rotation(yaw, pitch):
    """World to camera. The camera looks along -z."""
    c, s = np.cos(yaw), np.sin(yaw)
    a = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ a


class Sphere:
    """Shaded ball. ``light`` in [0, 1] fades the loss colour in: bright = low loss."""

    def __init__(self, px=620):
        g = (np.arange(px) + .5) / px * 2.02 - 1.01
        self.u, v = np.meshgrid(g, -g)
        self.v, r2 = v, self.u ** 2 + v ** 2
        self.n = np.stack([self.u, v, np.sqrt(np.clip(1 - r2, 0, 1))], -1)
        self.alpha = np.clip((1 - np.sqrt(r2)) * px / 2.02 + .5, 0, 1)
        self.bg = np.array(ManimColor(C.surface).to_rgb())
        self.line = np.array(ManimColor(C.line).to_rgb())
        grid = np.random.default_rng(0).normal(size=(20000, 3))
        grid /= np.linalg.norm(grid, axis=1, keepdims=True)
        self.range = {k: (lambda f: (f.min(), f.max()))(ball_loss(k, grid)) for k in ("mse", "clip")}

    def render(self, name, R, light):
        w = self.n @ R  # back to world coordinates
        lo, hi = self.range[name]
        good = np.clip(1 - (ball_loss(name, w) - lo) / (hi - lo), 0, 1) ** (9 if name == "mse" else 6)
        col = np.array(ManimColor(getattr(C, name)).to_rgb())
        k = (light * .92 * good)[..., None]
        rgb = self.bg * (1 - k) + col * k
        # meridians and parallels every 30 degrees
        lon, lat = np.degrees(np.arctan2(w[..., 0], w[..., 2])), np.degrees(np.arcsin(np.clip(w[..., 1], -1, 1)))
        off = lambda a: np.abs((a + 15) % 30 - 15)
        px = .55 / np.maximum(self.n[..., 2], .12)
        l1 = np.clip(1.3 - off(lat) / px, 0, 1)
        l2 = np.clip(1.3 - off(lon) * np.cos(np.radians(lat)) / px, 0, 1) * (np.abs(lat) < 80)
        g = (np.maximum(l1, l2) * .55 * np.clip(self.n[..., 2] * 2, 0, 1))[..., None]
        rgb = rgb * (1 - g) + self.line * g
        rgb = rgb * (.5 + .55 * np.clip(self.n @ [-.25, .35, .9], 0, 1))[..., None]
        out = np.dstack([np.clip(rgb, 0, 1), self.alpha])
        return (255 * out).astype(np.uint8)
