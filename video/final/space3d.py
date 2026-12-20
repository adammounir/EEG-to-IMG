"""The CLIP latent space in real 3-D: floor grid, axes, vectors as arrows, photos at their tips, a camera that turns.

Everything is projected here (perspective camera) and drawn with ordinary Manim objects, so it mixes with the rest.

    sp = Space3D(self, center=P(0, -2), scale=1.)
    sp.arrow("a", [-3, 0, 2], TRUE); sp.picture("a", "things_orchid_seen", 1.3, TRUE)
    self.add(sp); self.play(sp.floor.animate.set_value(1)); self.play(sp.v["a"].grow.animate.set_value(1))

Positions are (x to the right, y away from us, z up). The places of the vectors are illustrations: the real space
has 1024 dimensions.
"""
from __future__ import annotations

from types import SimpleNamespace

from PIL import Image as PImage

from nets import *  # noqa: F403


class Space3D(Group):
    """``cam`` = (x, y, scale) of the origin on screen; ``floor`` draws the grid; ``v[name]`` holds each vector."""

    D = 17.0          # distance of the camera
    G = 6             # half size of the floor
    PIC = .72         # photos drawn smaller than asked (Adam, 20 Dec): each one must read as the tip of its own arrow

    def __init__(self, scene, center, scale=1.0, yaw=-12.0, spin=4.0, pitch=15.0):
        super().__init__()
        self.now = lambda: scene.renderer.time          # a closure: Manim deep-copies the attributes
        self.yaw, self.spin, self.pitch, self.t0 = yaw, spin, pitch, scene.renderer.time
        # The camera (Adam, 20 Dec: "stop it turning", "go from 3-D to 2-D smoothly"):
        #   spin_v  turning speed in degrees per second (animate it to 0 to stop the space)
        #   turn    an extra yaw, in degrees, to move the camera to a chosen angle
        #   tilt    the pitch, in degrees (0: seen from the front)
        #   flat    0..1, squashes the depth: at 1, with tilt 0 and the yaw at a multiple of 360, the space is the 2-D
        #           plane (x to the right, z up), the floor becomes its horizontal axis
        self.spin_v, self.turn, self.tilt, self.flat = ValueTracker(spin), ValueTracker(0), ValueTracker(pitch), ValueTracker(0)
        self.spun = 0.0
        self.cx, self.cy, self.cs = ValueTracker(center[0]), ValueTracker(center[1]), ValueTracker(scale)
        self.floor, self.op = ValueTracker(0), ValueTracker(1)
        self.v, self.pics, self.links = {}, [], []
        self.lines = VGroup()
        self.add(self.lines)
        self.add_updater(lambda m: m.draw())
        # A dt updater makes Manim redraw the space in every frame, waits included. Without it the camera,
        # which follows the scene clock, froze during waits and then jumped (2:45 in the 19 Dec video).
        self.add_updater(lambda m, dt: m._spin(dt))

    def _spin(self, dt):
        self.spun += self.spin_v.get_value() * dt

    def yaw_now(self):
        return self.yaw + self.spun + self.turn.get_value()

    def to_front(self, extra=0.0):
        """The ``turn`` that brings the yaw to the nearest front view (a multiple of 360 degrees), plus ``extra``."""
        y = self.yaw + self.spun
        return -y + 360 * round(y / 360) + extra

    def flatten(self, run_time=1.6, front=True):
        """Animations: the camera stops, comes in front of the space and the depth is squashed: 3-D becomes 2-D.
        ``run_time``: that of the play() these go in (the spin, slowing down, still turns meanwhile)."""
        an = [self.spin_v.animate.set_value(0), self.tilt.animate.set_value(0), self.flat.animate.set_value(1)]
        if front:
            # the spin goes on while it slows down: aim where it will stop (it stops within the animation)
            an.append(self.turn.animate.set_value(self.to_front(-self.spin_v.get_value() * run_time / 2)))
        return an

    # -------------------------------------------------------------------- camera
    def proj(self, p):
        """World -> screen point, size factor (1 at the origin)."""
        a, b = np.radians(self.yaw_now()), np.radians(self.tilt.get_value())
        x, y, z = p
        k = 1 - self.flat.get_value()
        if k < 1:   # squash the depth, as seen from the front
            x, y = np.cos(a) * x - np.sin(a) * y, (np.sin(a) * x + np.cos(a) * y) * k
            a = 0.0
        x, y = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
        y, z = np.cos(b) * y - np.sin(b) * z, np.sin(b) * y + np.cos(b) * z
        f = self.D / (self.D + y)
        s = self.cs.get_value()
        return P(self.cx.get_value() + s * f * x, self.cy.get_value() + s * f * z), f

    # -------------------------------------------------------------------- content
    def arrow(self, name, tip, color, width=6.5):
        self.v[name] = SimpleNamespace(tip=np.array(tip, float), to=np.array(tip, float), color=ManimColor(color), c2=ManimColor(color),
                                       grow=ValueTracker(0), go=ValueTracker(0), light=ValueTracker(1), width=width)
        return self.v[name]

    def at(self, name):
        """Where the tip is now, in the world."""
        a = self.v[name]
        g = a.go.get_value()
        return (1 - g) * a.tip + g * a.to

    def picture(self, name, image, size, frame, off=(0, 0), after=None, frame2=None):
        """A photo held at the tip of a vector. ``after``: the photo it becomes when the vector has moved (``go``)."""
        size *= self.PIC
        im = tile(image, size, ORIGIN, frame)
        im.base = np.array(im[0].pixel_array[..., :3], float)
        im.after = None
        if after:
            h, w = im.base.shape[:2]
            im.after = np.asarray(PImage.open(REPORT / f"{after}.png").convert("RGB").resize((w, h), PImage.LANCZOS), float)
        im.name, im.size, im.off, im.f1, im.f2 = name, size, P(*off), ManimColor(frame), ManimColor(frame2 or frame)
        im.width0 = im[1].stroke_width
        im.show = ValueTracker(1)          # hides the photo alone, the arrow stays (Adam, 20 Dec)
        self.pics.append(im)
        self.add(im)
        return im

    def link(self, a, b, color=C.text, width=2.6):
        """Dashed line between two tips (moving dashes, from a to b)."""
        k = SimpleNamespace(a=a, b=b, show=ValueTracker(0), color=ManimColor(color), width=width)
        self.links.append(k)
        return k

    # -------------------------------------------------------------------- drawing
    def draw(self):
        fl, op, s = self.floor.get_value(), self.op.get_value(), self.cs.get_value()
        g = VGroup()
        if fl > 0:
            G = self.G
            for k in range(-G, G + 1):
                for a, b in (((k, -G, 0), (k, G, 0)), ((-G, k, 0), (G, k, 0))):
                    a, b = np.array(a, float), np.array(b, float)
                    u = np.clip(fl * 1.6 - .6 * abs(k) / G, 0, 1)                # the floor opens from the middle
                    if u <= 0:
                        continue
                    m = (a + b) / 2
                    (p, f), (q, h) = self.proj(m + (a - m) * u), self.proj(m + (b - m) * u)
                    main = k == 0
                    fo = 1 - self.flat.get_value() * (0.85 if not main else 0)      # flattened: only the axes stay
                    g.add(Line(p, q, stroke_color=C.text if main else C.muted, stroke_width=(3.2 if main else 1.5) * (.5 + .5 * s),
                               stroke_opacity=fo * op * (.95 if main else .16 + .34 * np.clip((f + h) / 2 - .62, 0, 1))))
            o, f = self.proj((0, 0, 0))
            z1 = 4.2 * fl
            g.add(Line(self.proj((0, 0, -1.2 * fl))[0], self.proj((0, 0, z1))[0], stroke_color=C.text, stroke_width=2.8 * (.5 + .5 * s), stroke_opacity=.9 * op))
            for z in range(-1, 5):
                if z and z <= z1:
                    c = self.proj((0, 0, z))[0]
                    g.add(Line(c + .11 * s * LEFT, c + .11 * s * RIGHT, stroke_color=C.text, stroke_width=2.4, stroke_opacity=.9 * op))
        for k in self.links:
            w = k.show.get_value()
            if w > 0:
                a, b = self.at(k.a), self.at(k.b)
                n = 12
                t0 = (self.now() * .9) % 1
                for j in range(n):
                    u0, u1 = (j + t0) / n, (j + t0 + .5) / n
                    if u0 < w:
                        g.add(Line(self.proj(a + (b - a) * u0)[0], self.proj(a + (b - a) * min(u1, 1))[0], stroke_color=k.color, stroke_width=k.width, stroke_opacity=.85 * op))
        order = sorted(self.v.values(), key=lambda a: self.proj(a.tip)[1])
        for a in order:
            w = a.grow.get_value()
            if w <= 0.01:
                continue
            e = a.go.get_value()
            tip = ((1 - e) * a.tip + e * a.to) * w
            (p, _), (q, f) = self.proj((0, 0, 0)), self.proj(tip)
            d = q - p
            L = np.linalg.norm(d)
            if L < 1e-3:
                continue
            d = d / L
            n = np.array([-d[1], d[0], 0])
            h = min(.34 * (.35 + .65 * s) * f, .6 * L)
            col = interpolate_color(a.color, a.c2, float(np.clip(e, 0, 1)))
            o = op * a.light.get_value()
            g.add(Line(p, q - .8 * h * d, stroke_color=col, stroke_width=a.width * (.4 + .6 * s) * f, stroke_opacity=o))
            g.add(Polygon(q, q - h * d + .42 * h * n, q - h * d - .42 * h * n, stroke_width=0, fill_color=col, fill_opacity=o))
        self.lines.become(g)
        for im in self.pics:
            a = self.v[im.name]
            w = float(np.clip((a.grow.get_value() - .55) / .45, 0, 1))
            q, f = self.proj(self.at(im.name) * max(a.grow.get_value(), .01))
            h = max(im.size * s * f * (.6 + .4 * w), .02)
            im[0].scale_to_fit_height(h).move_to(q + im.off * s * f)
            im[1].scale_to_fit_height(h + .03).move_to(im[0])
            e = float(np.clip(a.go.get_value(), 0, 1))
            if im.after is not None:
                im[0].pixel_array[..., :3] = ((1 - e) * im.base + e * im.after).astype("u1")
            o = op * w * a.light.get_value() * im.show.get_value()
            im[0].pixel_array[..., 3] = int(255 * o)
            im[1].set_stroke(interpolate_color(im.f1, im.f2, e), im.width0 * (.5 + .5 * s), opacity=o)
