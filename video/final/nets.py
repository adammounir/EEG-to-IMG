"""The networks of the video, drawn layer by layer (as on the PR), and the 200 test images as a wall of photos.

    EncoderNet   the ShallowCNN: EEG -> filters in time -> filters in space -> average
    GeneratorNet SDXL-Turbo as a U-Net; the vector enters every block through the IP-Adapter
    MLPNet       a classic multi-layer perceptron: neurons, and every weight between two layers
    Wall         a grid of test images, where single images light up or fall

Each network is placed by its centre height ``y``, its left end ``x`` and a scale ``s``; ``at(x, y, s)`` gives the
same network elsewhere. What flows in them (EEG, feature maps, weights) is an illustration.
"""
from __future__ import annotations

from PIL import Image as PImage

from common import *  # noqa: F403
from common import _GL

RES = ASSETS / "results"
late = lambda a, b=1., r=smooth: squish_rate_func(r, a, b)


def see(m, a: float):
    """Opacity of a framed image (a plain Group ignores set_opacity)."""
    for q in m.get_family():
        if isinstance(q, ImageMobject):
            q.pixel_array[..., 3] = int(255 * a)
        elif isinstance(q, VMobject) and q.has_points():
            q.set_stroke(opacity=a)
    return m


def dim(m, a0: float, a1: float, **kw):
    """Animation: the opacity of a framed image goes from a0 to a1."""
    return UpdateFromAlphaFunc(m, lambda q, t: see(q, a0 + (a1 - a0) * t), **kw)


def column(color, x, y, s=1.0, seed=1, vals=None, rows=14, h=1.9):
    """A vector, as in the charter."""
    v = np.random.default_rng(seed).uniform(.08, .95, (rows, 1)) if vals is None else np.asarray(vals).reshape(-1, 1)
    c = Vol(x, y, .2 * s, h * s, .42 * s, color, rows=len(v), base=.62, values=v)
    c.faces.set_z_index(6); c.img.set_z_index(6.1); c.lines.set_z_index(6.2)
    return c


# --------------------------------------------------------------------------------------- encoder
class EncoderNet(Group):
    """ShallowCNN. ``clock`` runs from 0 to 4: the window crosses layer k while the clock goes from k to k + 1."""

    W = 5.0   # width at scale 1

    def __init__(self, x: float, y: float, s: float = 1.0, seed: int = 5):
        super().__init__()
        self.x, self.y, self.s, self.seed = x, y, s, seed
        X = simulate_eeg(seed=seed)
        v1, v2, v3 = cnn_maps(X)
        X_ = lambda u: x + s * u
        H, D = 1.5 * s, 1.5 * s
        self.c0 = Vol(X_(.0), y, .07 * s, H, D, C.eeg, values=norm(X), stops=eeg_colormap())
        self.c1 = Vol(X_(1.3), y, .72 * s, H, D * .8, C.cnn, maps=10, rows=8, cols=8, values=norm(v1[6]))
        self.c2 = Vol(X_(2.75), y, .95 * s, .12 * s, D * .8, C.cnn, maps=10, cols=8, values=norm(v2), on="top")
        self.c3 = Vol(X_(4.1), y, .62 * s, .12 * s, D * .34, C.cnn, maps=8, cols=3, values=norm(v3), on="top")
        self.layers = [self.c0, self.c1, self.c2, self.c3]
        for k, v in enumerate(self.layers):      # each box keeps its own order: faces, picture, lines
            layered(v, .3 * k)
        self.add(*self.layers)
        self.clock = ValueTracker(0)

    def at(self, x, y, s):
        return EncoderNet(x, y, s, self.seed)

    def windows(self, color=C.text):
        """The three reading windows, driven by ``clock``. Add it to the scene once."""
        def b01(u):
            a = u * 95 / 120
            return beam(patch(self.c0.side, a, a + 25 / 120, .56, .68), self.c1.side((u * 95 + .5) / 96, .62), color)

        def b12(u):
            t = min(u, .985)
            return beam(patch(self.c1.side, t, t + .03, 0, 1), self.c2.top(.6, (u * 95 + .5) / 96), color)

        def b23(u):
            a = u * 70 / 96
            return beam(patch(lambda t, v: self.c2.top(v, t), a, a + 25 / 96, .55, .68), self.c3.top(.6, (u * 14 + .5) / 15), color)

        def draw():
            g, c = VGroup(), self.clock.get_value()
            for k, f in enumerate((b01, b12, b23)):
                u = c - k
                if 0 < u < 1.5:
                    b = f(min(u, 1.0))
                    o = float(np.clip(min(u / .12, (1.5 - u) / .5), 0, 1))
                    b[0].set_stroke(opacity=.75 * o); b[1].set_fill(opacity=.22 * o).set_stroke(opacity=o); b[2].set_opacity(o)
                    g.add(b)
            return g
        return always_redraw(draw)

    def build(self, run=3.0):
        """The layers appear one after the other, filled by the window. Play with ``self.play(*net.build(), run_time=run)``."""
        an = [FadeIn(self.c0, rate_func=late(0, .18))]
        for k, v in enumerate(self.layers[1:]):
            a, b = .12 + .26 * k, .12 + .26 * (k + 1)
            an += [FadeIn(v.shell, rate_func=late(max(0, a - .08), a + .03)), Reveal(v.img, rate_func=late(a, b, linear))]
        an.append(self.clock.animate(rate_func=lambda t: np.clip((t - .12) / .78, 0, 1.153) / 1.153).set_value(3.46))
        return an

    def fan(self, vec, n=9):
        """Last layer -> vector: the linear head."""
        g = VGroup(*[Line(self.c3.top(1, t), vec.front(0, (j + .5) / n)) for t in (.1, .5, .9) for j in range(n)])
        return g.set_stroke(C.cnn, 1.1, .38)


# ------------------------------------------------------------------------------------- generator
class GeneratorNet(Group):
    """U-Net of SDXL-Turbo. One pass turns the noise into the image; the vector enters each block from the rail above."""

    W = 4.3
    SHAPE = [(1.75, .22, 48), (1.2, .34, 24), (.72, .5, 12), (1.2, .34, 24), (1.75, .22, 72)]   # height, width, resolution
    X = [0, .90, 1.74, 2.66, 3.56]

    def __init__(self, x: float, y: float, s: float = 1.0, image: str = "things_jelly_beans_plain", color=PLAIN, shown=True):
        super().__init__()
        self.x, self.y, self.s, self.color = x, y, s, color
        rng = np.random.default_rng(8)
        self.noise = [np.kron(rng.uniform(0, 1, (12, 12)), np.ones((n // 12, n // 12))) for _, _, n in self.SHAPE]
        self.blocks = []
        for (h, w, n), u in zip(self.SHAPE, self.X):
            v = Vol(x + s * u, y, w * s, h * s, h * .66 * s, C.frozen, maps=max(2, int(w / .11)), values=np.zeros((n, n)) + .15)
            self.blocks.append(layered(v, .3 * len(self.blocks)))
        self.clock = ValueTracker(0)          # 0..1: the pass
        self.old, self.new = None, image if shown else None
        self.paint(1.0)
        self.add(*self.blocks)
        # the rail of the IP-Adapter: one line above, one drop into each block
        self.ry = y + 1.52 * s
        self.drops = [P(v.top(.5, .5)[0], v.top(.5, .5)[1]) for v in self.blocks]
        self.rail = VGroup(Line(P(self.drops[0][0], self.ry), P(self.drops[-1][0], self.ry)),
                           *[Line(P(d[0], self.ry), d) for d in self.drops])

    def maps(self, image):
        """What each block holds: noise first, then more and more of the image (illustration)."""
        if image is None:
            return [np.full((n, n, 3), 45.) for _, _, n in self.SHAPE]
        keep = (.0, .28, .55, .82, 1.0)
        rgb = lambda n: np.asarray(PImage.open(REPORT / f"{image}.png").convert("RGB").resize((n, n), PImage.LANCZOS), float)
        return [(1 - k) * ramp_array(z, cmap(C.frozen)).astype(float) + k * rgb(n)
                for k, z, (_, _, n) in zip(keep, self.noise, self.SHAPE)]

    def paint(self, t):
        """State of the blocks at time t of the pass: a bright front runs from the first to the last."""
        A, B = self.maps(self.old), self.maps(self.new)
        for k, (v, a, b) in enumerate(zip(self.blocks, A, B)):
            u = np.clip((t * 6.2 - k) / 1.1, 0, 1)
            m = (1 - smooth(u)) * a + smooth(u) * b
            flash = np.exp(-.5 * ((t * 6.2 - k - .55) / .42) ** 2)
            v.img.pixel_array[..., :3] = np.clip(m + 110 * flash, 0, 255).astype("u1")

    def wire(self, vec_top, color=None, width=3.0):
        """Vector -> rail -> blocks. Returns the static lines; ``pulse`` runs along them."""
        c = color or self.color
        up = VMobject().set_points_as_corners([vec_top, P(vec_top[0], self.ry), P(self.drops[0][0], self.ry)])
        g = VGroup(up, self.rail.copy()).set_stroke(c, width, .75)
        for m in g.family_members_with_points():
            m.joint_type = LineJointType.ROUND
        g.heads = VGroup(*[Triangle(stroke_width=0, fill_color=c, fill_opacity=1).rotate(PI).scale_to_fit_width(.12 * self.s + .02)
                           .move_to(d + .05 * UP) for d in self.drops])
        g.add(g.heads)
        g.set_z_index(7)
        g.start = vec_top
        return g


class Pass(Animation):
    """One pass of the generator: light runs on the rail, drops into the blocks, the blocks change, the image appears."""

    def __init__(self, gen: GeneratorNet, wire, old_img, new_img, name: str | None, color=None, **kw):
        self.gen, self.w, self.a, self.b = gen, wire, old_img, new_img
        gen.old, gen.new = gen.new, name
        self.col = color or gen.color
        self.lights = VGroup()
        kw.setdefault("rate_func", linear)
        super().__init__(Group(*gen.blocks, *([old_img] if old_img is not None else []), new_img, self.lights), **kw)

    def begin(self):
        super().begin()
        self.interpolate_mobject(0)

    def interpolate_mobject(self, alpha):
        t = self.rate_func(alpha)
        g = self.gen
        g.paint(np.clip((t - .10) / .78, 0, 1))
        vis = smooth(np.clip((t - .80) / .18, 0, 1))
        see(self.b, vis)
        # lights on the rail
        path = [self.w.start, P(self.w.start[0], g.ry), P(g.drops[-1][0], g.ry)]
        L = [0, np.linalg.norm(path[1] - path[0])]; L.append(L[1] + np.linalg.norm(path[2] - path[1]))
        pos = np.clip(t / .72, 0, 1.02) * L[2]
        where = lambda q: path[0] + (path[1] - path[0]) * q / L[1] if q < L[1] else path[1] + (path[2] - path[1]) * (q - L[1]) / (L[2] - L[1])
        dots = []
        if 0 < pos < L[2]:
            for j in range(9):
                q = pos - .07 * j
                if q > 0:
                    dots.append(Dot(where(q), .075 - .006 * j, color=C.text, fill_opacity=.95 * (1 - j / 9)))
        for d in g.drops:
            q = L[1] + d[0] - path[1][0]
            u = (pos - q) / .55
            if 0 < u < 1:
                dots.append(Dot(P(d[0], g.ry) + u * (d - P(d[0], g.ry)), .07, color=C.text, fill_opacity=1 - .4 * u))
        self.lights.become(VGroup(*dots)) if dots else self.lights.become(VGroup())
        self.lights.set_z_index(9)

    def clean_up_from_scene(self, scene):
        super().clean_up_from_scene(scene)
        scene.remove(self.lights)
        if self.a is not None:
            scene.remove(self.a)


# ------------------------------------------------------------------------------------------- MLP
class MLPNet(VGroup):
    """Layers of neurons and every weight between them. ``clock`` 0..1 runs a forward pass, ``train`` moves the weights."""

    def __init__(self, x0: float, x1: float, y: float, h: float = 2.6, layers=(7, 10, 10, 7), color=MLP, seed=2, r=.085):
        super().__init__()
        rng = np.random.default_rng(seed)
        xs = np.linspace(x0, x1, len(layers))
        gap = h / (max(layers) - 1)
        self.pos = [[P(x, y + gap * ((n - 1) / 2 - i)) for i in range(n)] for x, n in zip(xs, layers)]
        self.color, self.r = color, r
        self.w = [rng.normal(size=(a, b)) for a, b in zip(layers, layers[1:])]
        self.rate = [rng.uniform(.5, 1.6, w.shape) for w in self.w]
        self.phi = [rng.uniform(0, TAU, w.shape) for w in self.w]
        a = rng.uniform(.1, 1, layers[0])
        self.act = [a]
        for w in self.w:
            a = np.maximum(0, np.tanh(a @ w / 1.6)); a = a / (a.max() + 1e-6)
            self.act.append(np.clip(a + .08, 0, 1))
        self.clock, self.train, self.learn = ValueTracker(-.2), ValueTracker(0), ValueTracker(0)
        self.edges = VGroup(*[VGroup(*[Line(p, q) for p in A for q in B]) for A, B in zip(self.pos, self.pos[1:])])
        self.nodes = VGroup(*[VGroup(*[Circle(r, stroke_color=color, stroke_width=2.4, fill_color=C.bg, fill_opacity=1).move_to(p)
                                       for p in L]) for L in self.pos])
        self.edges.set_z_index(1); self.nodes.set_z_index(3)
        self.add(self.edges, self.nodes)
        self.style()

    def style(self):
        """Width and colour of each weight (pink: positive, white: negative), light of each neuron."""
        c, tr, le = self.clock.get_value(), self.train.get_value(), self.learn.get_value()
        n = len(self.w)
        for k, (E, w) in enumerate(zip(self.edges, self.w)):
            ww = w + le * 1.1 * np.sin(self.rate[k] * tr + self.phi[k])
            u = c * n - k                                    # position of the front between layers k and k + 1
            lit = float(np.clip(1 - abs(u - .5) / .75, 0, 1))
            for e, v, i in zip(E, ww.ravel(), np.repeat(np.arange(w.shape[0]), w.shape[1])):
                m = min(1., abs(v) / 2.)
                e.set_stroke(self.color if v > 0 else C.text, width=.5 + 1.9 * m + 1.3 * lit * m * self.act[k][i],
                             opacity=min(1, .08 + .42 * m + .5 * lit * self.act[k][i] * (.3 + m)))
        for k, N in enumerate(self.nodes):
            on = float(np.clip((c * n - k + .35) / .35, 0, 1))
            for d, a in zip(N, self.act[k]):
                d.set_fill(interpolate_color(ManimColor(C.bg), interpolate_color(ManimColor(self.color), ManimColor(C.text), .45 * a), on * a), 1)

    def live(self):
        """Follow the trackers. Call after the network is built on screen."""
        self.add_updater(lambda m: m.style())
        return self

    def build(self):
        """Neurons, then weights, from left to right."""
        an = []
        for k, N in enumerate(self.nodes):
            an.append(LaggedStart(*[GrowFromCenter(d) for d in N], lag_ratio=.06, rate_func=late(.18 * k, .18 * k + .35)))
        for k, E in enumerate(self.edges):
            an.append(LaggedStart(*[Create(e) for e in E], lag_ratio=.004, rate_func=late(.2 + .2 * k, .58 + .2 * k)))
        return an

    def wires(self, vec, side="in", n=None):
        """Links between a vector and the first or the last layer."""
        L = self.pos[0] if side == "in" else self.pos[-1]
        m = len(L)
        end = (lambda j: vec.side(.5, 1 - (j + .5) / m)) if side == "in" else (lambda j: vec.front(0, 1 - (j + .5) / m))
        return VGroup(*[Line(end(j), p) for j, p in enumerate(L)]).set_stroke(C.muted, 1.4, .55).set_z_index(1)


# ------------------------------------------------------------------------------- 200 test images
def photos(dataset="things"):
    """Real test images we have on disk; smaller crops of them fill the wall (a cell is 25 pixels wide)."""
    if dataset == "things":
        fs = sorted(RES.glob("e2_*_seen.jpg")) + [REPORT / f"things_{n}_seen.png" for n in ("flamingo", "jelly_beans", "orchid", "chicken")] \
            + [RES / "sub4_6_seen.jpg", RES / "sub4_7_seen.jpg"]
    else:
        fs = sorted(REPORT.glob("alljoined_a*_seen.png")) + sorted((ASSETS / "coco").glob("*.jpg"))
    return [PImage.open(f).convert("RGB") for f in fs]


class Wall(Group):
    """rows x cols small photos in one picture. ``show(a)`` sets the light of each cell (0..1)."""

    def __init__(self, rows, cols, width, center, dataset="things", seed=0, cell=40, gap=5):
        super().__init__()
        self.rows, self.cols, self.n = rows, cols, rows * cols
        rng = np.random.default_rng(seed)
        src = photos(dataset)
        st = cell + gap
        A = np.zeros((rows * st - gap, cols * st - gap, 4), "u1")
        order = rng.permutation(self.n)
        self.thumb = {}
        for j, k in enumerate(order):
            im = src[j % len(src)]
            w, h = im.size
            q = min(w, h)
            if j >= len(src):
                q = int(q * rng.uniform(.35, .6))
            x, y = rng.integers(0, w - q + 1), rng.integers(0, h - q + 1)
            if j < len(src):
                x, y = (w - q) // 2, (h - q) // 2
            t = np.asarray(im.crop((x, y, x + q, y + q)).resize((cell, cell), PImage.LANCZOS))
            r, c = divmod(k, cols)
            A[r * st:r * st + cell, c * st:c * st + cell, :3] = t
            A[r * st:r * st + cell, c * st:c * st + cell, 3] = 255
            self.thumb[k] = t
        self.full = A.astype(float)
        self.idx = np.full(A.shape[:2], -1)
        for k in range(self.n):
            r, c = divmod(k, cols)
            self.idx[r * st:r * st + cell, c * st:c * st + cell] = k
        self.im = ImageMobject(A)
        self.im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        self.im.scale_to_fit_width(width).move_to(center)
        self.add(self.im)
        u = width / (cols * st - gap)
        self.side, self.step = cell * u, st * u
        self.c = np.array(center)
        self.H = (rows * st - gap) * u
        self.W = width

    def pos(self, k):
        r, c = divmod(k, self.cols)
        return self.c + P(-self.W / 2 + self.side / 2 + c * self.step, self.H / 2 - self.side / 2 - r * self.step)

    def show(self, alpha, light=None, zoom=None):
        """alpha: opacity per cell; light: 1 = real colours, 0 = dark."""
        a = np.append(np.asarray(alpha, float), 0)[self.idx]
        B = self.full.copy()
        if light is not None:
            l_ = np.append(np.asarray(light, float), 0)[self.idx][..., None]
            g = B[..., :3].mean(-1, keepdims=True)
            bg = np.array(ManimColor(C.bg).to_rgb()) * 255
            B[..., :3] = l_ * B[..., :3] + (1 - l_) * (.80 * bg + .20 * g)
        B[..., 3] *= a
        self.im.pixel_array = B.astype("u1")
        return self

    def tile(self, k):
        """One cell as an object of its own, to move it."""
        m = ImageMobject(self.thumb[k])
        m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        return m.scale_to_fit_height(self.side).move_to(self.pos(k))


class Wave(Animation):
    """The cells of a wall appear in a wave from one corner."""

    def __init__(self, wall: Wall, spread=.7, **kw):
        r, c = np.divmod(np.arange(wall.n), wall.cols)
        d = r / wall.rows + c / wall.cols
        self.d = d / d.max() * spread
        self.sp = spread
        self.wall = wall
        kw.setdefault("rate_func", linear)
        super().__init__(wall, **kw)

    def interpolate_mobject(self, alpha):
        a = np.clip((self.rate_func(alpha) - self.d) / (1 - self.sp), 0, 1)
        self.wall.show(a * a * (3 - 2 * a))


def montage(brain: Brain3D, xy):
    """Put another set of electrodes (positions as in style/scalp.py) on a Brain3D."""
    xy = np.asarray(xy, float)
    mm, o = _GL[brain.px].mm, np.array([0., -18., 8.])
    th, ph = np.linalg.norm(xy, axis=1) * PI / 2, np.arctan2(xy[:, 1], xy[:, 0])
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    brain.el = (o + d * (((mm - o) @ d.T).max(0) + 7.)[:, None] - brain.mid) / 88.
    while len(brain.dots) > len(xy):
        brain.dots.remove(brain.dots[-1])
    return brain
