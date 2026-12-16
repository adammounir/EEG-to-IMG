"""The whole method: training pass, then test (retrieval), one idea at a time.

Shapes follow models.py: CNN 1x64x120 -> 40x64x96 -> 40x1x96 -> 40x1x15 -> vector; Transformer:
10 patches -> 10 tokens -> 2 layers. The test follows metrics.py: a new trial gives z, DINOv2 gives
one vector y per test image, the images are ranked by cosine similarity with z.

The ranking is an example (right image ranked 2nd), not a result; the links and the order do follow
the cosines of the vectors drawn on screen.

    manim -qh scenes/pipeline_train_test.py PipelineTrainTest
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403

BANK = ["giraffes", "pizza", "cat", "bird", "elephant", "flowers", "dog", "bear"]  # test images, never in training
COS = dict(dog=.9, cat=.8, bear=.6, elephant=.48, giraffes=.34, bird=.2, flowers=.06, pizza=-.1)
SEEN = "cat"  # the photo really seen: "dog" would give a right Top-1
ORDER = sorted(BANK, key=COS.get, reverse=True)


def vectors(dim=16, seed=11):
    """z and one y per image, with exactly the cosines of COS. Shown as 0.5 + scale * value."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=dim); z -= z.mean(); z /= np.linalg.norm(z)
    ys = {}
    for k in BANK:
        e = rng.normal(size=dim); e -= e.mean(); e -= (e @ z) * z; e /= np.linalg.norm(e)
        ys[k] = COS[k] * z + (1 - COS[k] ** 2) ** .5 * e
    show = lambda v: np.clip(.45 + .95 * v, .04, .95)[:, None]
    return show(z), {k: show(v) for k, v in ys.items()}


class Net:
    """Builds every piece of the figure once; the still and the animation share it."""

    Y = {"cnn": 2.68, "tfm": .2, "dino": -2.52}
    XIN = P(-5.85, 1.44)

    def __init__(self, seed=5):
        X = self.X = simulate_eeg(seed=seed)
        v1, v2, v3 = cnn_maps(X)
        yc, yt, yd = self.Y["cnn"], self.Y["tfm"], self.Y["dino"]
        ec = eeg_colormap()
        xv = norm(X)
        # inputs
        w, h = 1.62, .98
        c = self.XIN
        self.flat = [c + P(-w / 2, h / 2), c + P(w / 2, h / 2), c + P(-w / 2, -h / 2), c + P(w / 2, -h / 2)]
        self.x_img = Img(xv, ec, self.flat)
        self.x_lab = math("X", Size.BODY, C.eeg).next_to(self.x_img, UP, buff=.12)
        self.photo = Photo("zebra", 1.3, P(-5.85, yd))
        # CNN
        H, D = 1.12, 1.4
        self.c0 = Vol(-4.1, yc, .07, H, D, C.eeg, values=xv, stops=ec)
        self.c1 = Vol(-2.75, yc, .62, H, D * .8, C.cnn, maps=10, rows=8, cols=8, values=norm(v1[6]))
        self.c2 = Vol(-.95, yc, .95, .1, D * .8, C.cnn, maps=10, cols=8, values=norm(v2), on="top")
        self.c3 = Vol(1.0, yc, .95, .1, D * .32, C.cnn, maps=10, cols=3, values=norm(v3), on="top")
        self.cnn = [self.c0, self.c1, self.c2, self.c3]
        # Transformer: 10 patches of 12 samples
        pats = np.stack(np.split(X, 10, axis=1))
        toks, self.att = tokens_of(pats.reshape(10, -1), 10, 2)
        xs = [-4.1, -2.3, -.5, 1.3]
        self.t0 = Tokens(xs[0], yt, .07, H, D, C.eeg, [p for p in np.split(xv, 10, axis=1)], ec, rows=0, fill=.74)
        self.ts = [Tokens(x, yt, .13, H, D, C.transformer, [norm(T)[i][:, None] for i in range(10)], rows=10)
                   for x, T in zip(xs[1:], toks)]
        # DINOv2
        N = self.N = 6
        dt, self.datt = dino_maps(self.photo.src, N)
        Dd = 1.15
        self.d0 = Vol(-4.1, yd, .07, H, Dd, C.image)
        self.ds = [Vol(x, yd, .34, H, Dd, C.frozen, maps=4, rows=N, cols=N, base=.45,
                       values=norm(T[:, 2].reshape(N, N))) for x, T in zip(xs[1:], dt)]
        s = self.d0.side
        self.d_photo = self.photo.copy().pin([s(0, 1), s(1, 1), s(0, 0), s(1, 0)])
        self.d_cut = VGroup(*[Line(s(i / N, 0), s(i / N, 1)) for i in range(1, N)],
                            *[Line(s(0, i / N), s(1, i / N)) for i in range(1, N)]).set_stroke(C.bg, 2)
        # outputs
        rng = np.random.default_rng(3)
        self.z = Vol(3.35, 1.44, .2, 1.95, .42, C.eeg, rows=16, base=.62, values=rng.uniform(.1, .85, (16, 1)))
        self.y = Vol(3.35, yd + .08, .2, 1.95, .42, C.image, rows=16, base=.62, values=rng.uniform(.1, .8, (16, 1)))
        self.zl = math("z", 46, C.eeg).next_to(self.z, UP, buff=.12)
        self.yl = math("y", 46, C.image).next_to(self.y, UP, buff=.12)
        self.loss = math(r"\mathcal{L}(\eeg{z}, \img{y})", 50).move_to(P(5.5, -.38))
        self.lsub = text(r"\mse{MSE} or \clip{CLIP}", Size.LABEL).next_to(self.loss, DOWN, buff=.18)
        self.ez = elbow(P(3.95, 1.52), P(5.5, self.loss.get_top()[1] + .14), C.eeg)
        self.ey = elbow(P(3.95, yd + .16), P(5.5, self.lsub.get_bottom()[1] - .14), C.image)
        # names and sizes
        def under(v, s, y, col=C.muted):
            m = text(s, Size.LABEL, col); m.move_to(P(v, 0)); b = m.submobjects[0][0].get_bottom()[1]
            return m.shift(UP * (y - b))
        yy = yc - 1.06
        self.cl = VGroup(under(-3.72, r"$64{\times}120$", yy), under(-2.2, r"$40{\times}64{\times}96$", yy),
                         under(-.25, r"$40{\times}96$", yy + .55), under(1.5, r"$40{\times}15$", yy + .55))
        yy = yt - 1.06
        self.tl = VGroup(under(-3.72, "10 patches", yy), under(-1.9, "10 tokens", yy), under(-.1, "layer 1", yy),
                         under(1.7, "layer 2", yy))
        yy = yd - 1.02
        self.dl = VGroup(under(-3.72, "image patches", yy), under(-1.85, "layer 1", yy), under(-.05, r"layer 2 \dots", yy),
                         under(1.75, r"layer $n$", yy))
        self.names = VGroup(text("CNN", Size.CAPTION, C.cnn).move_to(P(.55, yc + .62)),
                            text("Transformer", Size.CAPTION, C.transformer).move_to(P(.55, yt + 1.2)),
                            VGroup(text("DINOv2", Size.CAPTION), frozen_tag()).arrange(RIGHT, buff=.25).move_to(P(.55, yd + 1.22)))
        self.either = text("or", Size.CAPTION, C.muted).move_to(P(-4.62, self.XIN[1]))
        for t in (self.t0, *self.ts):
            for i, sl in enumerate(t.slabs):
                sl.set_z_index((9 - i) * .01)
        for v in (*self.cnn, self.d0, *self.ds, self.z, self.y):
            v.faces.set_z_index(0); v.lines.set_z_index(2)
            if v.img: v.img.set_z_index(1)
        self.d_photo.set_z_index(1); self.d_cut.set_z_index(1.5)

    # --- windows, as functions of the position s in [0, 1] along time
    def b01(self, s):
        a = s * 95 / 120
        return beam(patch(self.c0.side, a, a + 25 / 120, .58, .68), self.c1.side((s * 95 + .5) / 96, .63))

    def b12(self, s):
        t = min(s, .985)
        return beam(patch(self.c1.side, t, t + .03, 0, 1), self.c2.top(.62, (s * 95 + .5) / 96))

    def b23(self, s):
        a = s * 70 / 96
        return beam(patch(lambda t, u: self.c2.top(u, t), a, a + 25 / 96, .6, .7), self.c3.top(.65, (s * 14 + .5) / 15))

    def to_vec(self, pts, vec, color, n=8):
        g = VGroup()
        for p in pts:
            for j in range(n):
                g.add(Line(p, vec.front(0, (j + .5) / n)))
        return g.set_stroke(color, 1, .28).set_z_index(-1)

    def t_proj(self):
        """One patch gives one token."""
        return VGroup(*[Line(self.t0.at(i), self.ts[0].slabs[i].front(0, .5)) for i in range(10)]).set_stroke(C.text, 1.4, .6).set_z_index(5)

    def t_att(self, l, q):
        """One token reads all the tokens of the previous layer: line strength = attention."""
        a, b, A = self.ts[l], self.ts[l + 1], self.att[l][q]
        A = A / A.max(); dst = b.at(q, .8)
        g = VGroup(*[a.outline(i, stroke_color=C.text, stroke_width=1 + 1.8 * A[i], stroke_opacity=.25 + .75 * A[i]) for i in range(10)],
                   *[Line(a.at(i, .55), dst, stroke_color=C.text, stroke_width=.8 + 3 * A[i], stroke_opacity=.15 + .85 * A[i]) for i in range(10)],
                   Dot(dst, .05, color=C.text))
        return g.set_z_index(5)

    def d_att(self, l, q):
        a = self.d0 if l < 0 else self.ds[l]
        N = self.N; b = self.ds[l + 1]
        r, c = divmod(q, N); dst = b.side((c + .5) / N, 1 - (r + .5) / N)
        if l < 0:
            return beam(patch(a.side, c / N, (c + 1) / N, 1 - (r + 1) / N, 1 - r / N), dst)
        A = self.datt[l][q]; A = A / A.max()
        g = VGroup()
        for i in np.argsort(A):
            rr, cc = divmod(i, N)
            g.add(Line(a.side((cc + .5) / N, 1 - (rr + .5) / N), dst, stroke_color=C.text,
                       stroke_width=.6 + 2.4 * A[i], stroke_opacity=.08 + .85 * A[i]))
        g.add(Polygon(*patch(a.side, 0, 1, 0, 1), stroke_color=C.text, stroke_width=2.2), Dot(dst, .05, color=C.text))
        return g.set_z_index(5)

    def outs(self):
        cz = self.to_vec([self.c3.top(1, t) for t in (.1, .5, .9)], self.z, C.cnn)
        tz = self.to_vec([self.ts[2].at(i) for i in (0, 3, 6, 9)], self.z, C.transformer)
        dy = self.to_vec([self.ds[2].side(t, v) for t, v in ((.2, .3), (.5, .5), (.8, .7))], self.y, C.frozen)
        return cz, tz, dy

    def arrows(self):
        e = self.XIN + P(.86, 0)
        return VGroup(curved(e + P(.04, .15), P(-4.2, self.Y["cnn"] - .2), -.5, C.muted),
                      curved(e + P(.04, -.15), P(-4.2, self.Y["tfm"] - .15), .5, C.muted),
                      arrow(P(-5.3, self.Y["dino"]), P(-4.02, self.Y["dino"]), C.muted))


def veil(lane):
    """Darkens the image lane or the EEG lanes, to leave one thing to look at."""
    pts = {"image": ((-7.2, -.98), (2.95, -.98), (2.95, -.62), (7.2, -.62), (7.2, -4.1), (-7.2, -4.1)),
           "eeg": ((-7.2, 4.1), (3.33, 4.1), (3.33, -.98), (-7.2, -.98))}[lane]
    return Polygon(*[P(*q) for q in pts], stroke_width=0, fill_color=C.bg, fill_opacity=.72).set_z_index(60)


class PipelineTraining(VideoScene):
    """Text first, then the text leaves; the three lanes then move together, without any stop."""

    LAYER = Time.LAYER  # seconds for one window to cross one layer

    def construct(self):
        self.forward()
        self.wait(2)

    def forward(self):
        n, D = Net(), self.LAYER
        # 1. with text: title and caption zones are used
        title = text("From brain signal to image", Size.SECTION, bold=True).move_to(P(Layout.LEFT, Layout.TITLE_Y), LEFT)
        cap = Caption("One second of EEG, and the photo that triggered it.")
        big = n.x_img.copy().pin([P(-5.7, 1.6), P(-.3, 1.6), P(-5.7, -1.67), P(-.3, -1.67)])
        ph = n.photo.copy().place(3.27, P(3.7, -.035))
        self.play(FadeIn(title, shift=.2 * UP), FadeIn(cap), FadeIn(big), FadeIn(ph), run_time=.5)
        self.wait(1.3)
        # 2. the text leaves, the figure takes its place
        self.play(FadeOut(title, shift=.3 * UP), FadeOut(cap, shift=.3 * DOWN),
                  Transform(big, n.x_img), Transform(ph, n.photo), run_time=.7)
        self.remove(big, ph); self.add(n.x_img, n.photo)
        # 3. the inputs slide onto the first layers: X whole, X in 10 patches, the photo
        ar = n.arrows()
        cp, pc = n.x_img.copy().set_z_index(1), n.photo.copy().set_z_index(1)
        strips = Group()
        ec, xv = eeg_colormap(), norm(n.X)
        a, b, c, d = n.flat
        for i, v in enumerate(np.split(xv, 10, axis=1)):
            u0, u1 = i / 10, (i + 1) / 10
            strips.add(Img(v, ec, [a + (b - a) * u0, a + (b - a) * u1, c + (d - c) * u0, c + (d - c) * u1]).set_z_index((9 - i) * .01))
        late = squish_rate_func(smooth, .5, 1)
        self.play(Transform(cp, n.c0.img), Transform(pc, n.d_photo),
                  LaggedStart(*[Transform(st, n.t0.slabs[i].img) for i, st in reversed(list(enumerate(strips)))], lag_ratio=.05),
                  *[Create(m) for m in ar], FadeIn(n.x_lab), FadeIn(n.either, rate_func=late), Create(n.d_cut, rate_func=late),
                  *[FadeIn(m, rate_func=late) for m in (n.c0.shell, n.d0.shell, *n.names, n.cl[0], n.tl[0], n.dl[0])], run_time=1.3)
        self.add(n.c0, n.t0); self.remove(cp, strips)
        # 4. one clock s for the whole forward pass: layer l is filled for s in [l, l + 1]
        END = 4.35
        s = ValueTracker(0)
        at = lambda t0, t1, r=smooth: squish_rate_func(r, max(0, t0) / END, min(END, t1) / END)
        dino = lambda l: (lambda u: n.d_att(l, 12 + 6 * (l == 1) + min(5, int(u * 6))))
        tok = lambda l: (lambda u: n.t_att(l, min(9, int(u * 10))))
        beams = [(0, n.b01, .45), (0, dino(-1), .45), (1, n.b12, .55), (1, dino(0), .45), (1, tok(0), .35),
                 (2, n.b23, .5), (2, dino(1), .45), (2, tok(1), .65)]

        def window(l, f, rest):
            """Crosses its layer, then glides back to a readable place while the next layer starts."""
            u = s.get_value() - l
            if u <= 0:
                return VGroup()
            return f(u if u <= 1 else 1 + (rest - 1) * smooth(min(1, (u - 1) / .4)))
        live = [always_redraw(lambda l=l, f=f, r=r: window(l, f, r)) for l, f, r in beams]
        self.add(*live)
        anim = [s.animate(rate_func=linear).set_value(END)]
        layers = [(n.c1, n.ds[0]), (n.c2, n.ds[1]), (n.c3, n.ds[2])]
        pr = n.t_proj()
        for l, vols in enumerate(layers):
            for v in vols:
                anim += [FadeIn(v.shell, rate_func=at(l - .3, l + .05)), Reveal(v.img, rate_func=at(l, l + 1, linear))]
            anim += [FadeIn(m, rate_func=at(l - .3, l + .05)) for m in (n.cl[l + 1], n.tl[l + 1], n.dl[l + 1])]
            anim += [FadeIn(sl, rate_func=at(l + i / 10, l + (i + 1.5) / 10)) for i, sl in enumerate(n.ts[l].slabs)]
        anim += [Create(m, rate_func=at(i / 10, (i + 1) / 10)) for i, m in enumerate(pr)]
        # the vectors and the loss follow in the same movement; as for the layers, the empty
        # vector is there first, then the weights reach it, then its values light up
        cz, tz, dy = n.outs()
        # one slot per line: a lag_ratio would rescale the clock and start the lines too early
        anim += [Create(ln, rate_func=at(2.9 + .15 * i / len(m), 3.2 + .15 * i / len(m)))
                 for m in (cz, tz, dy) for i, ln in enumerate(m)]
        anim += [FadeIn(m, rate_func=at(2.5, 2.88)) for m in (n.z.shell, n.y.shell, n.zl, n.yl)]
        anim += [FadeIn(m, rate_func=at(3.1, 3.5)) for m in (n.z.img, n.y.img)]
        anim += [Create(m, rate_func=at(3.35, 3.8)) for m in (n.ez.line, n.ey.line)]
        anim += [FadeIn(m, rate_func=at(3.75, 4.1)) for m in (n.ez.tip, n.ey.tip, n.loss, n.lsub)]
        self.play(*anim, run_time=END * D)
        return n, beams, live, ar, pr, (cz, tz, dy)


class PipelineTrainTest(PipelineTraining):
    """Training pass, then the test, one idea at a time: EEG, images, comparison, sort, Top-k."""

    READ = Time.READ  # seconds left to read each sentence: raise it to leave time for the voice
    EEG = 6.0      # seconds for the new trial to cross the encoders
    IMAGES = [4.2, 3.0, 1.7, 1.2, 1.0, 1.0, 1.0, 1.0]   # seconds per test image: slow, then faster
    COMPARE = [1.8, 1.5, 1.1, .8, .7, .7, .7, .7]       # seconds per comparison
    PITCH, X0 = 1.42, -5.2

    def construct(self):
        n, beams, live, ar, pr, outs = self.forward()
        phase = text("Training", Size.BODY, bold=True).move_to(P(5.5, 3.3))
        self.play(FadeIn(phase), run_time=.4)
        self.wait(self.READ)
        bank, thumbs, z = self.test_pass(n, beams, live, ar, pr, outs, phase)
        self.ranking(n, bank, thumbs, z)
        self.wait(self.READ + 1)

    # ------------------------------------------------------------------ 1. same networks, new data
    def test_pass(self, n, beams, live, ar, pr, outs, phase):
        m = Net(seed=9)  # same networks (same weights), another EEG trial
        zv, ys = vectors()
        yd = n.Y["dino"]
        # every piece as one object again, so that it can be replaced or moved
        self.clear()
        self.add(n.x_img, n.x_lab, n.photo, n.either, ar, *n.cnn, n.t0, *n.ts, n.d0, n.d_photo, n.d_cut, *n.ds,
                 pr, *outs, n.z, n.y, n.zl, n.yl, n.cl, n.tl, n.dl, n.names, n.ez, n.ey, n.loss, n.lsub, phase)
        s, k = ValueTracker(-.6), ValueTracker(0)
        is_dino = [False, True, False, True, False, False, True, False]  # order of `beams` in forward()
        rests = [(l, f, r) for l, f, r in beams]

        def clock(dino):
            """EEG windows sweep once; DINOv2 windows sweep for the first two images, the slow ones."""
            if not dino:
                return s.get_value()
            v = k.get_value()
            return 9 if v >= 2 else (v % 1) * 6.4 - .4

        def window(l, f, rest, dino):
            """Waits at its readable place, sweeps its layer again, and comes back."""
            u = clock(dino) - l
            if u <= 0:
                return f(rest * (1 - smooth(np.clip((u + .35) / .35, 0, 1))))
            return f(u if u <= 1 else 1 + (rest - 1) * smooth(min(1, (u - 1) / .4)))
        live = [always_redraw(lambda a=a, d=d: window(*a, d)) for a, d in zip(rests, is_dino)]
        self.add(*live)

        # the pile of test images replaces the training photo
        c0, sz = P(-5.98, yd - .1), 1.2
        place = lambda i: c0 + P(.045, .045) * i
        photos = {k: Photo(k, sz, place(i)).set_z_index(3 - .1 * i) for i, k in enumerate(BANK)}
        test = text("Test", Size.BODY, bold=True).move_to(phase)
        never = VGroup(text("same networks", Size.LABEL, C.muted), text("new images", Size.LABEL, C.muted)).arrange(DOWN, buff=.12)
        never.next_to(test, DOWN, buff=.16)
        new = text("new trial", Size.LABEL, C.muted).next_to(n.x_img, DOWN, buff=.14)
        pile = text(r"$N$ test images", Size.LABEL, C.muted).move_to(P(-5.82, yd - 1.0))
        n.x_img.set_z_index(0)
        m.x_img.set_z_index(1)
        self.play(*[FadeOut(o) for o in (n.loss, n.lsub, n.ez, n.ey)], FadeOut(phase, rate_func=squish_rate_func(smooth, 0, .45)),
                  FadeOut(n.photo), FadeOut(n.x_img, shift=.25 * UP), FadeIn(m.x_img, shift=.25 * UP),
                  LaggedStart(*[FadeIn(photos[k], shift=.3 * RIGHT) for k in reversed(BANK)], lag_ratio=.08),
                  *[FadeIn(o, rate_func=squish_rate_func(smooth, .5, 1)) for o in (test, never)], FadeIn(new), FadeIn(pile), run_time=1.8)
        self.wait(self.READ)


        # DINOv2 lane: one test image after the other; each one leaves its vector in the bank
        dmaps = {k: dino_maps(photos[k].src)[0] for k in BANK}
        rgb = lambda v, col: ramp_array(v, cmap(col))
        dpix = {k: [rgb(norm(T[:, 2].reshape(6, 6)), C.frozen) for T in dmaps[k]] for k in BANK}
        ypix = {k: rgb(ys[k], C.image) for k in BANK}
        K8 = len(BANK)

        def show(mob, pix, delay):
            """Contents of one layer for the image that crosses it at this moment."""
            old = mob.pixel_array.copy()

            def up(o):
                u = k.get_value() - delay
                if u <= 0:
                    return
                i = min(K8 - 1, int(u)); a = smooth(min(1, (u - i) / .22)) if u < K8 else 1
                prev = pix(BANK[i - 1]) if i else old[..., :3]
                o.pixel_array = old.copy()
                o.pixel_array[..., :3] = ((1 - a) * prev + a * pix(BANK[i])).astype(np.uint8)
            mob.add_updater(up)
            return mob
        show(n.d_photo, lambda b: photos[b].pixel_array[..., :3], 0)
        for l, v in enumerate(n.ds):
            show(v.img, lambda b, l=l: dpix[b][l], .15 * (l + 1))
        show(n.y.img, lambda b: ypix[b], .6)
        yy = yd + .08
        bank = {}
        for i, b in enumerate(BANK):
            bank[b] = layered(Vol(4.08 + .335 * i, yy, .2, 1.95, .42, C.image, rows=16, base=.62, values=ys[b]), 4 + i)
        # the lane that does not work is darkened: one thing to look at at a time
        v_img, v_eeg = veil("image"), veil("eeg")
        where = P(4.3, .75)
        say1 = lines("1. The new EEG", r"goes through the", r"encoder: we get $\eeg{z}$.", size=Size.STEP).move_to(where, LEFT)
        say2 = lines("2. DINOv2 turns", "each test image", r"into a vector $\img{y}$.", size=Size.STEP).move_to(where, LEFT)

        # --- 1. the EEG alone
        END = 3.75
        at = lambda t0, t1, r=smooth: squish_rate_func(r, max(0, t0), min(1, t1))
        anim = [s.animate(rate_func=linear).set_value(END)]
        # EEG lanes: new values sweep over the old ones, layer after layer
        new_z = layered(Vol(3.35, 1.44, .2, 1.95, .42, C.eeg, rows=16, base=.62, values=zv), 1.2)
        c = lambda u: (u + .6) / (END + .6)
        over = [(m.c0.img, n.c0, -.5, 0), (m.c1.img, n.c1, 0, 1), (m.c2.img, n.c2, 1, 2), (m.c3.img, n.c3, 2, 3)]
        for img, host, a, b in over:
            img.set_z_index(1.1); anim.append(Reveal(img, rate_func=at(c(a), c(b), linear)))
        for l, (old, fresh) in enumerate(zip((n.t0, *n.ts), (m.t0, *m.ts))):
            for i, (so, sn) in enumerate(zip(old.slabs, fresh.slabs)):
                sn.img.set_z_index(so.img.get_z_index() if hasattr(so.img, "get_z_index") else so.img.z_index)
                anim.append(FadeIn(sn.img, rate_func=at(c(l - 1 + i / 10), c(l - 1 + (i + 1.5) / 10))))
        anim.append(FadeIn(new_z.img, rate_func=at(c(3.05), c(3.5))))
        self.play(FadeIn(say1), FadeIn(v_img), run_time=.8)
        self.wait(self.READ * .6)
        self.play(*anim, run_time=self.EEG)  # no common rate_func here: it would replace the slots
        ring = SurroundingRectangle(Group(new_z.faces, n.zl), color=C.text, stroke_width=3, buff=.1, corner_radius=.08).set_z_index(61)
        self.play(Create(ring), run_time=.6)
        self.wait(self.READ * .6)

        # --- 2. the images, one after the other; each one leaves its vector, with its photo under it
        ends = np.concatenate([[0], np.cumsum(self.IMAGES)]); T = ends[-1] + 1.0
        slot = lambda v: float(np.interp(v, range(K8 + 1), ends) if v <= K8 else ends[-1] + (v - K8)) / T
        pace = lambda t: float(np.interp(t * T, [*ends, T], [*range(K8 + 1), K8 + 1])) / (K8 + 1)
        thumbs = {b: Photo(b, .31, P(4.08 + .335 * i + .13, yy - 1.25)).set_z_index(4 + i) for i, b in enumerate(BANK)}
        anim = [k.animate(rate_func=pace).set_value(K8 + 1)]
        for i, b in enumerate(BANK):
            src = n.y.get_center() - bank[b].get_center()
            t0, t1 = slot(i + .74), slot(i + .98)
            anim.append(FadeIn(bank[b], shift=-src * [1, 0, 0] * .5, rate_func=at(t0, t1)))
            anim.append(FadeIn(thumbs[b], rate_func=at(t0, t1)))
            # the pile empties itself: the image on top enters the network
            if i < K8 - 1:
                anim.append(FadeOut(photos[b], shift=.25 * RIGHT, rate_func=at(slot(i), slot(i + .25))))
        self.play(FadeOut(v_img), FadeIn(v_eeg), FadeOut(say1), FadeOut(ring), FadeIn(say2, rate_func=at(.5, 1)), run_time=1)
        self.wait(self.READ * .6)
        self.play(*anim, run_time=T)
        self.wait(self.READ * .6)
        for o in (n.d_photo, n.y.img, *[v.img for v in n.ds]):
            o.clear_updaters()
        return bank, thumbs, new_z

    # ------------------------------------------------------------------ 2. compare, sort, read Top-k
    def ranking(self, n, bank, thumbs, z):
        X = lambda i: self.X0 + self.PITCH * i
        YV, YP, YC, H, SZ = .42, -1.37, -.52, 1.35, 1.22
        zc = self.X0 + self.PITCH * 3.5
        keep = [z, *bank.values(), *thumbs.values()]
        photos = {}
        # networks leave to the left, the vectors take the stage, each y with its photo
        self.remove(n.z, z.img)
        rest = Group(*[o for o in self.mobjects if not any(o is q for q in keep)])
        for o in rest:
            o.clear_updaters()
        _, ys = vectors()
        zt = layered(Vol(zc - .17, 2.62, .2, 1.5, .42, C.eeg, rows=16, base=.62, values=vectors()[0]), 20)
        yt = {b: layered(Vol(X(i) - .17, YV, .2, H, .42, C.image, rows=16, base=.62, values=ys[b]), 4 + i)
              for i, b in enumerate(BANK)}
        for i, b in enumerate(BANK):
            photos[b] = Photo(b, SZ, P(X(i), YP)).set_z_index(4 + i)
        cosv = {b: text(f"${COS[b]:.2f}$", Size.LABEL).move_to(P(X(i), YC)).set_z_index(4 + i) for i, b in enumerate(BANK)}
        zl = math("z", 46, C.eeg).next_to(zt, LEFT, buff=.2)
        yl = math("y_i", 46, C.image).move_to(P(-6.5, YV))
        dots = VGroup(*[text(r"\dots", Size.BODY, C.muted).move_to(P(X(8) - .12, y)) for y in (YV, YP)])
        q = text("Which image was seen?", Size.BODY, bold=True).move_to(P(Layout.LEFT - .05, 3.3), LEFT)
        step = [None]

        def say(s):
            """Replaces the sentence under the title."""
            new = text(s, Size.STEP).move_to(P(Layout.LEFT - .05, 2.72), LEFT)
            old, step[0] = step[0], new
            return [FadeIn(new, rate_func=squish_rate_func(smooth, .4, 1))] + (
                [FadeOut(old, rate_func=squish_rate_func(smooth, 0, .4))] if old else [])
        self.add(z)
        self.play(FadeOut(rest, shift=2.2 * LEFT, rate_func=squish_rate_func(smooth, 0, .55)),
                  ReplacementTransform(z, zt),
                  *[ReplacementTransform(bank[b], yt[b]) for b in BANK],
                  *[ReplacementTransform(thumbs[b], photos[b]) for b in BANK],
                  *[FadeIn(o, rate_func=squish_rate_func(smooth, .6, 1)) for o in (zl, yl, dots, q)], run_time=2.6)
        self.wait(self.READ * .7)

        # one link per image: the more similar the vectors, the stronger the link
        done = ValueTracker(0)
        cs = np.array([COS[b] for b in BANK]); w = ((cs - cs.min()) / (cs.max() - cs.min())) ** 1.3

        def links():
            g, p = VGroup(), done.get_value()
            for i in np.argsort(w):
                a = float(np.clip(p - i, 0, 1))
                if a <= 0:
                    continue
                v = yt[BANK[i]]; top = v.faces.get_top() + P(0, .05)
                o = zt.faces.get_bottom() + P(-.05, -.06)
                g.add(Line(o, o + (top - o) * a, stroke_color=C.text, stroke_width=.8 + 5.5 * w[i],
                           stroke_opacity=.16 + .84 * w[i]))
            return g.set_z_index(-1)
        fan = always_redraw(links)
        self.add(fan)
        sim = math(r"\cos(\eeg{z},\, \img{y_i})", Size.BODY).move_to(P(4.35, 3.22))
        ill = text("illustrative example", Size.LABEL, C.muted).next_to(sim, DOWN, buff=.16)
        self.play(*say(r"3. Compare $\eeg{z}$ with each $\img{y_i}$."), FadeIn(sim), FadeIn(ill), run_time=.9)
        self.wait(self.READ * .7)
        ends = np.concatenate([[0], np.cumsum(self.COMPARE)]); T, K8 = ends[-1], len(BANK)
        self.play(done.animate(rate_func=lambda t: float(np.interp(t * T, ends, range(K8 + 1))) / K8).set_value(K8),
                  *[FadeIn(cosv[b], rate_func=squish_rate_func(smooth, (ends[i] + .55 * self.COMPARE[i]) / T, ends[i + 1] / T))
                    for i, b in enumerate(BANK)], run_time=T)
        self.wait(self.READ * .8)

        # sort by similarity
        self.play(*say("4. Sort: the most similar first."), run_time=.9)
        self.wait(self.READ * .5)
        moves = []
        for i, b in enumerate(BANK):
            d = P(X(ORDER.index(b)) - X(i), 0)
            if abs(d[0]) < 1e-6:
                continue
            col = Group(yt[b], photos[b], cosv[b])
            moves.append(col.animate(path_arc=.3).shift(d))
        self.play(*moves, run_time=3.6)
        self.wait(self.READ * .5)

        # ranks, then the two windows, then the answer
        yr = YP - SZ / 2 - .24
        ranks = VGroup(*[text(str(i + 1), Size.LABEL, C.muted).move_to(P(X(i), yr)) for i in range(8)],
                       text(r"\dots\ $N$", Size.LABEL, C.muted).move_to(P(X(8) - .12, yr)))
        self.play(LaggedStart(*[FadeIn(r, shift=.1 * DOWN) for r in ranks], lag_ratio=.12), run_time=1.6)
        self.wait(self.READ * .4)

        def bracket(k, y):
            a, b = X(0) - SZ / 2, X(k - 1) + SZ / 2
            return VMobject(stroke_color=C.text, stroke_width=3).set_points_as_corners(
                [P(a, y + .1), P(a, y), P(b, y), P(b, y + .1)]).set_z_index(5)
        r = ORDER.index(SEEN) + 1
        b1, b5 = bracket(1, -2.52), bracket(5, -3.14)
        tag = lambda k, br: VGroup(text(f"Top-{k}", Size.LABEL), (CheckMark if r <= k else CrossMark)(.3)).arrange(
            RIGHT, buff=.12).next_to(br, DOWN, buff=.12)
        t1, t5 = tag(1, b1), tag(5, b5)
        nth = {1: "1st", 2: "2nd", 3: "3rd"}.get(r, f"{r}th")
        box = lambda i, col, w, d: Square(SZ + d, stroke_color=col, stroke_width=w).move_to(P(X(i), YP)).set_z_index(30)
        key = lambda col, s, y: VGroup(Square(.26, stroke_color=col, stroke_width=5), text(s, Size.LABEL)).arrange(
            RIGHT, buff=.18).move_to(P(2.3, y), LEFT)

        # the prediction is one image: the first one
        top = ORDER[0]
        self.play(*say("5. Prediction: the first image."), Create(box(0, C.eeg, 8, .1 if r == 1 else .04)),
                  FadeIn(key(C.eeg, "predicted image", -2.72)),
                  *[photos[b].animate.set_opacity(.45) for b in BANK if b != top], run_time=1.4)
        self.wait(self.READ * 1.2)
        # then the truth, known because this is a test
        more = [] if r == 1 else [photos[SEEN].animate.set_opacity(1)]
        self.play(*say(f"6. The image really seen is ranked {nth}."), Create(box(r - 1, C.correct, 7, .04 if r > 1 else -.08)),
                  FadeIn(key(C.correct, "image really seen", -3.14)), *more, run_time=1.4)
        self.wait(self.READ * 1.2)
        # two ways to score this trial
        for k, br, t, ask in ((1, b1, t1, "is the prediction right?"), (5, b5, t5, "seen image in the first five?")):
            self.play(*say(f"Top-{k} score: {ask}"), Create(br), FadeIn(t[0]), run_time=1.1)
            self.wait(self.READ * .7)
            self.play(FadeIn(t[1], scale=.6), run_time=.5)
            self.wait(self.READ * .7)
