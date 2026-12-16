"""Inside the CNN: filters in time, filters in space, ELU and average pooling, dropout and last layer.

Shapes and sizes are those of ShallowCNN in models.py: 1x64x120 -> 40x64x96 -> 40x1x96 -> 40x15 -> 1024,
temporal filters of 25 samples, pooling of 25 every 5, dropout 0.5. The EEG is simulated and the
temporal filters are chosen by hand; every curve on screen is computed from them. The weights on the
scalp come from a real gradient descent, on a toy mix of sources.

    manim -qh scenes/inside_cnn.py InsideCNN
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403
import style.scalp as H  # noqa: E402

late = lambda a, b=1.: squish_rate_func(smooth, a, b)
elu = lambda x: np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
KERNEL, POOL, STRIDE = 25, 25, 5
pool = lambda x: np.array([x[STRIDE * i:STRIDE * i + POOL].mean() for i in range(15)])
unit = lambda x: x / np.abs(x).max()


def filters():
    """Four shapes a temporal filter can take: slow wave, 10 Hz rhythm, fast rhythm, step."""
    s = np.arange(KERNEL) - 12
    g = np.exp(-.5 * (s / 5.5) ** 2)
    f = [g * np.cos(2 * np.pi * 4.5 * s / 120), g * np.cos(2 * np.pi * 10 * s / 120), g * np.cos(2 * np.pi * 22 * s / 120), g * np.sin(2 * np.pi * 5 * s / 120)]
    return [unit(w - w.mean()) for w in f]


def curve(v, x0, dx, y0, amp, color, width=3.5, opacity=1.):
    x = x0 + dx * np.arange(len(v))
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    return m.set_points_as_corners(np.stack([x, y0 + amp * np.asarray(v), 0 * x], 1))


class InsideCNN(VideoScene):
    READ = 2.5  # seconds left to read each sentence
    DOWN_ = 2.3  # from the map at the top to the middle of the screen

    def construct(self):
        self.sentence = None
        self.strip()
        self.temporal()
        self.bank()
        self.spatial()
        self.pooling()
        self.last_layer()
        self.recap()

    # ---------------------------------------------------------------------------- helpers
    def say(self, sentence, *extra, run_time=.7):
        new = Caption(sentence)
        out = [FadeOut(self.sentence, rate_func=late(0, .45))] if self.sentence else []
        self.sentence = new
        self.play(*out, FadeIn(new, rate_func=late(.45)), *extra, run_time=run_time)

    def read(self, k=1.): self.wait(self.READ * k)

    # ---------------------------------------------------------------------------- 0. the map of the network
    def strip(self):
        """The whole CNN, small, at the top: it always shows where we are."""
        y, h, d = 2.98, .86, .95
        X = self.X = simulate_eeg(seed=5)
        v1, v2, v3 = cnn_maps(X)
        ec = eeg_colormap()
        self.v3 = v3
        c0 = Vol(-5.6, y, .06, h, d, C.eeg, values=norm(X), stops=ec)
        c1 = Vol(-3.1, y, .55, h, d * .8, C.cnn, maps=10, rows=8, cols=8, values=norm(v1[6]))
        c2 = Vol(-.45, y, .85, .09, d * .8, C.cnn, maps=10, cols=8, values=norm(v2), on="top")
        c3 = Vol(2.2, y, .85, .09, d * .32, C.cnn, maps=10, cols=3, values=norm(v3), on="top")
        z = Vol(5.15, y - .02, .15, 1.15, .32, C.eeg, rows=12, base=.62, values=np.random.default_rng(3).uniform(.1, .85, (12, 1)))
        self.vols = [c0, c1, c2, c3, z]
        self.names = [text(s, Size.LABEL).move_to(P(x, 0)) for s, x in
                      (("EEG", -5.33), ("filters in time", -2.65), ("filters in space", .15), ("average", 2.72), ("$z$", 5.3))]
        for n in self.names:
            baseline(n, 1.98)
        self.links = VGroup(*[arrow(P(a, y), P(b, y), C.muted) for a, b in ((-5.0, -3.15), (-2.0, -.5), (1.0, 2.15), (3.5, 5.1))])
        self.shades = [Rectangle(width=w, height=2.05, stroke_width=0, fill_color=C.bg, fill_opacity=0).move_to(P(x, 2.86)).set_z_index(20)
                       for x, w in ((-5.35, 1.35), (-2.68, 1.95), (.14, 2.1), (2.72, 2.1), (5.35, 1.2))]
        self.parts = Group(*self.vols, *self.names, self.links).shift(self.DOWN_ * DOWN)
        self.play(LaggedStart(*[AnimationGroup(FadeIn(v, shift=.2 * RIGHT), FadeIn(n)) for v, n in zip(self.vols, self.names)], lag_ratio=.25),
                  LaggedStart(*[GrowArrow(a) for a in self.links], lag_ratio=.3), run_time=1.6)
        self.say("The CNN reads the EEG in three steps: in time, in space, then a summary.")
        self.read()
        self.play(self.parts.animate.shift(self.DOWN_ * UP), run_time=.8)
        self.add(*self.shades)

    def here(self, *k):
        """Keeps the layers k bright on the map."""
        return [s.animate.set_fill(opacity=0 if i in k else .74) for i, s in enumerate(self.shades)]

    # ---------------------------------------------------------------------------- 1. one temporal filter
    X0, DX = -5.35, .093
    ELECTRODE = 40

    def temporal(self):
        x = self.x = unit(self.X[self.ELECTRODE])
        w = filters()[0]
        out = np.correlate(x, w, "valid")
        self.out = out = unit(out)
        ys, yo, amp = .38, -1.9, .78
        sig = curve(x, self.X0, self.DX, ys, amp, C.eeg)
        l1 = text("one electrode", Size.LABEL, C.eeg).move_to(P(self.X0, 1.56), LEFT)
        sec = text("1 s", Size.LABEL, C.muted).next_to(sig, RIGHT, buff=.15)
        self.say(r"A temporal filter is a short shape: \cnn{25 weights}, 0.21 s.", *self.here(0, 1),
                 Create(sig, rate_func=late(.2)), FadeIn(l1), FadeIn(sec), run_time=1.2)
        s = ValueTracker(0)
        left = lambda: self.X0 + self.DX * s.get_value()

        def window():
            a, b = left() - self.DX / 2, left() + self.DX * (KERNEL - .5)
            box = Rectangle(width=b - a, height=1.75, stroke_color=C.cnn, stroke_width=3, fill_color=C.cnn, fill_opacity=.16).move_to(P((a + b) / 2, ys))
            return VGroup(box, curve(w, left(), self.DX, ys, .72, C.cnn, 6))
        win = always_redraw(window)
        self.play(FadeIn(win), run_time=.6)
        self.read(.8)
        ax = Line(P(self.X0 + 12 * self.DX, yo), P(self.X0 + 107 * self.DX, yo), color=C.line, stroke_width=1.5)
        l2 = VGroup(*[baseline(text(r, Size.LABEL, C.cnn).move_to(P(self.X0 + 109 * self.DX, yo), LEFT), yo + d) for r, d in (("output of", .08), ("the filter", -.32))])

        def trace():
            v = s.get_value(); n = int(v + 1e-6)
            c = [P(self.X0 + self.DX * (12 + i), yo + .7 * out[i]) for i in range(n + 1)]
            tip = P(self.X0 + self.DX * (12 + v), yo + .7 * np.interp(v, np.arange(96), out))
            g = VGroup(DashedLine(P(tip[0], ys - .88), tip, color=C.cnn, stroke_width=2, dash_length=.07), Dot(tip, .085, color=C.text))
            if n or v > 0:
                g.add_to_back(VMobject(stroke_color=C.cnn, stroke_width=4).set_points_as_corners([*c, tip]))
            return g
        tr = always_redraw(trace)
        self.say("At each position: multiply, add, and keep one number.", FadeIn(ax), FadeIn(l2), FadeIn(tr))
        self.play(s.animate(rate_func=smooth).set_value(95), run_time=4.2)
        best = int(out.argmax())
        self.say("The number is high where the signal looks like the filter.", s.animate.set_value(best), run_time=1.4)
        # the whole output stays; the window is on the best match
        full = curve(out, self.X0 + 12 * self.DX, self.DX, yo, .7, C.cnn, 4)
        ring = Circle(.2, stroke_color=C.text, stroke_width=4).move_to(P(self.X0 + self.DX * (12 + best), yo + .7 * out[best]))
        self.add(full); self.play(Create(ring), run_time=.5)
        self.read(.8)
        self.play(*[FadeOut(m) for m in (win, tr, full, ring, ax, l2, sig, l1, sec)], run_time=.5)

    # ---------------------------------------------------------------------------- 2. forty filters, all the electrodes
    def bank(self):
        F = filters()
        rows = [.86, -.06, -.98, -1.9]
        fx, ox, dx = -5.1, -2.3, .058
        col = VGroup(text("filter", Size.LABEL, C.cnn).move_to(P(fx + .55, 1.5)), text("output, one electrode", Size.LABEL, C.cnn).move_to(P(ox + 2.75, 1.5)))
        for c in col: baseline(c, 1.44)
        shapes = [curve(w, fx, .046, y, .34, C.cnn, 5) for w, y in zip(F, rows)]
        outs = [curve(unit(np.correlate(self.x, w, "valid")), ox, dx, y, .36, C.cnn, 3) for w, y in zip(F, rows)]
        ars = [arrow(P(-3.8, y), P(-2.45, y), C.muted) for y in rows]
        dots = VGroup(*[math(r"\cdots", Size.BODY, C.muted).rotate(PI / 2).move_to(P(x, -2.56)) for x in (fx + .55, ox + 2.75)])
        n40 = VGroup(text("40", Size.SECTION, C.cnn, bold=True), text("filters", Size.LABEL, C.muted)).arrange(DOWN, buff=.12).move_to(P(4.9, .1))
        self.say("There are 40 filters: each one learns its own shape.", FadeIn(col),
                 LaggedStart(*[AnimationGroup(FadeIn(a), GrowArrow(b), Create(c)) for a, b, c in zip(shapes, ars, outs)], lag_ratio=.3),
                 FadeIn(dots, rate_func=late(.7)), FadeIn(n40, rate_func=late(.7)), run_time=2)
        self.read()
        two = SurroundingRectangle(shapes[1], color=C.text, stroke_width=3, buff=.12)
        self.say("0.21 s is long enough for two waves at 10 Hz, a common rhythm of the brain.", Create(two))
        self.read()
        # the same filter on the 64 electrodes
        maps = []
        for w, y in zip(F, rows):
            m = np.stack([np.correlate(ch, w, "valid") for ch in self.X])
            x1 = ox + 95 * dx
            maps.append(Img(norm(m), cmap(C.cnn), [P(ox, y + .4), P(x1, y + .4), P(ox, y - .4), P(x1, y - .4)]))
        new = text("output, 64 electrodes", Size.LABEL, C.cnn).move_to(col[1]); baseline(new, 1.44)
        w1000 = VGroup(text(r"$40 \times 25$", Size.BODY), text(r"$= 1{,}000$ weights", Size.LABEL, C.muted)).arrange(DOWN, buff=.14).move_to(P(4.9, -1.35))
        self.say("Each filter reads the 64 electrodes with the same weights: very few to learn.",
                 *[FadeOut(o, rate_func=late(0, .6)) for o in outs], FadeOut(two), FadeOut(col[1], rate_func=late(0, .45)), FadeIn(new, rate_func=late(.5)),
                 LaggedStart(*[FadeIn(m) for m in maps], lag_ratio=.2), FadeIn(w1000, rate_func=late(.6)), run_time=1.5)
        self.read(1.1)
        self.play(*[FadeOut(m) for m in (*shapes, *ars, *maps, col[0], new, dots, n40, w1000)], run_time=.5)

    # ---------------------------------------------------------------------------- 3. the spatial filter
    def spatial(self):
        X, hidden, W = H.toy_sources()
        sc = H.Scalp()
        cen, rad = P(-4.0, -.5), 1.95
        sx, dx = .1, .063  # curves on the right
        gain = .42 / np.abs(hidden).max()
        head = sc.outline(cen, rad)
        at = lambda i: sc.at(i, cen, rad)
        dots = VGroup(*[Dot(at(i), .042, color=C.text) for i in range(64)]).set_z_index(3)
        # 1. every electrode hears a mix
        pick = [("Fz", 1.1), ("Cz", .05), ("Oz", -1.0)]
        mix_, ties, tags = [], [], []
        for k, y in pick:
            i = H.NAMES.index(k)
            mix_.append(curve(X[i], sx, dx, y, .42 / np.abs(X).max() * 1.5, C.eeg, 3))
            ties.append(Line(at(i), P(sx - .75, y), color=C.eeg, stroke_width=2, stroke_opacity=.7).set_z_index(2))
            tags.append(text(k, Size.LABEL, C.eeg).next_to(P(sx - .72, y), RIGHT, buff=.08))
        back = text("seen from above", Size.LABEL, C.muted).move_to(P(cen[0], -2.8))
        toy = text("toy example, one temporal filter shown", Size.LABEL, C.muted).move_to(P(sx + 47 * dx, -2.8))
        self.say("Each electrode records a mix: vision, and everything else.", *self.here(1, 2),
                 FadeIn(head), FadeIn(dots), FadeIn(toy), LaggedStart(*[AnimationGroup(Create(a), FadeIn(t), Create(m)) for a, t, m in zip(ties, tags, mix_)], lag_ratio=.25), run_time=1.6)
        self.read()
        # 2. one weight per electrode, then a sum: redrawn from the weights of the gradient descent
        n = ValueTracker(0)
        logs = np.r_[0, np.geomspace(1, len(W) - 1, 60)]

        def w():
            f = np.interp(n.get_value(), np.linspace(0, 1, 61), logs)
            i = min(int(f), len(W) - 2)
            return W[i] + (f - i) * (W[i + 1] - W[i])
        im = ImageMobject(sc.pixels(unit(W[0])))
        im.points = np.array([cen + P(-rad, rad), cen + P(rad, rad), cen + P(-rad, -rad), cen + P(rad, -rad)])
        im.add_updater(lambda m: setattr(m, "pixel_array", sc.pixels(unit(w()))))
        im.set_z_index(-1)
        yo = -.35

        def total():
            o = w() @ X
            k = .9 / max(np.abs(o).max(), 1e-6)
            return curve(o, sx, dx, yo, k, C.cnn, 4.5)
        tot = always_redraw(total)
        ar = arrow(P(cen[0] + rad + .12, yo), P(sx - .05, yo), C.muted)
        eq = math(r"\sum_{e=1}^{64} w_e \, x_e(t)", Size.CAPTION, C.cnn).move_to(P(sx, 1.12), LEFT)
        sign = VGroup(Dot(radius=.1, color=C.cnn), text("weight $+$", Size.LABEL), Dot(radius=.1, color=mix(C.text, .9)), text("weight $-$", Size.LABEL)).arrange(RIGHT, buff=.14)
        sign[2:].shift(.25 * RIGHT); sign.move_to(back)
        self.say("A spatial filter: one weight per electrode, then a sum over the scalp.",
                 *[FadeOut(m, rate_func=late(0, .5)) for m in (*ties, *tags, *mix_)], FadeIn(im, rate_func=late(.3)), FadeIn(sign),
                 GrowArrow(ar, rate_func=late(.4)), FadeIn(tot, rate_func=late(.5)), FadeIn(eq, rate_func=late(.5)), run_time=1.5)
        self.read()
        goal = curve(hidden, sx, dx, yo, .9 / np.abs(hidden).max(), C.text, 2.5)
        goal = DashedVMobject(goal, num_dashes=90)
        gl = text("visual response hidden in the mix", Size.LABEL).move_to(P(sx, -1.75), LEFT)
        self.say("Training moves the weights until the visual response comes out.", FadeIn(goal), FadeIn(gl))
        self.play(n.animate(rate_func=linear).set_value(1), run_time=5)
        im.clear_updaters(); tot.clear_updaters()
        self.say("Here it listens to the back of the head, where the visual cortex is.")
        self.read()
        self.best = w() @ X
        self.tot = tot
        self.play(*[FadeOut(m) for m in (im, head, dots, sign, ar, eq, goal, gl, toy)], run_time=.5)

    # ---------------------------------------------------------------------------- 4. ELU and average pooling
    def pooling(self):
        o = self.best; o = (o - o.mean()) / o.std()  # what BatchNorm does, with the statistics of the batch
        e = elu(o)
        x0, dx, ys, yb = -5.35, .112, .35, -2.35
        k = 1.25 / o.max()
        a = ValueTracker(0)
        shift = ValueTracker(0)
        tt = np.arange(96)

        def now():
            v = (1 - a.get_value()) * o + a.get_value() * e
            return np.interp(tt - shift.get_value(), tt, v)
        axis = Line(P(x0, ys), P(x0 + 95 * dx, ys), color=C.line, stroke_width=1.5)
        new = curve(o, x0, dx, ys, k, C.cnn, 4.5)
        self.say("BatchNorm puts every signal on the same scale, then ELU flattens the negative side.",
                 Transform(self.tot, new), FadeIn(axis), *self.here(2, 3), run_time=1.2)
        self.remove(self.tot)
        live = always_redraw(lambda: curve(now(), x0, dx, ys, k, C.cnn, 4.5))
        self.add(live)
        self.wait(.4)
        self.play(a.animate.set_value(1), run_time=1.6)
        self.read(.7)
        # the average, window by window
        s = ValueTracker(-1)
        kb = .95 / pool(e).max()
        bw = STRIDE * dx * .78

        def bars():
            g = VGroup(); p = pool(now())
            for i in range(min(15, int(np.ceil(s.get_value() + 1 - 1e-6)))):
                f = float(np.clip(s.get_value() + 1 - i, 0, 1))
                h = max(abs(p[i] * kb * f), .015)
                g.add(Rectangle(width=bw, height=h, stroke_width=0, fill_color=C.cnn, fill_opacity=1).move_to(P(x0 + dx * (STRIDE * i + 12), yb), DOWN if p[i] >= 0 else UP))
            return g
        B = always_redraw(bars)

        def win():
            v = max(0, s.get_value()); c = x0 + dx * (STRIDE * v + 12)
            return VGroup(Rectangle(width=dx * POOL, height=1.85, stroke_color=C.text, stroke_width=3, fill_color=C.text, fill_opacity=.1).move_to(P(c, ys + .38)),
                          DashedLine(P(c, ys - .55), P(c, yb + 1.05), color=C.text, stroke_width=2, dash_length=.07))
        W = always_redraw(win)
        lb = VGroup(text("96 values", Size.LABEL, C.muted).move_to(P(5.5, ys), LEFT), text("15 values", Size.LABEL, C.muted).move_to(P(5.5, yb + .12), LEFT))
        self.say("Then an average over 0.21 s, every 5 samples: 96 values become 15.", FadeIn(W), FadeIn(lb[0]))
        self.add(B)
        self.play(s.animate(rate_func=linear).set_value(14), FadeIn(lb[1], rate_func=late(.6)), run_time=4)
        self.read(.5)
        ghost = curve(e, x0, dx, ys, k, C.text, 2, .55)
        top = VGroup(*[Line(P(-bw / 2, 0), P(bw / 2, 0), color=C.text, stroke_width=3).move_to(P(x0 + dx * (STRIDE * i + 12), yb + kb * p)) for i, p in enumerate(pool(e))]).set_z_index(4)
        old = text("white: before the move", Size.LABEL).move_to(P(2.6, -1.1))
        self.say("If the response moves a bit in time, the averages change less than the signal.", FadeOut(W), FadeIn(ghost), FadeIn(top), FadeIn(old))
        self.play(shift.animate(rate_func=smooth).set_value(2), run_time=1.1)
        self.play(shift.animate(rate_func=smooth).set_value(-2), run_time=1.5)
        self.play(shift.animate(rate_func=smooth).set_value(2), run_time=1.5)
        self.read(.5)
        live.clear_updaters(); B.clear_updaters()
        self.play(*[FadeOut(m) for m in (live, B, axis, lb, ghost, top, old)], run_time=.5)

    # ---------------------------------------------------------------------------- 5. dropout and the last layer
    def last_layer(self):
        v = norm(self.v3)
        x0, x1, y0, y1 = -5.2, -1.6, -2.35, 1.2
        g = Img(v, cmap(C.cnn), [P(x0, y1), P(x1, y1), P(x0, y0), P(x1, y0)])
        cw, ch = (x1 - x0) / 15, (y1 - y0) / 40
        grid = VGroup(*[Line(P(x0 + cw * i, y0), P(x0 + cw * i, y1)) for i in range(16)], *[Line(P(x0, y0 + ch * i), P(x1, y0 + ch * i)) for i in range(41)]).set_stroke(C.bg, 1)
        l40 = text("40 filters", Size.LABEL, C.cnn).rotate(PI / 2).move_to(P(x0 - .3, (y0 + y1) / 2))
        l15 = text("15 values in time", Size.LABEL, C.cnn).move_to(P((x0 + x1) / 2, -2.68))
        z = Vol(3.6, -.62, .26, 3.1, .5, C.eeg, rows=24, base=.62, values=np.random.default_rng(3).uniform(.1, .85, (24, 1)))
        zl = math("z", Size.SECTION, C.eeg).next_to(z, UP, buff=.12)
        zn = text(r"1{,}024 numbers", Size.LABEL, C.muted).next_to(z, RIGHT, buff=.3)
        rng = np.random.default_rng(7)
        ends = [(P(x1, y0 + ch * (i + .5)), z.front(0, (j + .5) / 24)) for i in range(0, 40, 2) for j in rng.choice(24, 5, replace=False)]
        links = VGroup(*[Line(a, b) for a, b in ends]).set_stroke(C.cnn, 1.1, .4).set_z_index(-1)
        self.say(r"What is left of the trial: $40 \times 15 = 600$ numbers.", *self.here(3, 4), FadeIn(g), FadeIn(grid), FadeIn(l40), FadeIn(l15), run_time=1)
        self.read(.8)
        self.say(r"One last layer turns them into $\eeg{z}$. It holds 86\,\% of the weights.",
                 Create(links, lag_ratio=0), FadeIn(z.shell, rate_func=late(0, .5)), FadeIn(z.img, rate_func=late(.5)), FadeIn(zl), FadeIn(zn), run_time=1.5)
        self.read()
        full = g.pixel_array.copy()
        dark = np.array([*(255 * np.array(ManimColor(mix(C.text, .06)).to_rgb())).astype(int), 255], dtype="u1")

        def drop(keep):
            g.pixel_array = np.where(keep[..., None], full, dark).astype("u1")
            for i, ln in enumerate(links):
                ln.set_stroke(opacity=.4 if keep[39 - 2 * (i // 5)].mean() > 0 else 0)
        self.say("Such a big layer could learn the training trials by heart.")
        self.read(.8)
        self.say("So we use dropout: at each training step, a random half is hidden.")
        for _ in range(7):
            drop(rng.random((40, 15)) > .5); self.wait(.45)
        self.say(r"$\eeg{z}$ cannot rely on just a few numbers. At test time, all are used.")
        for _ in range(3):
            drop(rng.random((40, 15)) > .5); self.wait(.45)
        drop(np.ones((40, 15), bool))
        self.read(.6)
        self.play(*[FadeOut(m) for m in (g, grid, l40, l15, links, z, zl, zn)], run_time=.5)

    # ---------------------------------------------------------------------------- 6. recap
    def recap(self):
        """The map of the network comes down to the middle, with one line per layer."""
        self.play(*[s.animate.set_fill(opacity=0) for s in self.shades], run_time=.4)
        self.remove(*self.shades)
        facts = [("$64 \\times 120$", "one second", -5.33), ("which shape,", "and when?", -2.65), ("where on", "the scalp?", .15),
                 ("less noise,", "fewer values", 2.72), ("to compare", r"with $\img{y}$", 5.3)]
        rows = [VGroup(*[baseline(text(r, Size.LABEL, C.muted).move_to(P(x, 0)), -1.1 - .42 * i) for i, r in enumerate((a, b))]) for a, b, x in facts]
        self.say("A shallow network: 0.7 million weights, because EEG data is scarce and noisy.", self.parts.animate.shift(self.DOWN_ * DOWN), run_time=1.1)
        self.play(LaggedStart(*[FadeIn(r, shift=.15 * UP) for r in rows], lag_ratio=.35), run_time=1.8)
        self.read(1.3)
        self.say("It is close to two known EEG networks: ShallowNet and NICE.")
        self.read(1.1)
