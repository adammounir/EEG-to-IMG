"""MSE and CLIP on one batch: what each loss reads, the temperature, the duplicates, and what the
two losses do when the EEG is ambiguous.

The formulas and the settings are those of losses.py and train.py (batch of 128, initial temperature
0.07, learned, never below 0.01, same photo masked). The similarities are illustrative; the
probabilities, the colours of the spheres and the paths are computed from them.

    manim -qh scenes/losses_explained.py LossesExplained
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403
import style.sphere as S  # noqa: E402

NAMES = ["dog", "cat", "pizza", "bear", "giraffes", "flowers"]
# cos(z_i, y_j), chosen by hand: row = EEG trial, column = photo
COS = np.array([[.62, .70, -.05, .31, .12, .04],
                [.38, .66, .08, .22, .15, .10],
                [.02, .11, .58, -.08, .20, .25],
                [.44, .21, .05, .61, .33, .02],
                [.08, .16, -.02, .36, .64, .14],
                [.05, -.04, .28, .10, .18, .57]])
ROW1 = np.array([.70, .60, -.05, .28, .10, .04])  # first row once CLIP has pushed it
GRAM = np.eye(6)  # cos(y_i, y_j)
for (i, j), v in {(0, 1): .5, (0, 3): .4, (1, 3): .3, (3, 4): .4, (2, 5): .3, (0, 4): .2, (1, 4): .2}.items():
    GRAM[i, j] = GRAM[j, i] = v

late = lambda a, b=1.: squish_rate_func(smooth, a, b)


def vectors(cos, gram, dim=8, seed=3):
    """Unit vectors y_j and z_i with exactly these cosines."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(dim, dim)))[0]
    y = np.linalg.cholesky(gram) @ Q[:6]
    z = cos @ np.linalg.inv(gram) @ y
    rest = 1 - (z ** 2).sum(1)
    assert (rest > 0).all(), rest
    return z + np.sqrt(rest)[:, None] * Q[6], y


def softmax(cos, tau, keep=None):
    e = np.exp((cos - cos.max()) / tau) * (1 if keep is None else keep)
    return e / e.sum()


class LossesExplained(VideoScene):
    READ = 2.5  # seconds left to read each sentence
    PITCH, CELL = .8, .74
    X0, Y0 = -4.5, 1.86
    TX, TY = .75, 3.62  # top left corner of the sentences

    def construct(self):
        self.sentence = None
        self.table()
        self.mse()
        self.clip()
        self.temperature()
        self.duplicates()
        self.big_batch()
        self.ambiguous()

    # ---------------------------------------------------------------------------- helpers
    def at(self, i, j): return P(self.X0 + self.PITCH * j, self.Y0 - self.PITCH * i)

    def say(self, *rows, run_time=.6, where=None, extra=()):
        """One sentence at a time, always at the same place."""
        at = where if where is not None else P(self.TX, self.TY)
        new = VGroup(*[baseline(text(r, Size.STEP).move_to(at, UL), at[1] - .3 - .46 * i, int(r[0] in "py"))
                       for i, r in enumerate(rows)])  # same line spacing for all the sentences
        out = [FadeOut(self.sentence, rate_func=late(0, .45))] if self.sentence else []
        self.sentence = new
        self.play(*out, FadeIn(new, rate_func=late(.45)), *extra, run_time=run_time)

    def cell(self, i, j, v):
        sq = Square(self.CELL, stroke_width=0, fill_opacity=1, fill_color=ramp(C.text, .04 + .8 * max(v, 0))).move_to(self.at(i, j))
        n = text(f"${v:.2f}$", Size.LABEL - 2, C.bg if v > .45 else C.text).move_to(sq)
        return VGroup(sq, n)

    def zvol(self, i, v):
        return Vol(-5.74, self.at(i, 0)[1], .46, .1, .42, C.eeg, cols=8, base=.62, values=self.show(v), on="top")

    def yvol(self, j, v):
        return Vol(self.at(0, j)[0] - .1, 2.68, .16, .46, .3, C.image, rows=8, base=.62, values=self.show(v))

    show = staticmethod(lambda v: np.clip(.45 + .8 * v, .04, .95)[:, None])

    def frame(self, i, j, color=C.correct, w=1, width=5):
        return Rectangle(width=self.CELL + (w - 1) * self.PITCH, height=self.CELL, stroke_color=color, stroke_width=width
                         ).move_to((self.at(i, j) + self.at(i, j + w - 1)) / 2).set_z_index(8)

    # ---------------------------------------------------------------------------- 1. the table
    def table(self):
        z, y = vectors(COS, GRAM)
        eeg = [Img(norm(simulate_eeg(seed=20 + i)), eeg_colormap(), [P(-6.85, b + .27), P(-5.95, b + .27), P(-6.85, b - .27), P(-5.95, b - .27)])
               for i in range(6) for b in [self.at(i, 0)[1]]]
        ph = [Photo(k, .72, P(self.at(0, j)[0], 3.45)) for j, k in enumerate(NAMES)]
        self.eeg, self.ph = eeg, ph
        self.say("A batch: several EEG trials,", "and the photo seen in each one.", run_time=.8,
                 extra=[LaggedStart(*[FadeIn(m, shift=.2 * RIGHT) for m in eeg], lag_ratio=.12),
                        LaggedStart(*[FadeIn(m, shift=.2 * DOWN) for m in ph], lag_ratio=.12)])
        self.wait(self.READ)
        self.z, self.y = [self.zvol(i, v) for i, v in enumerate(z)], [self.yvol(j, v) for j, v in enumerate(y)]
        zl, yl = math("z_i", Size.CAPTION, C.eeg).move_to(P(-5.42, 2.5)), math("y_j", Size.CAPTION, C.image).next_to(self.y[5], RIGHT, buff=.14)
        self.say(r"The encoder turns each EEG into $\eeg{z_i}$.", r"DINOv2 turns each photo into $\img{y_j}$.",
                 extra=[LaggedStart(*[FadeIn(m, shift=.2 * RIGHT) for m in self.z], lag_ratio=.1), LaggedStart(*[FadeIn(m, shift=.2 * DOWN) for m in self.y], lag_ratio=.1),
                        FadeIn(zl), FadeIn(yl)], run_time=1.2)
        self.wait(self.READ)
        self.cells = [[self.cell(i, j, COS[i, j]) for j in range(6)] for i in range(6)]
        note = text(r"simulated EEG, illustrative cosines", Size.LABEL, C.muted).move_to(P(self.at(0, 2)[0] + self.PITCH / 2, -2.85))
        self.say("Each cell: the cosine between", "one EEG and one photo.", extra=[FadeIn(note)])
        ring = lambda m: SurroundingRectangle(m.faces, color=C.text, stroke_width=3, buff=.06).set_z_index(9)
        rz, ry = ring(self.z[0]), ring(self.y[0])
        self.play(Create(rz), Create(ry), run_time=.6)
        self.play(FadeIn(self.cells[0][0], scale=.6), run_time=.6)
        self.wait(.4)
        for j in range(1, 6):
            self.play(ry.animate.move_to(ring(self.y[j])), FadeIn(self.cells[0][j], scale=.6), run_time=max(.25, .5 - .1 * j))
        self.play(FadeOut(rz), FadeOut(ry), LaggedStart(*[FadeIn(self.cells[i][j], scale=.6) for i in range(1, 6) for j in range(6)], lag_ratio=.04), run_time=1.8)
        self.diag = [self.frame(i, i) for i in range(6)]
        self.say("White frames: the photo really seen.", extra=[LaggedStart(*[Create(m) for m in self.diag], lag_ratio=.15)], run_time=1)
        self.wait(self.READ * .7)
        self.heads = Group(zl, yl, note)
        # one shade per cell, plus one per row for the EEG side
        self.shade = [[Square(self.PITCH, stroke_width=0, fill_color=C.bg, fill_opacity=0).move_to(self.at(i, j)).set_z_index(5) for j in range(6)] for i in range(6)]
        self.side = [Rectangle(width=2.05, height=self.PITCH, stroke_width=0, fill_color=C.bg, fill_opacity=0).move_to(P(-5.95, self.at(i, 0)[1])).set_z_index(5) for i in range(6)]
        self.add(*[s for r in self.shade for s in r], *self.side)

    def light(self, on, rows=()):
        """Keep the cells of ``on`` bright, darken the others. ``rows``: EEG trials kept bright."""
        return [self.shade[i][j].animate.set_fill(opacity=0 if (i, j) in on else .84) for i in range(6) for j in range(6)] + \
               [self.side[i].animate.set_fill(opacity=0 if i in rows else .78) for i in range(6)] + \
               [self.diag[i].animate.set_stroke(opacity=1 if (i, i) in on else .22) for i in range(6)]

    # ---------------------------------------------------------------------------- 2. MSE: the diagonal
    def mse(self):
        name = text("MSE", Size.SECTION, C.mse, bold=True).move_to(P(self.TX, self.TY), UL)
        below = P(self.TX, 2.85)
        eq = math(r"\lVert \eeg{z_i} - \img{y_i} \rVert^2 = 2 - 2\cos(\eeg{z_i}, \img{y_i})", Size.BODY).move_to(P(self.TX, 1.0), LEFT)
        self.say("It only reads the diagonal:", "each EEG with its own photo.", where=below,
                 extra=[FadeIn(name, rate_func=late(.4)), *self.light({(i, i) for i in range(6)}, range(6))], run_time=1.2)
        unit = text("vectors of length 1", Size.LABEL, C.muted).next_to(eq, DOWN, buff=.2, aligned_edge=LEFT)
        self.play(FadeIn(eq), FadeIn(unit), run_time=.7)
        self.wait(self.READ)
        # the first trial: the cat is closer, and the loss does not change
        self.say("First trial: the dog was seen,", "but the cat is closer.", where=below,
                 extra=self.light({(0, 0), (0, 1)}, [0]), run_time=.9)
        bad = self.frame(0, 1, C.wrong)
        val = math(r"2 - 2 \times 0.62 = 0.76").move_to(P(self.TX, -.55), LEFT)
        self.play(Create(bad), run_time=.6)
        self.wait(self.READ * .7)
        self.play(FadeIn(val), run_time=.5)
        self.say(r"\mse{MSE} does not see the cat:", "0.70 is nowhere in the loss.", where=below)
        self.wait(self.READ)
        self.play(*[FadeOut(m) for m in (eq, unit, val, name, bad)], run_time=.5)

    # ---------------------------------------------------------------------------- 3. CLIP: the row
    CX, CP, BASE, TOP = 1.2, .95, -1.75, 2.1  # chart: first column, pitch, baseline, height of 100 %

    def chart(self):
        """Softmax of the first row, always computed from the cosines, tau and the mask."""
        self.learn, self.logtau, self.keep5 = ValueTracker(0), ValueTracker(np.log(S.TAU0)), ValueTracker(1)
        cx = lambda j: self.CX + self.CP * j

        def cos():
            a = self.learn.get_value()
            return (1 - a) * COS[0] + a * ROW1
        self.cos = cos
        self.p = lambda: softmax(cos(), np.exp(self.logtau.get_value()), np.array([1, 1, 1, 1, self.keep5.get_value(), 1]))

        def bars():
            g = VGroup()
            for j, p in enumerate(self.p()):
                h = max(self.TOP * p, .012)
                g.add(Rectangle(width=.56, height=h, stroke_width=0, fill_color=C.clip, fill_opacity=1).move_to(P(cx(j), self.BASE), DOWN))
                o = self.keep5.get_value() if j == 4 else 1
                g.add(text(rf"{100 * p:.0f}\,\%", Size.LABEL).move_to(P(cx(j), self.BASE + h + .2)).set_opacity(o))
            return g
        self.axis = Line(P(cx(0) - .45, self.BASE), P(cx(5) + .45, self.BASE), color=C.line, stroke_width=2)
        self.small = [Photo(k, .66, P(cx(j), -2.2)) for j, k in enumerate(NAMES)]
        self.seen = Square(.7, stroke_color=C.correct, stroke_width=5).move_to(P(cx(0), -2.2)).set_z_index(8)
        return always_redraw(bars)

    def clip(self):
        below = P(self.TX, 2.85)
        name = text("CLIP", Size.SECTION, C.clip, bold=True).move_to(P(self.TX, self.TY), UL)
        self.name = name
        row = self.frame(0, 0, C.clip, w=6, width=5)
        row.stretch_to_fit_width(row.width + .2).stretch_to_fit_height(row.height + .2)
        self.say("It reads the whole row:", "one EEG against all the photos.", where=below,
                 extra=[FadeIn(name, rate_func=late(.4)), *self.light({(0, j) for j in range(6)}, [0])], run_time=1.1)
        self.play(Create(row), run_time=.8)
        self.wait(self.READ * .8)
        bars = self.chart()
        eq = math(r"p_j = \frac{e^{\cos(\eeg{z_1}, \img{y_j})/\tau}}{\sum_k e^{\cos(\eeg{z_1}, \img{y_k})/\tau}}", 34).move_to(P(self.TX, 1.25), LEFT)
        loss = math(r"\clip{\mathcal{L}} = -\log p_{\text{seen}}", 34).move_to(P(4.35, 1.25), LEFT)
        fly = [Photo(k, .72, P(self.at(0, j)[0], 3.45)).set_z_index(7) for j, k in enumerate(NAMES)]
        self.say("The softmax turns the row into", "probabilities that sum to 1.", where=below,
                 extra=[*[Transform(a, b) for a, b in zip(fly, self.small)], Create(self.axis)], run_time=1.2)
        self.remove(*fly); self.add(*self.small)
        self.play(FadeIn(bars), FadeIn(eq), Create(self.seen), run_time=.8)
        self.wait(self.READ)
        self.say("The dog was seen: it must win.", "Here the cat wins, the loss is high.", where=below, extra=[FadeIn(loss)])
        self.wait(self.READ)
        # learning: the two numbers that matter move live
        live = {}
        for j in range(6):
            if abs(ROW1[j] - COS[0, j]) > 1e-6:
                live[j] = always_redraw(lambda j=j: self.cell(0, j, self.cos()[j]))
        self.remove(*[self.cells[0][j] for j in live]); self.add(*live.values())
        z2, _ = vectors(np.vstack([ROW1, COS[1:]]), GRAM)
        nz = self.zvol(0, z2[0])
        self.say("Training pulls the dog up", "and pushes the cat down.", where=below)
        self.play(self.learn.animate(rate_func=smooth).set_value(1), FadeIn(nz), run_time=2.5)
        self.remove(*live.values())
        for j in live:
            live[j].clear_updaters(); self.cells[0][j] = self.cell(0, j, ROW1[j]); self.add(self.cells[0][j])
        self.wait(self.READ)
        self.bars, self.row, self.loss_eq, self.eq = bars, row, loss, eq

    # ---------------------------------------------------------------------------- 4. the temperature
    def temperature(self):
        below = P(self.TX, 2.85)
        name = text("Temperature", Size.SECTION, C.clip, bold=True).move_to(P(self.TX, self.TY), UL)
        tau = always_redraw(lambda: math(rf"\tau = {np.exp(self.logtau.get_value()):.2f}", Size.SECTION).move_to(P(4.55, 1.3), LEFT))
        self.say(r"With a large $\tau$, all the photos", "get nearly the same chance.", where=below,
                 extra=[FadeOut(self.name), FadeIn(name, rate_func=late(.4)), FadeOut(self.loss_eq), FadeIn(tau, rate_func=late(.4))], run_time=.9)
        self.play(self.logtau.animate.set_value(0), run_time=2.2)
        self.wait(self.READ * .7)
        self.say(r"With a small $\tau$, the best one takes all,", "even when the gap is tiny.", where=below)
        self.play(self.logtau.animate.set_value(np.log(.01)), run_time=2.4)
        self.wait(self.READ * .7)
        self.say("We start at 0.07, as CLIP does.", r"Then $\tau$ is learned with the network.", where=below)
        self.play(self.logtau.animate.set_value(np.log(S.TAU0)), run_time=1.8)
        self.wait(self.READ * .7)
        self.tau, self.name = tau, name

    # ---------------------------------------------------------------------------- 5. the same photo twice
    def duplicates(self):
        below = P(self.TX, 2.85)
        name = text("Same photo twice", Size.SECTION, C.clip, bold=True).move_to(P(self.TX, self.TY), UL)
        new = COS.copy(); new[0] = ROW1
        new[4] = [.66, .41, .03, .27, 0, .09]
        new[:, 4] = new[:, 0]
        ph, sm = Photo("dog", .72, self.ph[4].points.mean(0)), Photo("dog", .66, self.small[4].points.mean(0))
        x = Img(norm(simulate_eeg(seed=41)), eeg_colormap(), self.eeg[4].points)
        _, y = vectors(COS, GRAM)
        yv = self.yvol(4, y[0])
        fresh = {(i, j): self.cell(i, j, new[i, j]) for i in range(6) for j in range(6) if i == 4 or j == 4}
        # the second dog trial: same cosine with both dogs
        z5 = new[4, [0, 1, 2, 3, 5]] @ np.linalg.pinv(y[[0, 1, 2, 3, 5]]).T
        u = np.linalg.svd(y[[0, 1, 2, 3, 5]])[2][-1]
        zv = self.zvol(4, z5 + np.sqrt(1 - z5 @ z5) * u)
        self.say("The dog can come twice in a batch:", "the second one counts as a wrong answer.", where=below,
                 extra=[FadeOut(self.name), FadeIn(name, rate_func=late(.4)), FadeOut(self.tau), *self.light({(0, j) for j in range(6)}, [0, 4])], run_time=.9)
        # p is redrawn from the cosines: blend the fifth one towards the dog
        mix5, old = ValueTracker(0), self.cos

        def cos():
            c = old().copy(); c[4] = (1 - mix5.get_value()) * c[4] + mix5.get_value() * c[0]
            return c
        self.p = lambda: softmax(cos(), S.TAU0, np.array([1, 1, 1, 1, self.keep5.get_value(), 1]))
        self.play(FadeIn(ph), FadeIn(sm), FadeIn(x), FadeIn(yv), FadeIn(zv), *[FadeOut(self.cells[i][j]) for i, j in fresh],
                  *[FadeIn(m) for m in fresh.values()], mix5.animate.set_value(1), run_time=1.6)
        for (i, j), m in fresh.items():
            self.cells[i][j] = m
        f5 = Square(.7, stroke_color=C.correct, stroke_width=5).move_to(sm.points.mean(0)).set_z_index(8)
        self.play(Create(f5), run_time=.5)
        self.wait(self.READ * .8)
        # the mask
        m1, m2 = [VGroup(Square(self.CELL, stroke_color=C.muted, stroke_width=2.5, fill_color=C.bg, fill_opacity=1),
                         Line(P(-.37, -.37), P(.37, .37), color=C.muted, stroke_width=2.5)).move_to(self.at(*q)).set_z_index(6) for q in ((0, 4), (4, 0))]
        out = VGroup(Line(P(-.28, -.28), P(.28, .28)), Line(P(-.28, .28), P(.28, -.28))).set_stroke(C.muted, 4).move_to(sm.points.mean(0)).set_z_index(9)
        dark = Square(.72, stroke_width=0, fill_color=C.bg, fill_opacity=.7).move_to(sm.points.mean(0)).set_z_index(8.5)
        self.say("So we mask it: the same photo", "is never a wrong answer.", where=below,
                 extra=[FadeIn(m1), FadeIn(m2), self.shade[4][0].animate.set_fill(opacity=0)], run_time=1)
        self.play(self.keep5.animate.set_value(0), FadeIn(dark), FadeIn(out), FadeOut(f5), run_time=1.6)
        self.wait(self.READ * .8)
        # leave only the table
        self.bars.clear_updaters()
        chart = [self.bars, self.axis, *self.small, sm, self.seen, dark, out, self.eq, name, self.row]
        self.play(*[FadeOut(m) for m in chart], *self.light({(i, j) for i in range(6) for j in range(6)}, range(6)), run_time=.8)
        self.heads.add(ph, x, yv, zv, m1, m2)

    # ---------------------------------------------------------------------------- 6. the real batch
    def big_batch(self):
        B, size, c = 128, 6.1, P(-2.75, -.1)
        rng = np.random.default_rng(1)
        stim = rng.integers(0, 576, B); stim[:6] = [1000, 1001, 1002, 1003, 1000, 1005]
        same = stim[:, None] == stim[None]
        np.fill_diagonal(same, False)
        noise = rng.normal(.14, .13, (B, B))
        noise[:6, :6] = np.vstack([ROW1, COS[1:]])
        a, b = noise.copy(), .06 + .55 * (noise - .1).clip(-.1, .5)
        np.fill_diagonal(b, rng.uniform(.62, .85, B))
        mixv = ValueTracker(0)
        stops = [ramp(C.text, t).to_hex() for t in (.04, .44, .84)]

        def pixels(t):
            v = (1 - t) * a + t * b
            im = ramp_array(np.clip(v, 0, 1), stops)
            im[same] = np.array(ManimColor(C.bg).to_rgb()) * 255
            return im
        h = size / 2
        big = ImageMobject(pixels(0)); big.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        big.points = np.array([c + P(-h, h), c + P(h, h), c + P(-h, -h), c + P(h, -h)])
        rest = Group(*[m for m in self.mobjects if m not in (self.sentence,) and not isinstance(m, ValueTracker)
                       and not any(m is q for r in self.cells for q in r) and not any(m is q for q in self.diag)])
        small = VGroup(*[q for r in self.cells for q in r], *self.diag)
        k = size / B / self.PITCH
        corner = self.at(0, 0) + P(-self.PITCH, self.PITCH) / 2
        # the whole table becomes the top left corner of the real one
        start = [corner + (p - (c + P(-h, h))) / k for p in big.points]
        target = big.points.copy()
        big.points = np.array(start); big.set_z_index(-3)
        lab = VGroup(text("128 EEG trials", Size.LABEL, C.eeg).rotate(PI / 2).move_to(c + P(-h - .3, 0)),
                     text("128 photos", Size.LABEL, C.image).move_to(c + P(0, h + .28)))
        self.play(FadeOut(rest), FadeOut(self.sentence), run_time=.7)
        self.sentence = None
        zoom = ValueTracker(0)
        grow = lambda t: k ** t  # constant zoom speed
        s0, f0 = small.copy(), np.array(start)

        def place(m):
            t = zoom.get_value(); w = (1 - grow(t)) / (1 - k)
            m.points = (1 - w) * f0 + w * target
        big.add_updater(place)

        def shrink(m):
            t = zoom.get_value(); w = (1 - grow(t)) / (1 - k)
            o = (1 - w) * corner + w * (c + P(-h, h))
            m.become(s0.copy().scale(grow(t), about_point=corner).shift(o - corner))
            m.set_opacity(0) if t > .6 else m.set_stroke(width=5 * grow(t), family=True) if t > 0 else None
            for q in m.submobjects[:36]:
                q.set_stroke(width=0)
        self.add(big)
        small.add_updater(shrink); self.add(small)
        self.play(zoom.animate(rate_func=smooth).set_value(1), FadeIn(lab, rate_func=late(.7)), run_time=2.5)
        small.clear_updaters(); self.remove(small); big.clear_updaters()
        i = 45; y = c[1] + h - (i + .5) * size / B
        line = Rectangle(width=size + .06, height=size / B + .07, stroke_color=C.clip, stroke_width=4).move_to(P(c[0], y))
        dot = Square(size / B + .1, stroke_color=C.correct, stroke_width=4).move_to(P(c[0] - h + (i + .5) * size / B, y))
        self.say("The real batch: in each row,", "one photo is right,", "up to 127 are wrong.", extra=[Create(line), FadeIn(dot, rate_func=late(.6))], run_time=1)
        self.wait(self.READ)
        big.add_updater(lambda m: m.__setattr__("pixel_array", np.dstack([pixels(mixv.get_value()), np.full((B, B), 255, np.uint8)])))
        sim = text("simulated, ideal training", Size.LABEL, C.muted).move_to(P(self.TX, -2.95), LEFT)
        self.say("When the training works,", "the diagonal lights up.", extra=[FadeIn(sim), FadeOut(line), FadeOut(dot)])
        self.play(mixv.animate(rate_func=smooth).set_value(1), run_time=2.8)
        self.wait(self.READ * .6)
        big.clear_updaters()
        self.play(*[FadeOut(m) for m in (big, lab, sim, self.sentence)], run_time=.7)
        self.sentence = None

    # ---------------------------------------------------------------------------- 7. the ambiguous EEG
    def ambiguous(self):
        ball = S.Sphere(int(620 * config.pixel_height / 1080))
        t = {k: ValueTracker(v) for k, v in dict(clock=0, split=0, mse=0, clip=0, lm=0, lc=0).items()}
        val = lambda k: t[k].get_value()
        t["clock"].add_updater(lambda m, dt: m.increment_value(dt))
        path = {k: S.ball_descent(k) for k in ("mse", "clip")}
        yaw = lambda: .2 * np.sin(.35 * val("clock"))
        R = lambda: S.rotation(yaw(), .10)
        rad = 1.72

        def centre(name):
            s = val("split")
            return P(-2.9 - .65 * s, .42) if name == "mse" else P(3.55, .42)

        def make(name, light):
            im = ImageMobject(ball.render(name, R(), 0))

            def up(m):
                m.pixel_array = ball.render(name, R(), val(light))
                c, h = centre(name), rad * 1.01
                m.points = np.array([c + P(-h, h), c + P(h, h), c + P(-h, -h), c + P(h, -h)])
            up(im)
            return im.add_updater(up)
        screen = lambda name, p: centre(name) + rad * P(*(R() @ p)[:2])
        spot = dict(dog=(-2.5, .75), cat=(2.5, .75), bear=(0, 2.4), flowers=(-2.5, -.75), pizza=(2.5, -.75))

        def around(name):
            """Photos around the ball, each one tied to its point."""
            g = Group()
            for k, q in spot.items():
                seen = k in ("dog", "cat")
                ph = Photo(k, .95, centre(name) + P(*q)).set_z_index(4)
                ph.add_updater(lambda m, q=q: m.place(.95, centre(name) + P(*q)))
                g.add(ph)
                if seen:
                    g.add(always_redraw(lambda q=q: Square(1., stroke_color=C.correct, stroke_width=5).move_to(centre(name) + P(*q)).set_z_index(5)))

                def tie(k=k, q=q):
                    a, b = screen(name, S.BALL[k]), centre(name) + P(*q)
                    d = b - a
                    b = b - d * min(.5 / max(abs(d[0]), 1e-6), .5 / max(abs(d[1]), 1e-6))
                    return VGroup(Line(a, b, stroke_color=C.image, stroke_width=2, stroke_opacity=.8), Dot(a, .075, color=C.image)).set_z_index(3)
                g.add(always_redraw(tie))
            return g

        def zdot(name):
            def f():
                n = int(round(val(name) * 399))
                pts = [screen(name, p) for p in path[name][:n + 1]]
                g = VGroup()
                if n > 1:
                    g.add(VMobject(stroke_color=C.eeg, stroke_width=5).set_points_as_corners(pts))
                g.add(Dot(pts[-1], .12, color=C.eeg).set_stroke(C.bg, 2))
                g.add(math("z", Size.SECTION, C.text).next_to(pts[-1], DR, buff=.1).set_stroke(C.bg, 4, background=True))
                return g.set_z_index(6)
            return always_redraw(f)
        self.add(t["clock"])
        # two trials, almost the same EEG
        X = simulate_eeg(seed=61); X2 = X + .22 * simulate_eeg(seed=62)
        box = lambda c: [c + P(-1.7, .85), c + P(1.7, .85), c + P(-1.7, -.85), c + P(1.7, -.85)]
        e1, e2 = [Img(norm(x), eeg_colormap(), box(P(-1.4, y))) for x, y in ((X, 1.45), (X2, -.75))]
        p1, p2 = Photo("dog", 1.7, P(2.2, 1.45)), Photo("cat", 1.7, P(2.2, -.75))
        ars = [arrow(P(.4, y), P(1.3, y), C.muted) for y in (1.45, -.75)]
        mid = P(0, -2.75)
        title = text("What does it change?", Size.SECTION, bold=True).move_to(P(Layout.LEFT, 3.35), LEFT)
        two = lines("EEG is noisy: two different photos", "can give almost the same signal.", side=ORIGIN).move_to(mid)
        self.play(FadeIn(title), *[FadeIn(m) for m in (e1, e2, p1, p2, *ars)], FadeIn(two), run_time=.9)
        sim = text("simulated EEG", Size.LABEL, C.muted).next_to(e1, UP, buff=.12)
        self.play(FadeIn(sim), run_time=.3)
        self.wait(self.READ)
        # the ball
        bm, am, zm = make("mse", "lm"), around("mse"), zdot("mse")
        toy = text("toy example, 3 dimensions", Size.LABEL, C.muted).move_to(P(0, 3.72))
        where = P(1.25, 1.9)
        self.play(*[FadeOut(m) for m in (title, e1, e2, p1, p2, *ars, two, sim)], run_time=.5)
        self.play(FadeIn(bm), FadeIn(am), FadeIn(toy), run_time=.8)
        self.say("Each photo is a point on the sphere.", r"The two trials share the same $\eeg{z}$.", where=where, extra=[FadeIn(zm)])
        self.wait(self.READ + .4)
        nm = always_redraw(lambda: text("MSE", Size.SECTION, C.mse, bold=True).move_to(centre("mse") + P(-2.5, 2.4)))
        self.say(r"\mse{MSE} moves $\eeg{z}$ to the middle.", "Bright: low loss.", where=where, extra=[FadeIn(nm), t["lm"].animate.set_value(1)], run_time=1)
        self.play(t["mse"].animate(rate_func=smooth).set_value(1), run_time=2.5)
        self.wait(self.READ * .6)

        def order(name, keys):
            """The photos sorted by their cosine with the final z."""
            zf = path[name][-1]; c = {k: zf @ S.BALL[k] for k in S.BALL}
            assert sorted(c, key=lambda k: -round(c[k], 2))[0] in keys[:2 if name == "clip" else 1], c
            g = Group(text("closest:", Size.LABEL, C.muted).move_to(P(-1.75, 0)))
            for i, k in enumerate(keys):
                q = P(-.6 + 1.15 * i, 0)
                ph = Photo(k, .78, q); g.add(ph)
                if k in ("dog", "cat"):
                    g.add(Square(.82, stroke_color=C.correct, stroke_width=4).move_to(q))
                g.add(text(f"{c[k]:.2f}", Size.LABEL).move_to(q + P(0, -.58)))
            return g
        om = order("mse", ["bear", "dog", "cat"]).shift(P(-2.9, -2.02))
        self.say("But the bear is there:", "a photo that nobody saw comes first.", where=where, extra=[FadeIn(om)])
        self.wait(self.READ + .5)
        # CLIP next to it
        bc, ac, zc = make("clip", "lc"), around("clip"), zdot("clip")
        nc = text("CLIP", Size.SECTION, C.clip, bold=True).move_to(P(3.55 - 2.5, 2.82))
        self.play(FadeOut(self.sentence), t["split"].animate.set_value(1), om.animate.shift(.65 * LEFT), run_time=1)
        self.sentence = None
        self.play(FadeIn(bc), FadeIn(ac), FadeIn(nc), run_time=.7)
        cap = Caption(r"\clip{CLIP}: same start, but the other photos push $\eeg{z}$ away.")
        self.play(FadeIn(cap), FadeIn(zc), t["lc"].animate.set_value(1), run_time=1)
        self.play(t["clip"].animate(rate_func=smooth).set_value(1), run_time=3)
        oc = order("clip", ["dog", "cat", "bear"]).shift(P(3.55, -2.02))
        cap2 = Caption(r"It still hesitates between the dog and the cat, but both come first.")
        self.play(FadeOut(cap, rate_func=late(0, .45)), FadeIn(cap2, rate_func=late(.45)), FadeIn(oc), run_time=.8)
        self.wait(self.READ + .6)
        cap3 = Caption(r"On real EEG, which one is better? We train both and measure.")
        self.play(FadeOut(cap2, rate_func=late(0, .45)), FadeIn(cap3, rate_func=late(.45)), run_time=.7)
        self.wait(self.READ + .4)
