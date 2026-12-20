"""Block 2 (Kenzo): why EEG is hard, the data, the pipeline, the interface problem, the small network (block 3: b3_encoder.py).

Timed on Kenzo's recording (final/cues/02_pipeline_kenzo.json); the cues use his words, not the script's. Numbers: report (Method, Table 1). The EEG, the CNN maps, the order of the
six photos in the ranking, the weights of the MLP and the places of the vectors in the latent space are
illustrations. On the wall of 200 test images, 32 light up (16.1 %) and 14 stay (7.2 %): the counts are the
result, which images light up is not.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nets import *  # noqa: E402,F403
from people3d import Solid, bust, skull_on  # noqa: E402
from space3d import Space3D  # noqa: E402
from common import _GL  # noqa: E402
from elastic import Elastic  # noqa: E402


class Count(VGroup):
    """A whole number that can change at every frame (the ten digits are typeset once)."""

    def __init__(self, center, size=Size.SECTION, color=C.text):
        super().__init__()
        self.d = [text(str(k), size, color) for k in range(10)]
        self.adv = 1.06 * max(m.width for m in self.d)
        self.c, self.n = np.array(center, float), None
        self.set(0)

    def set(self, n: int):
        if n != self.n:
            self.n = n
            t = str(n)
            self.submobjects = [] if n <= 0 else [self.d[int(q)].copy().move_to(self.c + (i - (len(t) - 1) / 2) * self.adv * RIGHT) for i, q in enumerate(t)]
        return self


class Fly(Animation):
    """Copies of things (electrodes, photos) fly one after the other to a number, which counts them as they land."""

    def __init__(self, count: Count, n, source, make, first=0., flight=.45, then=None, **kw):
        self.count, self.k, self.source, self.make, self.then = count, n, source, make, then
        self.t0 = first + np.linspace(0, 1 - flight - first, n)      # take-off of each copy
        self.flight, self.air = flight, Group()
        kw.setdefault("rate_func", linear)
        super().__init__(Group(self.air, count), **kw)

    def interpolate_mobject(self, alpha):
        t = self.rate_func(alpha)
        on = []
        for k in np.flatnonzero((t > self.t0) & (t < self.t0 + self.flight)):
            u = (t - self.t0[k]) / self.flight
            a, b = self.source(k), self.count.c
            e = u * u * (3 - 2 * u)
            on.append(self.make(k, (1 - e) * a + e * b + .22 * np.sin(PI * e) * np.sign(a[0] - b[0] + 1e-3) * RIGHT, u))
        self.air.submobjects = on
        self.count.set(int((t >= self.t0 + self.flight - 1e-6).sum()))
        if self.then:
            self.then(t)

    def clean_up_from_scene(self, scene):
        super().clean_up_from_scene(scene)
        self.air.submobjects = []
        scene.remove(self.air)


class B2Pipeline(Elastic, Sync):
    """One idea of the voice = one picture that moves; the networks are those of nets.py."""

    BLOCK = "02_pipeline_kenzo"
    Y = 1.25     # centre height of the pipeline

    def construct(self):
        self.fmri_or_eeg()
        self.skull_and_average()
        self.datasets()
        self.pipeline()
        self.interface_problem()
        self.small_network()
        self.finish()

    def wipe(self, *keep, run_time=Time.FAST):
        out = [m for m in self.mobjects if not any(m is k for k in keep)]
        self.play(FadeOut(Group(*out)), run_time=run_time)

    # ------------------------------------------------------------------ 1. a scanner, or a cap
    def fmri_or_eeg(self):
        L, R = P(-3.5, .95), P(3.5, .95)
        brain = self.brain = brain3d(self, 3.9, P(0, .35), yaw=-70)
        self.play(FadeIn(brain), run_time=Time.MOVE)
        self.at("Compare it", -.3)
        mri = Solid(self, "scanner", 4.9, L, yaw=-36, spin=-1.1, span=1.75)
        name = lambda a, b, x: VGroup(text(a, Size.BODY, C.text), label(b)).arrange(RIGHT, buff=.28, aligned_edge=DOWN).move_to(P(x, -1.45))
        nl, ne = name("fMRI", "one picture every 2 s", L[0]), name("EEG", "one value every millisecond", R[0])
        for q, c in ((nl, L), (ne, R)):
            q.home = q[0].get_center().copy()
            q[0].set_x(c[0])
        self.play(brain.animate.move_to(R + .1 * UP).scale(.82), run_time=Time.MOVE)
        self.play(FadeIn(mri), FadeIn(nl[0]), FadeIn(ne[0]), run_time=Time.ENTER)
        self.at("Scanners reconstruct", .3)
        self.play(mri.slide.animate.set_value(1), run_time=2.1, rate_func=Ease.MOVE)
        self.play(mri.glow.animate.set_value(1), run_time=.6)

        # the same four seconds twice: the scanner gives a picture of the brain now and then, the cap a whole signal
        w, y = 4.6, -3.2
        sec = lambda c, t: P(c[0] - w / 2 + w * t / 4, y)

        def time_axis(c):
            return VGroup(Line(sec(c, 0), sec(c, 4), color=C.muted, stroke_width=2),
                          *[Line(sec(c, t) + .07 * DOWN, sec(c, t) + .07 * UP, color=C.muted, stroke_width=2) for t in (0, 2, 4)],
                          *[label(f"{t} s").move_to(sec(c, t) + .32 * DOWN) for t in (0, 2, 4)])
        ax = [time_axis(c) for c in (L, R)]
        gl = _GL[brain.brain.px]
        snaps = []
        for k, lv in enumerate(((.95, .25, .15), (.35, .9, .2), (.7, .3, .9))):
            m = ImageMobject(gl.render(dict(zip(("occipital", "temporal", "parietal"), lv)), -60., 14., .95))
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
            snaps.append(m.scale_to_fit_height(1.25).move_to(sec(L, 2 * k) + .72 * UP))
        play_head = lambda c: Line(sec(c, 0) + .12 * DOWN, sec(c, 0) + 1.2 * UP, color=C.text, stroke_width=2.5)
        tunnel = L + P(.05, .25)

        def out(m):
            """A picture leaves the tunnel of the scanner and falls into its place on the time axis."""
            q, h = m.get_center().copy(), m.height

            def f(o, a):
                o.scale_to_fit_height(h * (.35 + .65 * a)).move_to((1 - a) * tunnel + a * q + .5 * np.sin(PI * a) * LEFT * .4)
                o.set_opacity(min(1, 3 * a))
            f(m, 0)
            return UpdateFromAlphaFunc(m, f, run_time=.45, rate_func=Ease.MOVE)
        head = play_head(L)
        self.at("they are", -.35)
        self.play(FadeIn(ax[0]), FadeIn(head), nl[0].animate.move_to(nl.home), FadeIn(nl[1]), run_time=.3)
        self.play(out(snaps[0]), run_time=.45)
        for k in (1, 2):
            self.play(head.animate.move_to(sec(L, 2 * k) + .54 * UP), run_time=.42, rate_func=Ease.LINEAR)
            self.play(out(snaps[k]), run_time=.42)

        # the brain goes into the head of the person who walks
        self.at("EEG is cheap", -.85)
        walk = Solid(self, "walker", 5.2, R + .05 * UP, yaw=42, spin=-1.5, span=1.02)
        feet = R[1] - 1.64
        ground = always_redraw(lambda: self.ground(R[0], feet))
        in_head = R + P(0, .05 + 1.33)
        b0, h0 = brain.brain.get_center().copy(), brain.brain.height
        brain.set_z_index(3)

        def enter(g, a):
            e = smooth(min(1, a / .86))
            h = h0 * (.105 / .82) ** e                               # constant ratio: it shrinks regularly
            g.scale(h / g.brain.height).move_to((1 - e) * b0 + e * in_head)
            g.brain.op = float(np.clip((1 - a) / .14, 0, 1))
        self.play(FadeOut(head), FadeIn(walk, rate_func=late(0, .6)), FadeIn(ground, rate_func=late(0, .6)),
                  UpdateFromAlphaFunc(brain, enter, rate_func=linear), run_time=1.35)
        self.remove(brain, *brain)
        x = simulate_eeg(n=24, seed=4)
        eeg = np.concatenate([x[17], x[15], x[12], x[17][::-1]]); eeg = eeg / np.abs(eeg).max()
        wave = VMobject(stroke_color=C.eeg, stroke_width=2.8).set_points_as_corners(
            [sec(R, 4 * i / 799) + (.66 + .5 * v) * UP for i, v in enumerate(np.interp(np.linspace(0, len(eeg) - 1, 800), np.arange(len(eeg)), eeg))])
        head = play_head(R)
        self.play(FadeIn(ax[1]), FadeIn(head), ne[0].animate.move_to(ne.home), FadeIn(ne[1]), run_time=.25)
        self.play(Create(wave), head.animate.move_to(sec(R, 4) + .54 * UP), run_time=1.25, rate_func=Ease.LINEAR)
        self.at("But the", -.3)
        self.wipe(run_time=.35)

    def ground(self, x, y, half=1.5, step=.42):
        """Marks on the floor, which pass under the person."""
        g, o = VGroup(), (self.renderer.time * .75) % step
        for u in np.arange(-half, half, step) + o:
            g.add(Line(P(x + u, y), P(x + u + .2, y), color=C.muted, stroke_width=2.5,
                       stroke_opacity=.75 * np.cos(np.clip(u / half, -1, 1) * PI / 2)))
        return g

    # ------------------------------------------------------------------ 2. the skull, then the average
    def skull_and_average(self):
        rng = np.random.default_rng(6)
        c = P(-4.75, .45)
        g = brain3d(self, 3.9, c, yaw=-112)
        b = g.brain
        b.SPEED = 8.0                                         # the links to the electrodes stay readable
        b.show.set_value(0)
        g.set_z_index(1); b.dots.set_z_index(4)
        sk = skull_on(self, b).set_z_index(2)
        from style.scalp import NAMES
        M = 340
        t = np.linspace(0, 1, M)
        bump = lambda m, s: np.exp(-.5 * ((t - m) / s) ** 2)
        erp = -.7 * bump(.14, .03) + 2.3 * bump(.33, .055) + 1.2 * bump(.54, .07) - 1.1 * bump(.72, .04) + .6 * bump(.88, .04)
        ker = np.hanning(19) / np.sqrt((np.hanning(19) ** 2).sum())
        fuzz = lambda *n: np.apply_along_axis(lambda q: np.convolve(q, ker, "same"), -1, rng.normal(size=(*n, M)))

        # eight channels, from top to bottom on the head, so that their links do not cross
        ch = [NAMES.index(k) for k in ("Cz", "CPz", "CP3", "Pz", "P3", "PO3", "Oz", "P7")]
        ch.sort(key=lambda k: -b.dots[k].get_y())
        N, one = len(ch), [i for i, k in enumerate(ch) if NAMES[k] == "Oz"][0]
        gain = np.linspace(.7, 1.1, N)[:, None] * np.where(rng.uniform(size=(N, 1)) < .25, -1, 1)
        gain[one] = 1.
        K, R = 6, 40                                          # cards drawn, trials averaged (the last cards stand for many)
        trials = gain * erp + 1.15 * fuzz(R, N)
        used = np.round(np.interp(np.arange(K + 1), [0, 1, 2, 3, 4, 5, 6], [0, 1, 3, 7, 14, 25, R])).astype(int)
        means = [None] + [trials[:n].mean(0) for n in used[1:]]

        W, H, yc = 3.5, 4.9, .25                              # a card = one trial
        xa, xb = -.35, 4.75                                   # centres of the pile and of the average
        rowy = lambda i: yc + H / 2 - 1.2 - i * (H - 1.6) / (N - 1)
        one_x, all_x = (-1.95, 6.6), (xa - W / 2 + .2, xa + W / 2 - .2)

        # the signal of one place: first inside the brain, then read outside the skull
        o = ValueTracker(0)       # 0: on the cortex, 1: outside the skull
        dr, weak, noisy, card = ValueTracker(0), ValueTracker(0), ValueTracker(0), ValueTracker(0)
        big_noise = fuzz(1)[0]

        def spot(k, out=1.):
            mid = b.get_center()
            return mid + (b.dots[k].get_center() - mid) * (.80 + .22 * out)

        def live():
            q, m = VGroup(), card.get_value()
            x0, x1 = (1 - m) * one_x[0] + m * all_x[0], (1 - m) * one_x[1] + m * all_x[1]
            y0 = (1 - m) * .45 + m * rowy(one)
            X = np.linspace(x0, x1, M)
            a = .62 * (1 - .74 * weak.get_value()) * (1 - m) + .105 * m
            nz = noisy.get_value()
            y = y0 + a * erp * (1 if m < 1 else 1) + (.27 * (1 - m)) * nz * big_noise + m * .105 * (trials[0][one] - erp)
            n = max(2, int(dr.get_value() * M))
            s0 = spot(ch[one], o.get_value())
            if weak.get_value() > 0 and m < 1:                # what the signal was inside
                q.add(VMobject(stroke_color=C.text, stroke_width=2, stroke_opacity=.28 * min(1, 3 * weak.get_value()) * (1 - m))
                      .set_points_as_corners(np.stack([X, .45 + .62 * erp, 0 * X], 1)))
            q.add(Line(s0, P(x0, y[0]), stroke_color=C.eeg, stroke_width=2, stroke_opacity=.7 * b.op))
            q.add(VMobject(stroke_color=C.eeg, stroke_width=3.4 - 1.4 * m, stroke_opacity=b.op).set_points_as_corners(np.stack([X[:n], y[:n], 0 * X[:n]], 1)))
            q.add(Dot(s0, .085, color=C.text, fill_opacity=b.op), Dot(s0, .06, color=C.eeg, fill_opacity=b.op))
            return q.set_z_index(6)
        sig = always_redraw(live)
        l1 = label("inside the brain", C.text, Size.CAPTION).move_to(P(2.3, 2.6))
        l2 = label("outside the skull", C.text, Size.CAPTION).move_to(l1)
        self.add(sig)
        self.play(FadeIn(g), FadeIn(l1), dr.animate(rate_func=late(.25, 1, linear)).set_value(1), run_time=.6)
        self.at("skull", .1)
        self.play(FadeIn(sk), o.animate(rate_func=late(.3)).set_value(1), FadeOut(l1, rate_func=late(.2, .6)), FadeIn(l2, rate_func=late(.6)), run_time=.6)
        self.play(weak.animate.set_value(1), run_time=.55)
        self.at("so the noise", -.25)
        self.play(noisy.animate.set_value(1), run_time=.6)

        # every electrode gives its own line: one trial = one card
        def cardbox(k, depth):
            d = depth * P(.13, .13)
            pic = tile("things_flamingo_seen", .62, P(xa - W / 2 + .5, yc + H / 2 - .43) + d, TRUE, 2)
            r_ = RoundedRectangle(width=W, height=H, corner_radius=.12, stroke_color=C.muted, stroke_width=1.8, fill_color=C.surface, fill_opacity=1).move_to(P(xa, yc) + d)
            return r_, pic

        def rows(Y, x, d=0 * RIGHT, op=1., width=2.):
            X = np.linspace(x - W / 2 + .2, x + W / 2 - .2, M)
            return VGroup(*[VMobject(stroke_color=C.eeg, stroke_width=width, stroke_opacity=op).set_points_as_corners(
                np.stack([X, rowy(i) + .105 * Y[i], 0 * X], 1)) for i in range(N)]).shift(d)
        first = rows(trials[0], xa)
        hold = ValueTracker(1)                                # 0: the card has left, the links go
        links = lambda: VGroup(*[VGroup(Line(spot(k), P(xa - W / 2 + .2, rowy(i) + .105 * trials[0][i][0]), stroke_color=C.eeg, stroke_width=1.6, stroke_opacity=.65 * hold.get_value()),
                                             Dot(spot(k), .075, color=C.text), Dot(spot(k), .052, color=C.eeg)) for i, k in enumerate(ch)]).set_z_index(6)
        grow_l = ValueTracker(0)
        wires = always_redraw(lambda: VGroup(*[v for i, v in enumerate(links()) if i != one and grow_l.get_value() * N > abs(i - one) - .5]))
        front, pic0 = cardbox(0, 0)
        front.set_z_index(3); pic0.set_z_index(5); first.set_z_index(5)
        rest = VGroup(*[l_ for i, l_ in enumerate(first) if i != one])
        self.at("and we must", -.45)
        self.add(wires)
        self.play(card.animate(rate_func=late(0, .6)).set_value(1), FadeOut(l2, rate_func=late(0, .3)), FadeIn(front, rate_func=late(.25, .7)), FadeIn(pic0, rate_func=late(.35, .8)),
                  b.show.animate(rate_func=late(0, .7)).set_value(1), grow_l.animate(rate_func=late(.3, 1)).set_value(1),
                  LaggedStart(*[Create(l_) for l_ in rest], lag_ratio=.12, rate_func=late(.3)), run_time=1.0)
        self.remove(sig, wires)
        wires = always_redraw(links)
        self.add(wires, first)

        # the same photo again and again: more cards behind
        cards = [Group(front, pic0, first)]
        for k in range(1, K):
            bx, pc = cardbox(k, k)
            bx.set_z_index(3 - .1 * k); pc.set_z_index(3.02 - .1 * k)
            ln = rows(trials[k], xa, k * P(.13, .13)).set_z_index(3.04 - .1 * k)
            cards.append(Group(bx, pc, ln))
        self.at("average", -.2)
        self.play(LaggedStart(*[FadeIn(q, shift=.35 * DL) for q in cards[1:]], lag_ratio=.18), run_time=.75)

        # each card slides to the right, onto the average: the noise goes, the response stays
        goal = RoundedRectangle(width=W, height=H, corner_radius=.12, stroke_color=C.eeg, stroke_width=2.5, fill_color=C.surface, fill_opacity=1).move_to(P(xb, yc)).set_z_index(1)
        gpic = tile("things_flamingo_seen", .62, P(xb - W / 2 + .5, yc + H / 2 - .43), TRUE, 2).set_z_index(5)
        gname = label("average", C.text, Size.CAPTION).move_to(P(xb + .3, yc + H / 2 - .43)).set_z_index(5)
        lands = ValueTracker(0)

        def avg():
            v = lands.get_value()
            k = int(np.floor(v)); e = v - k
            if v < 1:                                         # (an empty group would lose its z_index)
                return rows(means[1], xb, op=0.).set_z_index(6)
            Y = means[min(k, K)] if k >= K else (1 - e) * means[k] + e * means[k + 1]
            return rows(Y, xb, width=2. + .9 * v / K).set_z_index(6)
        mean_l = always_redraw(avg)
        self.add(mean_l)

        def slide(k):
            q, u0 = cards[k], k / (K + 1.2)
            dx = (xb - xa) * RIGHT - k * P(.13, .13)
            pos = [m.get_center().copy() for m in q]

            def f(m, a):
                e = smooth(a)
                for z, p0 in zip(m, pos):
                    z.move_to(p0 + e * dx)
                fade = float(np.clip((1 - a) / .22, 0, 1))
                m[0].set_fill(opacity=fade).set_stroke(opacity=fade); m[2].set_stroke(opacity=fade)
                see(m[1], fade)
                for z, zi in zip(m, (7, 7.1, 7.2)):
                    z.set_z_index(zi + .3 * (K - k) / K if a > 0.02 else z.z_index)
            return UpdateFromAlphaFunc(q, f, rate_func=late(u0, min(1, u0 + .32), linear))
        self.play(hold.animate(rate_func=late(0, .12)).set_value(0), FadeIn(goal, rate_func=late(0, .2)), FadeIn(gpic, rate_func=late(.1, .3)), FadeIn(gname, rate_func=late(.1, .3)),
                  *[slide(k) for k in range(K)],
                  lands.animate(rate_func=lambda a: float(np.clip((a * (K + 1.2) - .32 * (K + 1.2) + 1) / K, 0, 1)) if a * (K + 1.2) > .30 * (K + 1.2) else 0.).set_value(K), run_time=1.75)
        self.remove(*cards, *[m for q in cards for m in q])
        self.at("THINGS-EEG2 with", -.4)
        self.wipe(run_time=.3)

    # ------------------------------------------------------------------ 3. two datasets, drawn
    THINGS63 = ("Fp1 F3 F7 FT9 FC5 FC1 C3 T7 TP9 CP5 CP1 Pz P3 P7 O1 Oz O2 P4 P8 TP10 CP6 CP2 Cz C4 T8 FT10 FC6 FC2 F4 F8 Fp2 "
                "AF7 AF3 AFz F1 F5 FT7 FC3 FCz C1 C5 TP7 CP3 P1 P5 PO7 PO3 POz PO4 PO8 P6 P2 CPz CP4 TP8 C6 C2 FC4 FT8 F6 F2 AF4 AF8").split()

    def datasets(self):
        from style.scalp import NAMES, XY
        where = dict(zip(NAMES, XY)) | {"FT9": (-1.20, .40), "FT10": (1.20, .40), "TP9": (-1.20, -.40), "TP10": (1.20, -.40)}
        caps = ([where[k] for k in self.THINGS63], list(XY))
        XS, YN = (-4.75, -.1, 4.75), -2.5
        words = VGroup(*[label(w).move_to(P(x, YN - .55)) for w, x in zip(("subjects", "electrodes", "test images"), XS)])

        def dataset(name, subjects, els, grid, kind, times, run):
            """Three things to count, each flies to its number. ``times``: when the electrodes and the images start."""
            title = text(name, Size.SECTION, C.text).move_to(P(0, 3.25))
            per = subjects // 2
            people = [bust(1.12, P(XS[0] + .86 * (i % per - (per - 1) / 2), .95 - 1.3 * (i // per)), i + (0 if kind == "things" else 3)) for i in range(subjects)]
            big = brain3d(self, 3.9, P(XS[1], .3), yaw=-70)
            montage(big.brain, els)
            big.brain.show.set_value(0)
            wall = Wall(*grid, 4.2 if kind == "things" else 3.6, P(XS[2], .35), kind)
            wall.show(np.zeros(wall.n))
            n = [Count(P(x, YN)) for x in XS]
            el = big.brain.dots

            def electrode(k, p, u):
                return Dot(p, .075 - .02 * u, color=interpolate_color(ManimColor(C.text), ManimColor(C.eeg), min(1, 2 * u)), fill_opacity=1).set_z_index(8)

            def lamp(anim):
                def f(t):
                    """The electrode lights up on the head when its copy leaves."""
                    big.brain.show.set_value(float(np.clip(np.searchsorted(anim.t0, t) / len(els), 0, 1)))
                return f
            e = Fly(n[1], len(els), lambda k: el[k].get_center(), electrode, flight=.34)
            e.then = lamp(e)
            order = np.argsort(np.add.outer(np.arange(grid[0]) / grid[0], np.arange(grid[1]) / grid[1]).ravel(), kind="stable")

            def photo(k, p, u):
                m = wall.tile(order[k]).move_to(p).scale(1.25 - .5 * u)
                return m.set_opacity(float(np.clip((1 - u) / .3, 0, 1))).set_z_index(8)
            f = Fly(n[2], wall.n, lambda k: wall.pos(order[k]), photo, flight=.28)

            def fill(t):
                a = np.zeros(wall.n); a[order] = np.clip((t - f.t0) / .05, 0, 1)
                wall.show(a)
            f.then = fill
            s = Fly(n[0], subjects, lambda k: people[k].get_center(), lambda k, p, u: VGroup(), flight=.12)
            T = run
            part = lambda a, d: (lambda r: squish_rate_func(r, a / T, min(1, (a + d) / T)))
            self.add(big, wall)
            pop = [FadeIn(q, scale=.6, rate_func=part(.62 * i / subjects + times[0], .25)(smooth)) for i, q in enumerate(people)]
            s.rate_func, e.rate_func, f.rate_func = part(times[0], .85)(linear), part(*times[1])(linear), part(*times[2])(linear)
            w_in = [] if words in self.mobjects else [FadeIn(words, rate_func=part(0, .4)(smooth))]
            self.play(FadeIn(title, rate_func=part(0, .35)(smooth)), *w_in, *pop, FadeIn(big, rate_func=part(times[1][0] - .4, .4)(smooth)), s, e, f, run_time=T)
            return [title, big, wall, *people, *n]

        assert (len(caps[0]), len(caps[1])) == (63, 64)
        self.at("THINGS-EEG2 with", -.15)
        A = dataset("THINGS-EEG2", 10, caps[0], (10, 20), "things", (.2, (.85, 1.55), (1.9, 1.45)), 3.4)
        self.at("and Alljoined-1", .05)
        self.play(*[FadeOut(m) for m in A], run_time=.3)
        B = dataset("Alljoined-1", 8, caps[1], (12, 16), "alljoined", (.1, (.75, 1.4), (1.75, 1.35)), 3.15)
        self.at("On both", -.4)
        self.wipe(run_time=.4)

    # ------------------------------------------------------------------ 4. the pipeline, with its forward pass
    def pipeline(self):
        y = self.Y
        enc = self.enc = EncoderNet(-6.75, y)
        z = self.z = column(PLAIN, -1.15, y, seed=1)
        self.fan = enc.fan(z)
        gen = self.gen = GeneratorNet(.5, y, shown=False)
        self.ipos, self.isz = P(6.0, y), 1.62
        n_enc = label("encoder", C.cnn, Size.CAPTION).move_to(P(-3.6, y + 1.45))
        wins = enc.windows()
        self.add(wins)
        self.at("On both")
        self.play(*enc.build(), FadeIn(n_enc, rate_func=late(.3, .6)), run_time=1.65)
        self.remove(wins)
        n_gen = VGroup(label("SDXL-Turbo", C.text, Size.CAPTION), frozen_tag()).arrange(RIGHT, buff=.25).move_to(P(2.7, y - 1.35))
        self.play(LaggedStart(*[Create(l_) for l_ in self.fan], lag_ratio=.02), FadeIn(z.shell, rate_func=late(0, .5)), FadeIn(z.img, rate_func=late(.5)),
                  LaggedStart(*[FadeIn(b, shift=.15 * RIGHT) for b in gen.blocks], lag_ratio=.15), FadeIn(n_gen, rate_func=late(.4)), run_time=.75)
        self.remove(z.shell, z.img); self.add(z)
        self.remove(*gen.blocks); self.add(gen)
        wire = self.wire = gen.wire(z.top(.5, .5))
        ip = label("IP-Adapter", PLAIN, Size.CAPTION).move_to(P(2.75, gen.ry + .32))
        self.at("with an", -.1)
        self.play(Create(wire[0]), Create(wire[1], lag_ratio=0, rate_func=late(.35)), FadeIn(wire.heads, rate_func=late(.7)), FadeIn(ip, rate_func=late(.4)), run_time=.95)

        # one step: the noise enters, the image comes out
        rng = np.random.default_rng(8)
        nz = ImageMobject((255 * np.clip(rng.normal(.5, .22, (28, 28, 3)), 0, 1)).astype("u1"))
        nz.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"]); nz.scale_to_fit_height(1.15).move_to(P(.75, -2.35))
        nb = Square(1.18, stroke_color=C.frozen, stroke_width=2.5).move_to(nz)
        a_n = arrow(P(.75, -1.72), P(.75, y - 1.28), C.muted)
        ln = label("noise").next_to(nb, LEFT, buff=.2)
        self.at("We use 1", -.15)
        self.play(FadeIn(nz), FadeIn(nb), FadeIn(ln), GrowArrow(a_n), run_time=.45)
        img = tile("things_jelly_beans_plain", self.isz, self.ipos, PLAIN)
        one = label("1 step", C.text, Size.CAPTION).next_to(img, DOWN, buff=.2)
        self.at("1 step", -.1)
        prompt, cur, lp, a_p = self.empty_prompt(P(3.7, -2.35), y)
        self.play(Pass(gen, wire, None, img, "things_jelly_beans_plain"), FadeIn(one, rate_func=late(.6)),
                  FadeIn(VGroup(prompt, lp), rate_func=late(.62, .9)), FadeIn(cur, rate_func=late(.62, .9)), GrowArrow(a_p, rate_func=late(.62, .9)),
                  run_time=1.35)
        t1 = self.renderer.time
        cur.add_updater(lambda m: m.set_stroke(opacity=1. if (self.renderer.time - t1) % .9 < .5 else 0.))
        self.at("and fixed", .1)
        lk = lock(.42, C.text).move_to(nz).set_z_index(9)
        veil = Square(1.15, stroke_width=0, fill_color=C.bg, fill_opacity=.45).move_to(nz)
        self.play(FadeIn(veil), FadeIn(lk, shift=.2 * DOWN), run_time=Time.FAST)

        # only the vector changes: the image follows
        self.at("so the image", .1)
        for k, name in enumerate(("flamingo", "chicken", "orchid")):
            new = tile(f"things_{name}_plain", self.isz, self.ipos, PLAIN)
            z2 = column(PLAIN, -1.15, y, seed=21 + k)
            self.play(Pass(gen, wire, img, new, f"things_{name}_plain"), FadeIn(z2.img, rate_func=late(0, .2)), run_time=1.2)
            self.remove(z2.img); z.img.pixel_array = z2.img.pixel_array
            img = new
        self.img = img
        self.names = (n_enc, n_gen, ip)
        self.side = Group(nz, nb, a_n, ln, one, prompt, cur, lp, a_p, lk, veil)

    def empty_prompt(self, c, y):
        """A prompt with nothing in it: two quotes and a cursor that blinks."""
        q = VGroup(text("``", Size.SECTION, C.muted), text("''", Size.SECTION, C.muted)).arrange(RIGHT, buff=.75).move_to(c + .12 * UP)
        cur = Line(c + .2 * DOWN, c + .34 * UP, color=C.text, stroke_width=3)
        return q, cur, label("prompt").move_to(c + .62 * DOWN), arrow(c + .55 * UP, P(c[0], y - 1.72), C.muted)

    # ------------------------------------------------------------------ 5. retrieval is not generation: 32 images, then 14
    def interface_problem(self):
        y = self.Y
        for m in self.side:
            m.clear_updaters()
        self.at("This setup", -.1)
        self.play(FadeOut(self.side), run_time=Time.FAST)
        # the vector itself shows where the problem is: light runs through its cells, twice
        z = self.z
        px0 = z.img.pixel_array.copy()
        cells = np.linspace(0, 1, px0.shape[0])

        def sweep(m, a):
            pos = (2 * a) % 1.0 * 1.5 - .25
            gl_ = np.exp(-.5 * ((cells - pos) / .11) ** 2)[:, None, None] * np.sin(PI * a) ** .4
            q = px0.copy().astype(float)
            q[..., :3] = q[..., :3] * (1 - gl_) + 255 * gl_
            z.img.pixel_array = q.astype("u1")
        self.at("interface problem", -.3)
        self.play(UpdateFromAlphaFunc(z.img, sweep, rate_func=linear), run_time=1.05)
        z.img.pixel_array = px0

        # what the encoder learns: compare the vector with those of the photos, sort, read the first one
        self.home = z.get_center().copy()
        pipe = self.pipe = Group(self.enc, self.fan, self.gen, self.wire, self.img, *self.names)
        self.at("Standard encoders", -.55)
        Xr = lambda i: -4.75 + 1.9 * i
        yt, sz = .75, 1.28
        pics = ["orchid", "bullet", "flamingo", "aircraft_carrier", "jelly_beans", "chicken"]
        sim = dict(flamingo=.95, jelly_beans=.66, orchid=.5, chicken=.36, aircraft_carrier=.2, bullet=.1)
        cols = {}
        for i, p_ in enumerate(pics):
            v = column(C.image, Xr(i) - .83, yt - .02, .62, seed=60 + i, rows=10)
            cols[p_] = Group(v, tile(f"things_{p_}_seen", sz, P(Xr(i) + .12, yt), C.line, 2))
        dots = text(r"\dots", Size.BODY, C.muted).move_to(P(Xr(6) - .55, yt))
        dots200 = label("200").move_to(P(Xr(6) - .55, yt - .95))
        zt = P(-.1, 2.85)
        self.play(FadeOut(pipe), z.animate.scale(.72).move_to(zt), LaggedStart(*[FadeIn(cols[q], shift=.2 * UP) for q in pics], lag_ratio=.08, rate_func=late(.3)),
                  FadeIn(dots, rate_func=late(.6)), run_time=.8)
        seen = tile("things_flamingo_seen", 1.28, zt + 2.3 * LEFT, TRUE, 5)
        a_s = arrow(zt + 1.55 * LEFT, zt + .4 * LEFT, C.eeg)
        l_s = label("seen", C.text).next_to(seen, LEFT, buff=.2)
        wl = {q: ValueTracker(0) for q in pics}

        def links():
            g_ = VGroup()
            a0 = z.faces.get_bottom() + .05 * DOWN
            for q in pics:
                u = wl[q].get_value()
                if u > 0:
                    b0 = cols[q][0].faces.get_top() + .06 * UP
                    g_.add(Line(a0, a0 + (b0 - a0) * u, stroke_color=C.text, stroke_width=1 + 6 * sim[q], stroke_opacity=.15 + .85 * sim[q]))
            return g_
        rays = always_redraw(links)
        self.add(rays)
        self.play(FadeIn(seen), FadeIn(l_s), GrowArrow(a_s), LaggedStart(*[wl[q].animate.set_value(1) for q in pics], lag_ratio=.15), run_time=.85)
        rank = VGroup(*[label(str(i + 1), C.text).move_to(P(Xr(i) + .12, yt - .95)) for i in range(6)])

        def sort(order, rt):
            return [cols[q].animate(path_arc=.5).shift((Xr(order.index(q)) - Xr(now.index(q))) * RIGHT) for q in pics if order.index(q) != now.index(q)]
        now = list(pics)
        best = ["flamingo", "jelly_beans", "orchid", "chicken", "aircraft_carrier", "bullet"]
        self.play(*sort(best, 1), run_time=1.0)
        now = best
        frame = Square(sz + .14, stroke_color=TRUE, stroke_width=7).move_to(P(Xr(0) + .12, yt))
        br = VMobject(stroke_color=C.text, stroke_width=3).set_points_as_corners([P(Xr(0) - .55, yt - 1.12), P(Xr(0) - .55, yt - 1.2), P(Xr(0) + .79, yt - 1.2), P(Xr(0) + .79, yt - 1.12)])
        t1 = text("top-1", Size.CAPTION, C.text).move_to(P(Xr(0) - .12, yt - 1.5))
        ok = CheckMark(.36).next_to(t1, RIGHT, buff=.15)
        self.play(LaggedStart(*[FadeIn(q, shift=.1 * DOWN) for q in (*rank, dots200)], lag_ratio=.1), Create(br), FadeIn(t1), run_time=.45)
        self.play(Create(frame), FadeIn(ok, scale=.5), run_time=.4)

        # the 200 test images: those whose photo comes first light up
        wl_, wr, yw, ww = -2.28, 2.28, -2.52, 4.3
        rng = np.random.default_rng(12)
        order = rng.permutation(200)
        found, kept = order[:32], order[:14]                  # 16.1 % and 7.2 % of 200 images
        W = Wall(10, 20, ww, P(wl_, yw))
        dark = np.zeros(200)
        W.show(np.zeros(200), dark)
        base = W

        class Appear(Wave):
            def interpolate_mobject(s, alpha):
                a = np.clip((alpha - s.d) / (1 - s.sp), 0, 1)
                base.show(a, dark)
        self.at("Ours get", -.45)
        self.play(Appear(W), run_time=.5)
        lit = ValueTracker(0)

        def light(ks, p):
            """The first p images of ks are lit, one after the other."""
            v = np.zeros(200)
            v[ks] = np.clip(p - np.arange(len(ks)), 0, 1)
            return v
        W.add_updater(lambda m: W.show(np.ones(200), light(found, lit.get_value())))
        boxes = lambda wall, ks, p: VGroup(*[Square(wall.side + .035, stroke_color=PLAIN, stroke_width=3,
                                                    stroke_opacity=float(np.clip(p - i, 0, 1))).move_to(wall.pos(k)) for i, k in enumerate(ks)])
        fr = always_redraw(lambda: boxes(W, found, lit.get_value()))
        big = lambda v, x: text(f"{v:.1f}\\%", Size.SECTION, C.text).move_to(P(x, yw + .3))
        pct = always_redraw(lambda: big(16.1 * lit.get_value() / 32, -5.75))
        sp1 = label("normalised space", PLAIN).move_to(P(-5.75, yw - .3))
        # the photo found first goes to its place among the 200
        go1 = tile("things_flamingo_seen", sz, P(Xr(0) + .12, yt), TRUE, 5)
        self.add(go1)
        self.play(go1.animate.scale(W.side / sz).move_to(W.pos(found[0])), run_time=.45)
        self.remove(go1)
        self.add(fr, pct)
        self.play(lit.animate.set_value(32), FadeIn(sp1, rate_func=late(0, .4)), run_time=1.5, rate_func=Ease.ENTER)
        W.clear_updaters(); fr.clear_updaters(); pct.clear_updaters()

        # the same images in the space that the generator reads: 18 of them fall
        self.at("but drop", -.45)
        W2 = Wall(10, 20, ww, P(wl_, yw))
        l2 = np.zeros(200); l2[kept] = 1
        l0 = np.zeros(200); l0[found] = 1
        W2.show(np.ones(200), l0)
        f_keep = boxes(W2, kept, 99)
        fall = [k for k in found if k not in set(kept)]
        movers = Group(*[Group(W2.tile(k), Square(W2.side + .035, stroke_color=PLAIN, stroke_width=3).move_to(W2.pos(k))) for k in fall])
        self.add(W2, f_keep)
        sp2 = label("raw CLIP space", C.text).move_to(P(5.75, yw - .3))
        self.add(movers)
        # in that space the order changes: the photo really seen is third
        raw = ["bullet", "aircraft_carrier", "flamingo", "jelly_beans", "chicken", "orchid"]
        new = dict(bullet=.95, aircraft_carrier=.8, flamingo=.62, jelly_beans=.5, chicken=.36, orchid=.22)
        s0, tr = dict(sim), ValueTracker(0)

        def mixsim(m):
            for q in pics:
                sim[q] = (1 - tr.get_value()) * s0[q] + tr.get_value() * new[q]
        tr.add_updater(mixsim); self.add(tr)
        no = CrossMark(.36).move_to(ok)
        mv = sort(raw, 1)
        self.play(*[m.animate.shift((wr - wl_) * RIGHT) for m in (W2, f_keep, movers)], FadeIn(sp2, rate_func=late(.6)),
                  *mv, frame.animate(path_arc=.5).shift((Xr(2) - Xr(0)) * RIGHT), tr.animate.set_value(1),
                  FadeOut(ok, rate_func=late(0, .3)), FadeIn(no, rate_func=late(.7), scale=.5), run_time=1.0, rate_func=Ease.MOVE)
        W2.c = P(wr, yw)
        W2.show(np.ones(200), l2)
        down = ValueTracker(0)
        pct2 = always_redraw(lambda: big(16.1 - 8.9 * float(np.clip(down.get_value(), 0, 1)), 5.75))
        self.add(pct2)
        rng = np.random.default_rng(1)
        st = [(m, m.get_center().copy(), rng.uniform(0, .45), rng.uniform(-.5, .5), rng.uniform(-2, 2)) for m in movers]

        def drop(i):
            m, p0, d, vx, w = st[i]
            last = [0.]

            def f(mob, a):
                u = max(0., a * 1.5 - d)
                mob.move_to(p0 + P(vx * u, .35 * u - 3.6 * u * u))
                mob.rotate(w * (u - last[0])); last[0] = u
                o = float(np.clip(1.6 - 1.7 * u, 0, 1))
                mob[0].set_opacity(o); mob[1].set_stroke(opacity=o)
            return UpdateFromAlphaFunc(m, f, rate_func=linear)
        self.play(*[drop(i) for i in range(len(st))], down.animate(rate_func=late(.05, .75)).set_value(1), run_time=1.45)
        self.remove(movers, *[m for m in movers])
        pct2.clear_updaters()
        rays.clear_updaters(); tr.clear_updaters()
        self.low = Group(W, W2, fr, f_keep, pct, pct2, sp1, sp2, rays, *cols.values(), dots, dots200, rank, seen, a_s, l_s, frame, br, t1, no)

    # ------------------------------------------------------------------ 6. a small network between two frozen models
    def small_network(self):
        y, enc, gen, z = self.Y, self.enc, self.gen, self.z
        n_enc, n_gen, ip = self.names
        self.at("Instead of", -1.2)
        self.play(FadeOut(self.low), z.animate.scale(1 / .72).move_to(self.home), FadeIn(self.pipe, rate_func=late(.3)), run_time=.6)
        # not a bigger encoder, not a new generator
        self.at("a bigger", -.45)
        self.play(enc.animate(rate_func=there_and_back_with_pause).scale(1.12, about_point=P(-4.2, y)),
                  self.fan.animate(rate_func=there_and_back_with_pause).set_stroke(opacity=0), run_time=1.15)
        x1 = CrossMark(.5).move_to(P(-4.2, y - 1.6)).set_z_index(20)
        self.play(FadeIn(x1, scale=.5), run_time=.25)
        self.at("fine-tuning", -.05)
        self.play(gen.animate(rate_func=there_and_back_with_pause).scale(1.1, about_point=P(2.6, y)), run_time=.85)
        x2 = CrossMark(.5).move_to(P(2.7, y - 2.05)).set_z_index(20)
        self.play(FadeIn(x2, scale=.5), run_time=.25)

        # the two models step aside, the space between them opens: a photo, its true vector (white), the one from EEG (blue)
        self.at("we work", -.15)
        sp = Space3D(self, P(0, -2.1), 1.12, yaw=-14, spin=2.4)
        pos = dict(flamingo=((-3.9, -.4, 2.0), (-1.05, -.1, 2.7)), jelly_beans=((-2.5, -3.1, .9), (.3, -1.2, 2.7)), orchid=((3.9, .5, 2.3), (1.5, .3, 2.6)))
        side = dict(flamingo=((-.75, .30), (-.55, .62)), jelly_beans=((-.78, -.05), (.0, .72)), orchid=((.80, .25), (.45, .66)))
        for n_, (a, b) in pos.items():
            sp.arrow(n_, a, TRUE); sp.arrow(n_ + "_eeg", b, PLAIN)
            sp.v[n_ + "_eeg"].to = np.array(b) + .62 * (np.array(a) - b)
            sp.v[n_ + "_eeg"].c2 = ManimColor(MLP)
            sp.picture(n_, f"things_{n_}_seen", 1.25, TRUE, side[n_][0])
            sp.picture(n_ + "_eeg", f"things_{n_}_plain", 1.0, PLAIN, side[n_][1], f"things_{n_}_mlp", MLP)
            sp.link(n_ + "_eeg", n_)
        title = text("CLIP latent space", Size.SECTION, C.text).move_to(P(0, 3.4))
        self.add(sp)
        self.play(FadeOut(VGroup(x1, x2), rate_func=late(0, .3)), FadeOut(Group(enc, self.fan, n_enc), shift=3 * LEFT, rate_func=late(0, .7)),
                  FadeOut(Group(gen, self.img, n_gen, self.wire, ip), shift=3 * RIGHT, rate_func=late(0, .7)), FadeOut(z, scale=.3, shift=P(1.1, -3.2)),
                  sp.floor.animate(rate_func=late(.2)).set_value(1), FadeIn(title, rate_func=late(.4)), run_time=1.15)
        A = lambda m: [sp.v[n_ + m].grow for n_ in pos]
        self.play(LaggedStart(*[t_.animate.set_value(1) for t_ in A("")], lag_ratio=.25), run_time=1.0)
        self.play(LaggedStart(*[t_.animate.set_value(1) for t_ in A("_eeg")], lag_ratio=.25), run_time=1.0)
        self.at("Inspired by", .6)
        self.play(LaggedStart(*[k.show.animate.set_value(1) for k in sp.links], lag_ratio=.25), run_time=.9)

        # both models come back, frozen, above the space
        s, ny = .64, 2.2
        xe, xz, xv, xg = -6.8, -3.2, 1.65, 2.6
        z1 = column(PLAIN, xz, ny, .85, vals=None, seed=23)
        ipos, isz = P(6.25, ny), 1.22
        e2, g2 = enc.at(xe, ny, s), GeneratorNet(xg, ny, s, "things_orchid_plain", PLAIN)
        fan2 = e2.fan(z1)
        img = tile("things_orchid_plain", isz, ipos, PLAIN)
        n_enc = label("encoder", C.cnn, Size.CAPTION).move_to(P(-5.2, ny + 1.2))
        n_gen = VGroup(label("SDXL-Turbo", C.text, Size.CAPTION), frozen_tag()).arrange(RIGHT, buff=.25).move_to(P(4.05, ny - 1.1))
        f1 = frozen_tag().move_to(P(-5.2, ny - 1.1))
        self.at("we keep", -.3)
        self.play(FadeOut(title, rate_func=late(0, .4)), sp.cy.animate.set_value(-3.0), sp.cs.animate.set_value(.68),
                  FadeIn(Group(fan2, e2, z1, n_enc), shift=2 * RIGHT, rate_func=late(.2)), FadeIn(Group(g2, img, n_gen[0]), shift=2 * LEFT, rate_func=late(.2)), run_time=1.0)
        self.at("both models")
        self.play(FadeIn(f1, scale=1.6), FadeIn(n_gen[1], scale=1.6), run_time=.45)

        # the small network: built, trained, then used
        mlp = MLPNet(-1.95, 1.05, ny, 2.2)
        n_mlp = label("MLP", MLP, Size.CAPTION).move_to(P(-.45, ny + 1.45))
        w_in = mlp.wires(z1, "in")
        self.at("train a", -.95)
        self.play(*mlp.build(), Create(w_in, lag_ratio=.05), FadeIn(n_mlp, rate_func=late(.5)), run_time=1.0)
        self.remove(*mlp.get_family()); self.add(mlp)
        mlp.live()
        self.play(mlp.train.animate(rate_func=linear).set_value(4.5), mlp.learn.animate(rate_func=late(0, .3)).set_value(1), run_time=.7)
        self.at("shift each", -.15)
        v1 = column(MLP, xv, ny, .85, seed=31)
        w_out = mlp.wires(v1, "out")
        self.play(mlp.clock.animate(rate_func=linear).set_value(1.1), Create(w_out, lag_ratio=.05, rate_func=late(.55, .9)),
                  FadeIn(v1.shell, rate_func=late(.6, .85)), FadeIn(v1.img, rate_func=late(.75)),
                  *[sp.v[n_ + "_eeg"].go.animate(rate_func=late(.2, .95)).set_value(1) for n_ in pos], run_time=1.05)
        self.remove(v1.shell, v1.img); self.add(v1)
        w2 = g2.wire(v1.top(.5, .5), MLP)
        new = tile("things_orchid_mlp", isz, ipos, MLP)
        self.at("before generation", -.05)
        self.play(Create(w2[0]), Create(w2[1], lag_ratio=0, rate_func=late(.35)), FadeIn(w2.heads, rate_func=late(.6)), run_time=.35)
        self.play(Pass(g2, w2, img, new, "things_orchid_mlp", C.text), run_time=.9)
        # the true vectors of the test images are never used: they close
        self.at("no test", -.25)
        seen_ = [im for im in sp.pics if not im.name.endswith("_eeg")]
        locks = VGroup(*[lock(.46, C.text).set_z_index(20) for _ in seen_])
        for lk, im in zip(locks, seen_):
            lk.add_updater(lambda m, i=im: m.move_to(i[0].get_center()))
            lk.update()
        self.play(*[sp.v[n_].light.animate.set_value(.38) for n_ in pos], *[k.show.animate.set_value(0) for k in sp.links], FadeIn(locks), run_time=.6)
