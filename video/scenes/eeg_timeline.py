"""The second of EEG that we use: what is on the screen, and which areas respond.

The EEG and the activity of the areas are illustrations; timings from the Alljoined-1 paper.

    manim -qh scenes/eeg_timeline.py EEGTimeline
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from manim import *  # noqa: E402,F403

from style import *  # noqa: E402,F403
from style.brain import Brain  # noqa: E402

rgb = lambda c: np.array(ManimColor(c).to_rgb())
late = lambda a, b=1.: squish_rate_func(smooth, a, b)



# ======================================================================= EEG timeline
# schematic activity of each lobe along the second (illustration, timings from the Alljoined paper)
T_ = [0, .05, .13, .2, .28, .45, .52, .6, .68, .8, .9, 1.]
ACT = {"occipital": [0, 0, .6, .85, 1., .5, .28, .15, .2, .75, 1., .8], "temporal": [0, 0, 0, .55, .95, .88, .5, .3, .25, .4, .8, .75],
       "parietal": [0, 0, 0, .4, .8, .72, .4, .25, .2, .25, .55, .5]}
activity = lambda t: {k: float(np.interp(t, T_, v)) for k, v in ACT.items()}
mixv = lambda a, b, f: np.asarray(a, float) * (1 - f) + np.asarray(b, float) * f


class EEGTimeline(VideoScene):
    """The whole second first, then one period at a time: its card opens to the full frame and closes again."""

    STILL = None            # number of a period: stop in the middle of it (board of the charter)
    HOLD = Time.PERIOD      # seconds spent on each open period: raise it to leave time for the voice
    # (start, end, title, short text, photo, long text, brain angle)
    PHASES = [
        (0, .15, r"0--150 ms", "the image arrives", "zebra",
         ["The photo has just appeared.", "It takes 50 to 120 ms to reach", "the visual cortex, at the back."], -14),
        (.15, .3, r"150--300 ms", "the response peaks", "zebra",
         ["Activity rises after 150 ms.", "It is strongest between", "250 and 300 ms."], -42),
        (.3, .6, r"300--600 ms", "still active", None,
         ["The screen is black,", "but activity stays high until", "about 500 ms, then drops."], -50),
        (.6, 1., r"600 ms--1 s", "next photo", "pizza",
         ["The next photo appears at", "600 to 650 ms: its response", "is mixed in our window."], -34)]
    X0, X1 = -5.95, 6.35

    def X(self, t): return self.X0 + (self.X1 - self.X0) * t

    # ---- geometry: f = 0 in the timeline, f = 1 opened to the full frame
    def card(self, k, f):
        """Rectangle (left, right, bottom, top) of the card."""
        w, gap = 2.86, .287
        l = self.X0 + k * (w + gap)
        return mixv((l, l + w, .98, 3.72), (-6.5, 6.5, -3.72, 3.72), f)

    def seg(self, k, f):
        """Rectangle of the part of the signal of this period."""
        a, b = self.PHASES[k][:2]
        return mixv((self.X(a) + .03, self.X(b) - .03, -2.02, .06), (-5.75, 5.75, -3.1, -.75), f)

    def construct(self):
        data = simulate_eeg()[[30, 38, 43, 47, 52]]
        fine = np.linspace(0, 1, 721)
        sig = np.clip(np.stack([np.interp(fine * 119, np.arange(120), ch) for ch in data]), -9, 9)
        now, clock = ValueTracker(0), ValueTracker(0).add_updater(lambda m, dt: m.increment_value(dt))
        foc = [ValueTracker(0) for _ in self.PHASES]
        self.add(clock)
        F = lambda: max(x.get_value() for x in foc)
        who = lambda: int(np.argmax([x.get_value() for x in foc]))
        seen = lambda k: float(np.clip((now.get_value() - self.PHASES[k][0]) / .05 + .0, 0, 1)) if k else float(np.clip(now.get_value() / .03, 0, 1))
        bright = lambda k: seen(k) * (1 if F() < 1e-3 or who() == k else max(0, 1 - 6 * F()))  # the others leave while one opens
        scan = [ValueTracker(1) for _ in self.PHASES]   # position of the cursor inside an open period

        # ---- soft panels: card, ribbon and part of the signal are one single shape
        def panel(k):
            f, o = foc[k].get_value(), bright(k)
            l, r, b0, t = self.card(k, f); _, _, b1, _ = self.card(k, 0)
            a0, a1 = self.PHASES[k][:2]
            sl, sr, sb, st = mixv((self.X(a0) + .03, self.X(a1) - .03, -2.02, .06), (-6.5, 6.5, -3.72, -.55), f); b = b1 * (1 - f) - .4 * f
            n_ = now.get_value()
            w = max(smooth(min(1, 3 * f)), float(np.clip((n_ - a0) / .03 + .5, 0, 1) * np.clip((a1 - n_) / .03 + .5, 0, 1)) * self.lit.get_value())
            base_col = interpolate_color(ManimColor(C.surface), ManimColor(mix(C.eeg, .17)), w)
            edge = interpolate_color(ManimColor(mix(C.eeg, .20)), ManimColor(mix(C.eeg, .62)), w)
            q = .16
            m = VMobject(fill_color=base_col, fill_opacity=o, stroke_color=edge, stroke_width=1.6, stroke_opacity=o)
            pts = [P(l + q, t)]; m.start_new_path(pts[0]); m.add_line_to(P(r - q, t))
            arc = lambda c, e: m.add_quadratic_bezier_curve_to(c, e)
            arc(P(r, t), P(r, t - q))
            if True:
                m.add_line_to(P(r, b)); h = (b - st)
                m.add_cubic_bezier_curve_to(P(r, b - .62 * h), P(sr, st + .62 * h), P(sr, st))
                m.add_line_to(P(sr, sb + .1)); arc(P(sr, sb), P(sr - .1, sb)); m.add_line_to(P(sl + .1, sb))
                arc(P(sl, sb), P(sl, sb + .1)); m.add_line_to(P(sl, st))
                m.add_cubic_bezier_curve_to(P(sl, st + .62 * h), P(l, b - .62 * h), P(l, b))
            m.add_line_to(P(l, t - q)); arc(P(l, t), P(l + q, t))
            return m.set_z_index(3 if f > 0 else 0)
        self.lit = ValueTracker(1)
        for k in range(4):
            self.add(always_redraw(lambda k=k: panel(k)))

        # ---- signal, drawn up to the cursor
        def traces():
            g = VGroup()
            for k, (a, b, *_) in enumerate(self.PHASES):
                f = foc[k].get_value(); o = 1 if f > 0 else max(0, 1 - 6 * F())
                end = min(b, now.get_value())
                cur = a + (b - a) * scan[k].get_value()
                if end <= a + .003 or o <= 0: continue
                l, r, y0, y1 = self.seg(k, f)
                if f == 0: l, r = self.X(a), self.X(b)
                i = (fine >= a - 1e-9) & (fine <= end + 1e-9); x = l + (r - l) * (fine[i] - a) / (b - a); st = (y1 - y0) / 5
                for j in range(5):
                    y = y1 - st * (j + .5) + (.24 + .1 * f) * st * sig[j, i]; q = np.stack([x, y, 0 * x], 1)
                    g.add(VMobject(stroke_color=C.eeg, stroke_width=2.6 + 1.4 * f, stroke_opacity=o * (1 - .7 * f)).set_points_as_corners(q))
                    n = int((fine[i] <= cur + 1e-9).sum())   # what the cursor has passed is bright
                    if f > 0 and n > 1:
                        g.add(VMobject(stroke_color=C.eeg, stroke_width=4, stroke_opacity=f).set_points_as_corners(q[:n]))
                if f > 0 and scan[k].get_value() < 1:
                    xc = l + (r - l) * scan[k].get_value()
                    g.add(Line(P(xc, y0), P(xc, y1), color=C.text, stroke_width=2).set_stroke(opacity=f))
            if F() == 0 and 0 < now.get_value() < 1:
                g.add(Line(P(self.X(now.get_value()), -2.02), P(self.X(now.get_value()), .06), color=C.text, stroke_width=2))
            return g.set_z_index(5)
        self.add(always_redraw(traces))

        ghost = VGroup()   # the whole signal, faint until the cursor has passed
        for j in range(5):
            y = .06 - 2.08 / 5 * (j + .5) + .24 * 2.08 / 5 * sig[j]
            ghost.add(VMobject(stroke_color=C.eeg, stroke_width=2.6).set_points_as_corners(np.stack([self.X(fine), y, 0 * y], 1)))
        ghost.add_updater(lambda m: m.set_stroke(opacity=.3 * self.on.get_value() * (now.get_value() < 1))).set_z_index(4)
        self.on = ValueTracker(0)
        self.add(ghost)

        # ---- texts, photos and brains of the cards
        H_ = config.pixel_height / config.frame_height
        cols = {k: rgb(c) for k, c in LOBES.items()}
        small, large = Brain(int(1.42 * H_), cols), Brain(int(3.5 * H_), cols)

        def put(m, h0, h1, p0, p1, k, op=True):
            """Move a text between its place in the card and its place in the open view."""
            def go(m):
                f = foc[k].get_value()
                m.set_height(h0 * (1 - f) + h1 * f).move_to(P(*mixv(p0, p1, f)))
                m.set_opacity(bright(k))
            return m.add_updater(go).set_z_index(6)
        for k, (a, b, title, short, pic, long, yaw) in enumerate(self.PHASES):
            l, r, *_ = self.card(k, 0); cx = (l + r) / 2
            t1 = text(title, Size.CAPTION, bold=True)
            self.add(put(t1, t1.height, t1.height * 1.5, (cx, 3.36), (-5.95 + t1.width * .75, 3.12), k))
            t2 = text(short, Size.LABEL, C.muted)
            baseline(t2.move_to(P(cx, 2.9)), 2.83); y2 = t2.get_center()[1]
            t2.add_updater(lambda m, k=k: m.set_opacity(bright(k) * max(0, 1 - 4 * foc[k].get_value()))).set_z_index(6)
            self.add(t2)
            # photo, or the black screen
            if pic:
                ph = Photo(pic, 1.0)
            else:
                z = np.zeros((480, 480, 3), "u1"); z[236:244, 205:275] = 242; z[205:275, 236:244] = 242
                for s in (slice(0, 5), slice(-5, None)): z[s] = 89; z[:, s] = 89
                ph = ImageMobject(z); ph.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])

            def photo_go(m, k=k, cx=cx):
                f = foc[k].get_value(); h = (1.06 * (1 - f) + 2.5 * f) / 2; c = mixv((cx - .74, 1.87), (-4.7, 1.25), f)
                m.points = np.array([P(c[0] - h, c[1] + h), P(c[0] + h, c[1] + h), P(c[0] - h, c[1] - h), P(c[0] + h, c[1] - h)])
                m.set_opacity(bright(k))
            self.add(ph.add_updater(photo_go).set_z_index(6))
            rep = {0: .145, 1: .28, 2: .42, 3: .9}[k]

            def brain_go(m, k=k, cx=cx, a=a, b=b, yaw=yaw, rep=rep):
                f, o = foc[k].get_value(), bright(k)
                if o <= 0:
                    m.pixel_array = np.zeros((8, 8, 4), "u1"); return
                s = 1.42 * (1 - f) + 3.5 * f
                t = min(now.get_value(), rep)
                if f > 0: t = rep * (1 - f) + f * (a + (b - a) * scan[k].get_value())
                px = (large if f > .02 else small).render(activity(t), yaw + 9 * np.sin(.55 * clock.get_value() + yaw), 12, 1.08)
                px[..., 3] = (px[..., 3] * o).astype("u1"); m.pixel_array = px
                c = mixv((cx + .64, 1.87), (-1.2, 1.25), f); h = s / 2
                m.points = np.array([P(c[0] - h, c[1] + h), P(c[0] + h, c[1] + h), P(c[0] - h, c[1] - h), P(c[0] + h, c[1] - h)])
            self.add(ImageMobject(np.zeros((8, 8, 4), "u1")).add_updater(brain_go).set_z_index(6))
            # explanation and time marks, only in the open view
            lg = VGroup(*[baseline(text(s, Size.CAPTION, C.text).move_to(P(1.0, 0), LEFT), 1.62 - .5 * i, int(s[0] == "p")) for i, s in enumerate(long)])
            ms = lambda t: "0 ms" if t == 0 else "1 s" if t == 1 else f"{t * 1000:.0f} ms"
            lg.add(baseline(text(ms(a), Size.LABEL, C.muted).move_to(P(-5.75, 0), LEFT), -3.48), baseline(text(ms(b), Size.LABEL, C.muted).move_to(P(5.75, 0), RIGHT), -3.48))
            sm = baseline(text("EEG (simulated), 5 electrodes", Size.LABEL, C.muted).move_to(P(0, 0)), -3.48)
            lg.add(sm)
            for i, (n, c_) in enumerate(LOBES.items()):
                w_ = baseline(text(n, Size.LABEL, C.text).move_to(P(1.28 + 1.75 * i, 0), LEFT), 0.0, int(n[0] == "p"))
                lg.add(Dot(P(1.09 + 1.75 * i, .08), radius=.085, color=c_), w_)
            lg.add_updater(lambda m, k=k: m.set_opacity(max(0, 4 * foc[k].get_value() - 3))).set_z_index(6)
            self.add(lg)

        # ---- axis, what is on the screen, colours of the lobes
        under = VGroup()
        for t in np.arange(0, 1.01, .2):
            under.add(Line(P(self.X(t), -2.1), P(self.X(t), -2.17), color=C.muted, stroke_width=1.5),
                      baseline(text("0" if t == 0 else f"{t * 1000:.0f} ms" if t < .99 else "1 s", Size.LABEL, C.muted).move_to(P(self.X(t), 0)), -2.46))
        for a, b, label, col, dash in ((0, .3, "photo on screen", C.image, 0), (.3, .6, "black screen", C.frozen, 0), (.6, .65, "", C.image, 1), (.65, 1, "next photo", C.image, 0)):
            u, v = self.X(a) + .05, self.X(b) - .05; ln = Line(P(u, -2.78), P(v, -2.78), color=col, stroke_width=3)
            under.add(DashedVMobject(ln, 6) if dash else ln)
            if label: under.add(baseline(text(label, Size.LABEL, C.text).move_to(P((u + v) / 2, 0)), -3.12, int(label[0] == "p")))
        eeg = text("EEG (simulated)", Size.LABEL, C.muted).rotate(PI / 2).move_to(P(-6.5, -.98))
        under.add(eeg)
        under.add_updater(lambda m: m.set_opacity(max(0, 1 - 6 * F()) * self.on.get_value()))
        key = VGroup(text("active areas (illustration):", Size.LABEL, C.muted),
                     *[VGroup(Dot(radius=.085, color=c), text(k, Size.LABEL, C.text)).arrange(RIGHT, buff=.14) for k, c in LOBES.items()]).arrange(RIGHT, buff=.5)
        key.move_to(P((self.X0 + self.X1) / 2, -3.63))
        baseline(key[0], -3.7)
        for g, n in zip(key[1:], LOBES): baseline(g[1], -3.7, int(n[0] == "p")); g[0].set_y(-3.62)
        key.add_updater(lambda m: m.set_opacity(max(0, 1 - 6 * F()) * self.on.get_value()))
        self.add(under, key)

        # ---- 1. the whole second, at constant speed
        intro = VGroup(text("EEG: the brain's electrical activity, measured on the scalp", Size.CAPTION, C.text),
                       text("One line is one electrode. We keep one second, starting when the photo appears.", Size.LABEL, C.muted)).arrange(DOWN, buff=.25)
        intro.move_to(P((self.X0 + self.X1) / 2, 2.3)).set_z_index(8)
        self.play(self.on.animate.set_value(1), FadeIn(intro), run_time=.6)
        self.wait(3)
        self.play(FadeOut(intro), run_time=.5)
        self.play(now.animate(rate_func=linear).set_value(1), run_time=6)
        self.play(self.lit.animate.set_value(0), run_time=.5)
        self.wait(.6)
        # ---- 2. each period in turn
        for k in range(4):
            scan[k].set_value(0)
            self.play(foc[k].animate.set_value(1), run_time=1)
            if k == self.STILL:
                self.play(scan[k].animate.set_value(.5), run_time=1)
                return
            self.play(scan[k].animate(rate_func=linear).set_value(1), run_time=self.HOLD)
            self.wait(.6)
            self.play(foc[k].animate.set_value(0), run_time=.9)
            self.wait(.35)
        self.wait(1.5)
