"""Block 6 (Julien): snapping against the MLP, the learned baselines, and what drives the MLP.

Rebuilt on 20 Dec (Adam): no bar charts and no word pills. The scores are counted where they are measured:
  * DINOv2 2-way: the 200-cell tally of block 5 (chance, plain, snapping, MLP);
  * metric by metric: the frozen network of block 5, each name in the colour of the method that wins there;
  * CLIP 2-way: in CLIP space, each method is an arrow and its score rides at its tip;
  * pairs / size / loss: drawn (a pile of pairs, a network, the loss), then the curve is traced by a moving point.

Numbers: report Table 1 and Sec. 4.3-4.4 (THINGS-EEG2): snapping, ridge regression, diffusion prior, pairs, width,
loss; per-step pair values from E16-crossfit-mlp.md. The photos around the predicted vector stand for training images;
their places are an illustration, the average of the 20 nearest ones is computed on them (it shows what "averaging 20
images" does to details). Where the arrows stand is an illustration; the numbers at their tips are the report's.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from viz import *  # noqa: E402,F403
from viz import Space, Tally, Ladder, MetricChart, method_key, number, tip_value, unit  # noqa: E402
from elastic import Elastic  # noqa: E402


class B6Baselines(Elastic, Sync):
    BLOCK = "06_baselines_scaling_julien"

    def construct(self):
        self.snapping()
        self.versus()
        self.opposite()
        self.learned()
        self.pairs()
        self.images()
        self.width_and_loss()
        self.finish()

    def clear_all(self, run=Time.FAST):
        """Everything goes but the colour key."""
        key = getattr(self, "key", None)
        out = [m for m in self.mobjects if m is not key]
        self.play(FadeOut(Group(*out)), run_time=run)
        self.remove(*out)

    # ------------------------------------------------------------------ snapping: the mean of the 20 nearest training vectors
    def cloud(self, center, n=110, r=(2.9, 2.1), size=.34, seed=11):
        rng = np.random.default_rng(seed)
        src = photos("things")
        pts, thumbs = [], Group()
        while len(pts) < n:
            p = rng.uniform(-1, 1, 2)
            if np.hypot(*p) > 1 or any(np.hypot(*(p - q)) < .1 for q in pts):
                continue
            pts.append(p)
        arrs = []
        for k, p in enumerate(pts):
            im = src[k % len(src)]
            w, h = im.size
            q = int(min(w, h) * rng.uniform(.45, 1.))
            x, y = rng.integers(0, w - q + 1), rng.integers(0, h - q + 1)
            a = np.asarray(im.crop((x, y, x + q, y + q)).resize((48, 48), PImage.LANCZOS))
            arrs.append(a)
            m = ImageMobject(a)
            m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
            m.scale_to_fit_height(size).move_to(center + P(p[0] * r[0], p[1] * r[1]))
            thumbs.add(m)
        return thumbs, arrs

    def snapping(self):
        c = P(-3.3, -.4)
        thumbs, arrs = self.cloud(c)
        frames = VGroup(*[Square(t.height + .03, stroke_color=SNAP, stroke_width=1.6).move_to(t) for t in thumbs])
        self.play(LaggedStart(*[FadeIn(Group(t, f), scale=.6) for t, f in zip(thumbs, frames)], lag_ratio=.015), run_time=2.4)
        tl = label("training images", SNAP, Size.CAPTION).move_to(c + P(0, 2.55))
        self.at("snapping", -.3)
        self.play(FadeIn(tl), run_time=.5)
        # a vector predicted from EEG, and its 20 nearest training vectors
        p = c + P(.55, .3)
        dot = marker(p, PLAIN, r=.15).set_z_index(10)
        d = np.array([np.linalg.norm(t.get_center() - p) for t in thumbs])
        near = np.argsort(d)[:20]
        self.at("With no", -.2)
        self.play(FadeIn(dot, scale=.4), run_time=.5)
        lines = VGroup(*[Line(p, thumbs[i].get_center(), color=SNAP, stroke_width=1.6, stroke_opacity=.8) for i in near]).set_z_index(4)
        rad = d[near].max() + .2
        circ = DashedVMobject(Circle(rad, color=C.text, stroke_width=2).move_to(p), num_dashes=48).set_z_index(4)
        self.at("averages", -.2)
        self.play(*[thumbs[i].animate.scale(1.35) for i in near], Create(lines, lag_ratio=.05), Create(circ), run_time=1.0)
        # they are averaged: the photos melt into one
        mean = np.mean([arrs[i].astype(float) for i in near], 0).astype("u1")
        self.blend_arr = mean
        blend = ImageMobject(mean); blend.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        blend.scale_to_fit_height(1.2).move_to(p + P(0, -.1))
        bf = Square(1.23, stroke_color=SNAP, stroke_width=4).move_to(blend)
        self.at("encoder", -.2)
        self.play(*[thumbs[i].animate.move_to(p).scale(.3).set_opacity(0) for i in near], FadeOut(lines), FadeOut(circ),
                  FadeOut(dot), FadeIn(Group(blend, bf), rate_func=late(.5)), run_time=1.0)
        self.remove(*[thumbs[i] for i in near], *[frames[i] for i in near])

        # what it gives on images: the DINOv2 2-way tally of block 5
        T = self.tal = Tally(P(3.55, .9), cell=.19, gap=.05)
        cnt = self.cnt = T.counter(PLAIN).move_to(P(3.55, -.95))
        cap = label("DINOv2 2-way: own photo nearer than another", C.muted).next_to(T.cells, UP, buff=.18)
        self.key = method_key([(PLAIN, "plain vector"), (SNAP, "snapping"), (MLP, "after our MLP")], P(3.3, -3.72))
        self.at("This raises", -.5)
        self.play(FadeIn(T.cells, lag_ratio=.002), FadeIn(cap), Create(T.chance_line), FadeIn(T.chance_lab), FadeIn(self.key), run_time=.5)
        self.play(*T.win(.5, C.line, run_time=.4), FadeIn(cnt), run_time=.4)
        self.play(*T.win(.636, PLAIN, run_time=.6), run_time=.6)
        self.at("0.71", -.4)
        self.play(*T.win(.714, SNAP, run_time=.8), cnt.animate.set_color(SNAP), run_time=.8)
        self.at("confirms", -.1)
        self.play(Indicate(Group(blend, bf), color=SNAP, scale_factor=1.05), run_time=.9)
        self.tally = VGroup(T, cnt, cap, T.chance_line, T.chance_lab)
        self.cloud_ = Group(*[thumbs[i] for i in range(len(thumbs)) if i not in set(near)],
                            *[frames[i] for i in range(len(thumbs)) if i not in set(near)], tl)
        self.blend = Group(blend, bf)

    # ------------------------------------------------------------------ metric by metric: who is higher
    def versus(self):
        """MindEye's metrics as dots (viz.MetricChart): snapping (orange), then the MLP; an arrow from one to the other.
        Report: the MLP is higher in all 10 subjects on DINOv2, AlexNet(2), AlexNet(5) and CLIP; snapping on SSIM and
        EfficientNet; no significant difference on the other three."""
        T, cnt = self.tal, self.cnt
        self.at("Still", -.1)
        self.play(*T.win(.738, MLP, run_time=.8), cnt.animate.set_color(MLP), run_time=.8)
        ch = MetricChart("things", P(-.55, -.3), image="things_flamingo_seen", word="flamingo")
        self.play(FadeOut(self.cloud_), self.blend.animate.scale(.6).move_to(P(-6.45, 3.3)),
                  self.tally.animate.scale(.45).move_to(P(5.7, 3.2)), run_time=.7)
        self.play(*ch.build(), run_time=1.1)
        self.play(*ch.place("snap", SNAP), run_time=.6)
        self.at("Dinov2", -.3, n=1)
        mlp_up = [2, 3, 5]
        self.play(Indicate(cnt, color=MLP, scale_factor=1.12), *ch.go("snap", "mlp", MLP, mlp_up), run_time=1.0)
        self.play(*[a for i in mlp_up for a in ch.verdict(i, "check", MLP)], run_time=.6)
        self.at("leads", -.3)
        self.play(*ch.go("snap", "mlp", MLP, [1, 6]), *ch.verdict(1, "check", SNAP), *ch.verdict(6, "check", SNAP),
                  Indicate(self.blend, color=SNAP), run_time=1.0)
        self.play(*ch.go("snap", "mlp", MLP, [0, 4, 7]), *[a for i in (0, 4, 7) for a in ch.verdict(i, "same", C.muted)], run_time=.7)

    # ------------------------------------------------------------------ in CLIP space, the opposite
    def opposite(self):
        self.at("latent", -.3)
        self.clear_all(.5)
        sp = self.sp = Space(self, P(-1.6, -2.95), .9, yaw=-16, spin=2.2, pitch=15)
        target = np.array((-3.4, -.9, 2.6))
        sp.arrow("true", target, TRUE); sp.picture("true", "things_flamingo_seen", 1.25, TRUE, (-.5, .3))
        rng = np.random.default_rng(7)
        train = []
        for k in range(14):                                    # training images' vectors, to the right of the plain vector
            v = unit(np.array((1.1, .4, 1.0)) + rng.normal(0, .5, 3)) * 4.2
            v[2] = abs(v[2]) + .6
            sp.arrow(f"tr{k}", v, SNAP, width=3.2).light.set_value(.55)
            train.append(v)
        train = np.array(train)
        z = np.array((-.9, -.6, 3.4))
        sp.arrow("plain", z, PLAIN)
        near = np.argsort([-(unit(v) @ unit(z)) for v in train])[:8]
        snap = train[near].mean(0)                             # the average: shorter, between training images
        sp.arrow("snap", snap, SNAP, width=7)
        sp.arrow("mlp", .92 * target + np.array((.3, .1, .3)), MLP, width=7)
        head = label("CLIP space, 2-way", C.muted, Size.CAPTION).move_to(P(-1.6, 3.35))
        self.add(sp)
        self.play(sp.floor.animate.set_value(1), FadeIn(head), run_time=.7)
        self.play(sp.v["true"].grow.animate.set_value(1), LaggedStart(*[sp.v[f"tr{k}"].grow.animate.set_value(1) for k in range(14)],
                                                                    lag_ratio=.05), run_time=1.0)
        vp = tip_value(sp, "plain", lambda: .811, PLAIN, off=(-.62, .12))
        self.add(vp)
        self.play(sp.v["plain"].grow.animate.set_value(1), run_time=.6)
        # snapping: toward the training vectors, and their average blurs
        self.at("Snapping moves", -.2)
        self.play(*[sp.v[f"tr{k}"].light.animate.set_value(1) for k in near],
                  *[sp.v[f"tr{k}"].light.animate.set_value(.2) for k in range(14) if k not in near], run_time=.7)
        vs = tip_value(sp, "snap", lambda: .743, SNAP, off=(.7, -.25))
        bl = self.blend_tile = ImageMobject(self.blend_arr)
        bl.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
        blg = Group(bl.scale_to_fit_height(.85), Square(.88, stroke_color=SNAP, stroke_width=3))
        blg.add_updater(lambda m: m.move_to(sp.screen("snap") + P(1.45, .55)).set_opacity(sp.v["snap"].grow.get_value()))
        self.add(vs, blg)
        self.at("blurs", -.3)
        self.play(sp.v["snap"].grow.animate.set_value(1), *[sp.v[f"tr{k}"].light.animate.set_value(.35) for k in near], run_time=1.0)
        self.at("drops", -.2)
        self.play(Indicate(vs, color=SNAP, scale_factor=1.25), Indicate(vp, color=PLAIN, scale_factor=1.1), run_time=.8)
        vm = tip_value(sp, "mlp", lambda: .934, MLP, off=(.7, .15))
        self.add(vm)
        self.at("0.93", -.4)
        self.play(sp.v["mlp"].grow.animate.set_value(1), run_time=1.0)
        self.at("mixes", -.2)
        self.play(Indicate(blg, color=SNAP, scale_factor=1.1), run_time=.9)

    # ------------------------------------------------------------------ two learned baselines on the same pairs
    def toy_panel(self, center, title, w=3.5, h=1.95):
        c = np.array(center, float)
        box_ = RoundedRectangle(width=w, height=h, corner_radius=.12, stroke_width=0, fill_color=C.surface, fill_opacity=.6).move_to(c)
        ax = VGroup(Line(c + P(-w / 2 + .3, -h / 2 + .3), c + P(w / 2 - .25, -h / 2 + .3)),
                    Line(c + P(-w / 2 + .3, -h / 2 + .3), c + P(-w / 2 + .3, h / 2 - .2))).set_stroke(C.line, 2)
        t_ = label(title, C.text).next_to(box_, UP, buff=.1).align_to(box_, LEFT)
        return Group(box_, ax, t_), c

    def learned(self):
        """Adam, 20 Dec: what the two baselines are, as 2-D toys (about 2 s each), before their scores in CLIP space.
        Ridge regression: a straight line fitted to the pairs, pulled toward the mean by its penalty. Diffusion prior:
        a point starts as noise and is denoised step by step toward where the training vectors lie. Both toys are
        drawings, not data. The scores (CLIP 2-way, then DINOv2 2-way on 330 held-out images) are the report's."""
        self.at("Two", -.1)
        self.clear_all()
        rng = np.random.default_rng(3)
        # ridge: the pairs as points, a line fits them, the penalty flattens it
        (pr, c1) = self.toy_panel(P(-5.15, 1.75), "ridge regression: a straight line")
        X = np.linspace(-1.3, 1.3, 13)
        Yv = .55 * X + rng.normal(0, .18, X.size)
        sc = lambda x, y, c=c1: c + P(.2 + x * 1.05, -.05 + y * .95)
        dots1 = VGroup(*[Dot(sc(x, y), .055, color=C.text) for x, y in zip(X, Yv)])
        slope = ValueTracker(0)
        line1 = always_redraw(lambda: Line(sc(-1.45, -1.45 * slope.get_value()), sc(1.45, 1.45 * slope.get_value())).set_stroke(OTHER, 4))
        pen = label("penalty: pulled toward the mean", C.muted).scale(.85).next_to(pr[0], DOWN, buff=.08).align_to(pr[0], LEFT)
        # prior: the training vectors on a curve, a noisy point walks onto it
        (pp, c2) = self.toy_panel(P(-5.15, -1.35), "diffusion prior: from noise, step by step")
        th = np.linspace(.15, 2.9, 40)
        cloud = VGroup(*[Dot(c2 + P(.2 + 1.15 * np.cos(t) + rng.normal(0, .05), -.45 + .95 * np.sin(t) + rng.normal(0, .05)), .04,
                             color=C.muted) for t in th])
        path = [c2 + P(1.35, .75)]
        goal = c2 + P(.2 + 1.15 * np.cos(1.1), -.45 + .95 * np.sin(1.1))
        for k in range(1, 7):
            f = k / 6
            path.append(path[0] * (1 - f) + goal * f + P(*rng.normal(0, .22 * (1 - f), 2)))
        walk = VMobject().set_points_as_corners(path).set_stroke(OTHER, 2.5, .9)
        head = Dot(path[0], .09, color=OTHER).set_z_index(3)
        noise = Circle(.42, stroke_width=0, fill_color=OTHER, fill_opacity=.18).move_to(path[0])
        self.at("learned", -.2)
        self.play(FadeIn(pr), FadeIn(pp), LaggedStart(*[FadeIn(d_, scale=.4) for d_ in dots1], lag_ratio=.05, rate_func=late(.3)),
                  FadeIn(cloud, lag_ratio=.02, rate_func=late(.4)), run_time=.9)
        self.at("ridge", -.5)
        self.add(line1)
        self.play(slope.animate.set_value(.55), run_time=.7)
        self.play(slope.animate.set_value(.3), FadeIn(pen), run_time=.6)
        self.at("conditional", -.4)
        self.play(FadeIn(head), FadeIn(noise), run_time=.3)
        self.play(Create(walk), MoveAlongPath(head, walk), noise.animate.scale(.15).move_to(goal), run_time=1.5, rate_func=linear)
        line1.clear_updaters()
        toys = Group(pr, pp, dots1, line1, pen, cloud, walk, head, noise)

        # their scores in CLIP space, next to plain vectors and the MLP
        sp = Space(self, P(1.0, -2.95), .82, yaw=-12, spin=1.6, pitch=15)
        target = np.array((-3.4, -.9, 2.6))
        sp.arrow("true", target, TRUE); sp.picture("true", "things_flamingo_seen", 1.2, TRUE, (-.5, .3))
        arrows = {"plain": ((.4, -.5, 3.5), PLAIN, .803, .658, "plain"),
                  "ridge": ((2.6, .4, 2.3), OTHER, .659, .644, "ridge regression"),
                  "prior": ((1.9, -1.6, 2.0), OTHER, .742, .606, "diffusion prior"),
                  "mlp": ((-3.0, -.7, 2.7), MLP, .923, None, "MLP")}
        head_ = VGroup(label("CLIP space, 2-way", C.muted, Size.CAPTION),
                       label("50 cross-fitted encoders", C.muted)).arrange(DOWN, buff=.08).move_to(P(1.0, 3.3))
        tags = {}
        for k, (v, col, a, b, name) in arrows.items():
            sp.arrow(k, v, col, width=6)
            le = r"$\leq$ " if k == "prior" else ""
            g = VGroup(label(name, col if k not in ("ridge", "prior") else C.text),
                       text(le + f"{a:.3f}", Size.CAPTION, col if col != OTHER else C.text)).arrange(DOWN, buff=.06, aligned_edge=LEFT)
            g.add_updater(lambda m, k=k: m.next_to(sp.screen(k), RIGHT if k != "mlp" else UP, buff=.2)
                          .shift({"ridge": .3 * UP, "prior": .45 * DOWN}.get(k, ORIGIN)).set_opacity(
                float(np.clip((sp.v[k].grow.get_value() - .6) / .4, 0, 1))))
            tags[k] = g
        self.add(sp, *tags.values())
        self.at("prior,", .3)
        self.play(toys.animate.scale(.62).to_corner(UL, buff=.25), sp.floor.animate.set_value(1), FadeIn(head_),
                  sp.v["true"].grow.animate(rate_func=late(.3)).set_value(1), run_time=1.0)
        self.play(sp.v["plain"].grow.animate.set_value(1), run_time=.6)
        self.play(sp.v["ridge"].grow.animate.set_value(1), Indicate(pr, color=OTHER, scale_factor=1.04), run_time=.7)
        self.play(sp.v["prior"].grow.animate.set_value(1), Indicate(pp, color=OTHER, scale_factor=1.04), run_time=.7)
        self.at("below", -.2)
        self.play(sp.v["mlp"].grow.animate.set_value(1), run_time=.8)
        # on held-out images: DINOv2 2-way, 330 images of subject 1
        side = VGroup(label("on 330 held-out images", C.text, Size.CAPTION), label("DINOv2 2-way, subject 1", C.muted))
        side.arrange(DOWN, buff=.08, aligned_edge=LEFT)
        rows = VGroup(*[VGroup(label(n_, c), text((r"$\leq$ " if k == "prior" else "") + f"{b:.3f}", Size.CAPTION, c if c != OTHER else C.text))
                        .arrange(RIGHT, buff=.3) for k, (v, c, a, b, n_) in arrows.items() if b is not None])
        rows.arrange(DOWN, buff=.22, aligned_edge=RIGHT)
        panel = VGroup(side, rows).arrange(DOWN, buff=.35, aligned_edge=LEFT).move_to(P(5.25, 1.7))
        self.at("held-out", -.4)
        self.play(FadeIn(side), LaggedStart(*[FadeIn(r, shift=.15 * LEFT) for r in rows], lag_ratio=.25), run_time=1.0)

    # ------------------------------------------------------------------ what drives the MLP: pairs, size, loss
    def pairs(self):
        self.at("Next", -.1)
        self.clear_all()
        # the three things, drawn
        stack = Group(*[Group(column(PLAIN, -.18, 0, .3, seed=60 + k, rows=8), column(TRUE, .18, 0, .3, seed=80 + k, rows=8))
                        .shift(k * P(.16, .12)) for k in range(5)]).move_to(P(-4.0, .35))
        net = MLPNet(-.75, .75, .35, 1.5, layers=(5, 8, 8, 5), seed=4, r=.06)
        net.style()
        loss = math(r"\mathcal{L} = \mathrm{MSE} + \mathrm{InfoNCE}", Size.BODY, C.text).move_to(P(4.0, .35))
        loss[0][-7:].set_color(C.clip)
        names = [label(t, C.muted, Size.CAPTION).move_to(P(x, -1.05)) for t, x in (("pairs", -4.0), ("size", 0), ("loss", 4.0))]
        # no empty screen in the pause after "Next,": the MLP itself comes first, on "check"
        self.at("check", -.3)
        self.play(*net.build(), run_time=1.0)
        self.at("Pair", -.2)
        self.play(LaggedStart(*[FadeIn(s_, shift=.2 * UP) for s_ in stack], lag_ratio=.2), FadeIn(names[0]), run_time=.9)
        self.at("size", -.2)
        self.play(Indicate(net, color=MLP, scale_factor=1.08), FadeIn(names[1]), run_time=.8)
        self.at("loss", -.2)
        self.play(Write(loss), FadeIn(names[2]), run_time=.8)
        self.icons = (stack, net, loss, names)

        # more pairs: the pile doubles, a point climbs the curve of the test images
        n = [10131, 20262, 40525, 81050, 162100]
        test = [.905, .912, .918, .926, .934]
        val = [.864, .871, .875, .881, .884]
        X = lambda k: -2.2 + 2.05 * k
        Y = lambda v: -2.45 + (v - .855) / (.94 - .855) * 4.3
        frame = VGroup(Line(P(-2.7, -2.45), P(6.4, -2.45)), Line(P(-2.7, -2.45), P(-2.7, 2.1))).set_stroke(C.line, Stroke.THIN)
        xt = VGroup(*[label(t).next_to(P(X(k), -2.45), DOWN, buff=.15) for k, t in enumerate(("10k", "20k", "41k", "81k", "162k"))])
        yt = VGroup(*[label(f"{v:.2f}").next_to(P(-2.7, Y(v)), LEFT, buff=.12) for v in (.86, .90, .94)])
        xl = label("training pairs", C.text).next_to(xt, DOWN, buff=.15)
        yl = label("CLIP 2-way", C.text).next_to(frame[1], UP, buff=.15)
        self.at("Doubling", -.3)
        self.play(FadeOut(net), FadeOut(loss), FadeOut(names[1]), FadeOut(names[2]),
                  stack.animate.scale(.6).move_to(P(-5.3, 1.0)), names[0].animate.move_to(P(-5.3, .1)),
                  FadeIn(VGroup(frame, xt, yt, xl, yl)), run_time=.9)
        # the point and its trace
        u = ValueTracker(0)
        pts = [P(X(k), Y(v)) for k, v in enumerate(test)]

        def at_u(x):
            k = min(int(x), 3)
            return pts[k] + (pts[k + 1] - pts[k]) * (x - k)

        trace = always_redraw(lambda: VMobject().set_points_as_corners([pts[k] for k in range(int(u.get_value()) + 1)] + [at_u(u.get_value())])
                              .set_stroke(MLP, 4))
        dot = always_redraw(lambda: Dot(at_u(u.get_value()), radius=.11, color=MLP).set_z_index(5))
        val_n = number(.905, 3, Size.CAPTION, C.text)
        val_n.add_updater(lambda m: m.set_value(np.interp(u.get_value(), range(5), test)).next_to(at_u(u.get_value()), UP, buff=.18))
        cnt_n = number(10131, 0, Size.CAPTION, PLAIN)
        cnt_n.add_updater(lambda m: m.set_value(np.round(np.exp(np.interp(u.get_value(), range(5), np.log(n))))).next_to(names[0], DOWN, buff=.15))
        val_n.update(); cnt_n.update()
        pile_c = Group(*[Rectangle(width=.42, height=.04, stroke_width=0, fill_color=PLAIN if j % 2 == 0 else TRUE, fill_opacity=.9)
                         for j in range(32)])
        pile_c.arrange_in_grid(rows=16, cols=2, buff=(.06, .025), flow_order="ul").move_to(P(-5.3, -1.55))
        for j, r in enumerate(pile_c):
            r.add_updater(lambda m, j=j: m.set_fill(opacity=.9 if j < 2 ** min(4, u.get_value() + 1e-6) * 2 - 1e-6 else 0))
            r.update()
        self.add(trace, dot, val_n, cnt_n, pile_c)
        self.at("raises", -.3, n=1)
        self.play(u.animate(rate_func=linear).set_value(4), run_time=3.2)
        tl = label("test images", MLP, Size.CAPTION).next_to(pts[-1], DOWN, buff=.3)
        self.play(FadeIn(tl), run_time=Time.FAST)
        # validation images: smaller gains, the curve flattens
        vpts = [P(X(k), Y(v)) for k, v in enumerate(val)]
        vline = VMobject().set_points_as_corners(vpts).set_stroke(OTHER, 3)
        vdots = VGroup(*[Dot(p, radius=.08, color=OTHER) for p in vpts])
        vl = label("validation images", OTHER, Size.CAPTION).next_to(vpts[-1], DOWN, buff=.25)
        self.at("validation", -.2)
        self.play(Create(vline), LaggedStart(*[FadeIn(d_, scale=.5) for d_ in vdots], lag_ratio=.25), FadeIn(vl), run_time=1.3)
        self.at("saturation", -.3)
        self.play(Indicate(VGroup(vline, vdots[-2:]), color=C.text, scale_factor=1.06), run_time=.9)

    # ------------------------------------------------------------------ on images: a small gain
    def images(self):
        """As the pairs curve (Adam, 20 Dec): DINOv2 2-way of the images as a point that climbs from 30k to 162k pairs,
        then MindEye's metrics as dots (30k pairs, light pink, then 162k): none moves significantly, SSIM goes down."""
        self.at("On images", -.1)
        self.clear_all()
        X = lambda k: -1.6 + 5.2 * k
        Y = lambda v: -2.4 + (v - .60) / (.76 - .60) * 4.6
        frame = VGroup(Line(P(-3.3, -2.4), P(5.2, -2.4)), Line(P(-3.3, -2.4), P(-3.3, 2.3))).set_stroke(C.line, Stroke.THIN)
        yt = VGroup(*[label(f"{v:.2f}").next_to(P(-3.3, Y(v)), LEFT, buff=.12) for v in (.60, .65, .70, .75)])
        xt = VGroup(*[label(t_).next_to(P(X(k), -2.4), DOWN, buff=.15) for k, t_ in enumerate(("30k pairs", "162k pairs"))])
        yl = label("DINOv2 2-way, generated images", C.text).next_to(frame[1], UP, buff=.15).align_to(frame[1], LEFT)
        ref = lambda v, col, t_: VGroup(DashedLine(P(-3.3, Y(v)), P(5.2, Y(v)), dash_length=.1).set_stroke(col, 2, .8),
                                       label(t_, col).next_to(P(5.2, Y(v)), RIGHT, buff=.12))
        plain = ref(.636, PLAIN, "plain 0.636")
        snap = ref(.714, SNAP, "snapping 0.714")
        u = ValueTracker(0)
        pt = lambda: P(X(u.get_value()), Y(.724 + .014 * u.get_value()))
        trace = always_redraw(lambda: Line(P(X(0), Y(.724)), pt()).set_stroke(MLP, 4))
        dot = always_redraw(lambda: Dot(pt(), radius=.12, color=MLP).set_z_index(5))
        val = number(.724, 3, Size.CAPTION, C.text)
        val.add_updater(lambda m: m.set_value(.724 + .014 * u.get_value()).next_to(pt(), UP, buff=.2))
        self.play(FadeIn(VGroup(frame, yt, xt, yl)), Create(plain), Create(snap), run_time=.8)
        self.at("30,000", -.3)
        self.add(trace, dot, val)
        self.play(FadeIn(dot, scale=.5), run_time=.4)
        self.at("0.74", -.3, n=1)
        self.play(u.animate.set_value(1), run_time=1.4)
        gain = label(r"+0.014", MLP, Size.CAPTION).next_to(pt(), RIGHT, buff=.3)
        self.play(FadeIn(gain), run_time=.4)
        plot = VGroup(frame, yt, xt, yl, plain, snap, trace, dot, val, gain)

        # the eight MindEye metrics: 30k -> 162k pairs
        ch = MetricChart("things", P(-.55, -.55), h=3.1, image="things_flamingo_seen", word="flamingo")
        light = interpolate_color(ManimColor(MLP), ManimColor(C.bg), .45)
        sm = VGroup(label("DINOv2 2-way", C.muted), text(r"0.724 $\rightarrow$ 0.738", Size.CAPTION, MLP)).arrange(RIGHT, buff=.2)
        sm.move_to(P(0, 3.55))
        self.at("no significant", -.2)
        trace.clear_updaters(); dot.clear_updaters(); val.clear_updaters()
        self.play(FadeOut(plot), FadeIn(sm), run_time=.5)
        self.play(*ch.build(), *ch.place("mlp30", light), run_time=1.1)
        self.play(*ch.go("mlp30", "mlp", MLP), run_time=.9)
        self.play(*[a for i in range(8) if i != 1 for a in ch.verdict(i, "same", C.muted)], *ch.verdict(1, "down", C.wrong), run_time=.7)

    # ------------------------------------------------------------------ a wider MLP does not help; the contrastive loss does
    def width_and_loss(self):
        """Adam, 20 Dec: the four MLPs go small at the top, and each one drops its score into a chart (flat: width does not
        help); then the contrastive term is struck out and the score falls below the plain vectors, as in the pairs
        chart. CLIP 2-way on the held-out validation images (report Sec. 4.4)."""
        self.at("Bigger", -.1)
        self.clear_all()
        sizes = [(512, .884, 6), (1024, .884, 8), (2048, .884, 10), (4096, .883, 13)]
        xs = [-2.4 + 2.0 * k for k in range(4)]
        Y = lambda v: -2.75 + (v - .60) / (.92 - .60) * 3.9
        frame = VGroup(Line(P(-3.4, -2.75), P(5.4, -2.75)), Line(P(-3.4, -2.75), P(-3.4, 1.3))).set_stroke(C.line, Stroke.THIN)
        yt = VGroup(*[label(f"{v:.1f}").next_to(P(-3.4, Y(v)), LEFT, buff=.12) for v in (.6, .7, .8, .9)])
        head = VGroup(label("CLIP 2-way", C.text, Size.CAPTION), label("held-out validation images", C.muted)).arrange(DOWN, buff=.06,
                                                                                                                  aligned_edge=LEFT)
        head.to_corner(UL, buff=.35)
        nets = Group()
        for (w, v, nn), x in zip(sizes, xs):
            net = MLPNet(x - .55, x + .55, 2.45, .095 * nn, layers=(5, nn, nn, 5), seed=3 + nn, r=.045)
            net.style()
            nets.add(Group(net, label(f"width {w}").scale(.85).move_to(P(x, 1.6))))
        dots = VGroup(*[Dot(P(x, Y(v)), radius=.11, color=MLP).set_z_index(4) for (w, v, nn), x in zip(sizes, xs)])
        drops = [DashedLine(P(x, 1.4), P(x, Y(v)), dash_length=.08).set_stroke(MLP, 1.5, .6) for (w, v, nn), x in zip(sizes, xs)]
        flat = Line(dots[0].get_center(), dots[-1].get_center()).set_stroke(MLP, 3, .8)
        vals = VGroup(*[text(f"{v:.3f}", Size.LABEL, C.text).next_to(d_, UP, buff=.12) for d_, (w, v, nn) in zip(dots, sizes)])
        self.play(FadeIn(head), FadeIn(frame), FadeIn(yt), LaggedStart(*[FadeIn(n_, shift=.15 * DOWN) for n_ in nets], lag_ratio=.2),
                  run_time=1.1)
        self.play(LaggedStart(*[AnimationGroup(Create(dr), FadeIn(d_, shift=.3 * DOWN), FadeIn(v_)) for dr, d_, v_ in zip(drops, dots, vals)],
                              lag_ratio=.25), run_time=1.3)
        self.play(Create(flat), *[FadeOut(dr) for dr in drops], run_time=.5)
        # without InfoNCE: the score falls below the plain vectors
        plain = VGroup(DashedLine(P(-3.4, Y(.775)), P(5.4, Y(.775)), dash_length=.1).set_stroke(PLAIN, 2.4),
                       label("plain 0.775", PLAIN).next_to(P(5.4, Y(.775)), RIGHT, buff=.1))
        loss = math(r"\mathcal{L} = \mse{\mathrm{MSE}} + \clip{\mathrm{InfoNCE}}", Size.BODY).move_to(P(3.3, 3.25))
        strike = Line(loss[0][-8:].get_left() + .05 * LEFT, loss[0][-8:].get_right() + .05 * RIGHT, color=C.wrong, stroke_width=5)
        tr = ValueTracker(.884)
        xm = 5.0
        fall = always_redraw(lambda: Dot(P(xm, Y(tr.get_value())), radius=.13, color=C.mse).set_z_index(5))
        fv = number(.884, 3, Size.CAPTION, C.mse)
        fv.add_updater(lambda m: m.set_value(tr.get_value()).next_to(P(xm, Y(tr.get_value())), LEFT, buff=.25))
        fl = label("MSE only", C.mse).next_to(P(xm, Y(.884)), UP, buff=.25)
        self.at("Removing", -.2)
        self.play(nets.animate.set_opacity(.35), FadeIn(loss), Create(plain), run_time=.8)
        self.at("contrastive", -.1)
        self.add(fall, fv)
        self.play(Create(strike), loss[0][-8:].animate.set_opacity(.35), FadeIn(fl), FadeIn(fall, scale=.5), run_time=.6)
        self.at("drops", -.3, n=1)
        self.play(tr.animate(rate_func=rate_functions.ease_in_quad).set_value(.653), run_time=1.1)
        self.at("below", -.2, n=1)
        self.play(Indicate(plain, color=PLAIN, scale_factor=1.06), Flash(P(xm, Y(.653)), color=C.wrong), run_time=.9)
