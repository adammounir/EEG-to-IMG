"""Block 4 (Julien): the residual MLP, its loss, and the pairs it is trained on.

Numbers from the report (Method): 2 blocks of width 2048; 13,232 / 3,308 / 200 images; 29,780
validation pairs (10 % kept to stop) + 132,320 cross-fitted pairs = 162,100.
The networks are drawn layer by layer (nets.py) and the CLIP space in 3-D (space3d.py), as in parts 2 and 3:
where the vectors stand in the space is an illustration (the real space has 1024 dimensions).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from space3d import *  # noqa: E402,F403
from space3d import Space3D  # noqa: E402
from elastic import Elastic  # noqa: E402

NY = 2.2                                   # height of the pipeline, as at the end of part 2
S = .64                                    # its scale
XE, XZ, XV, XG = -6.8, -3.2, 1.65, 2.6     # encoder, plain vector, corrected vector, generator
IPOS, ISZ = P(6.25, NY), 1.22              # the generated image


def alive(sp):
    """Draw a space at once (its photos are not left at the centre for a frame) and keep it turning during waits:
    Manim only redraws in a wait when some updater takes ``dt``."""
    sp.draw()
    sp.add_updater(lambda m, dt: None)
    return sp


def pred_row(width, h, n, seed, color=PLAIN):
    """One subject's predictions for a set of images: a strip of small vectors, side by side."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(.15, 1., (6, n))
    a, b = np.asarray(ManimColor(C.surface).to_rgb()), np.asarray(ManimColor(color).to_rgb())
    A = (255 * (a[None, None] * (1 - v[..., None]) + b[None, None] * v[..., None])).astype("u1")
    A = np.repeat(np.repeat(A, 3, 0), 3, 1)
    A[:, 2::3] = (255 * np.asarray(ManimColor(C.bg).to_rgb())).astype("u1")       # a thin gap between two vectors
    m = ImageMobject(np.dstack([A, np.full(A.shape[:2], 255, "u1")]))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    return m.stretch_to_fit_width(width).stretch_to_fit_height(h)


def light(wall, a):
    """Animation: the photos of a wall go to light ``a`` (1 = real colours)."""
    l0 = getattr(wall, "lit", 1.)
    wall.lit = a
    return UpdateFromAlphaFunc(wall, lambda m, t: m.show(np.ones(m.n), light=np.full(m.n, l0 + (a - l0) * t)))


class B4MLP(Elastic, Sync):
    BLOCK = "04_mlp_crossfit_julien"

    def construct(self):
        self.pipeline()
        self.inside()
        self.loss()
        self.pairs()
        self.crossfit()
        self.finish()

    # ------------------------------------------------------------------ the MLP between the two frozen models
    def pipeline(self):
        enc = self.enc = EncoderNet(XE, NY, S)
        z = self.z = column(PLAIN, XZ, NY, .85, seed=23)
        fan = enc.fan(z)
        gen = self.gen = GeneratorNet(XG, NY, S, "things_jelly_beans_plain", PLAIN)
        img = self.img = tile("things_jelly_beans_plain", ISZ, IPOS, PLAIN)
        n_enc = label("encoder", C.cnn, Size.CAPTION).move_to(P(-5.2, NY + 1.2))
        n_gen = label("SDXL-Turbo", C.text, Size.CAPTION).move_to(P(4.0, NY - 1.1))
        wins = enc.windows()
        self.add(wins)
        self.at("To close", -.1)
        self.play(*enc.build(), FadeIn(n_enc, rate_func=late(.4)), run_time=1.3)
        self.remove(wins)
        self.play(LaggedStart(*[Create(l_) for l_ in fan], lag_ratio=.02), FadeIn(z, rate_func=late(.3)),
                  LaggedStart(*[FadeIn(b, shift=.15 * RIGHT) for b in gen.blocks], lag_ratio=.12),
                  FadeIn(img, rate_func=late(.6)), FadeIn(n_gen, rate_func=late(.5)), run_time=.9)
        self.remove(*gen.blocks); self.add(gen)

        # both frozen
        f1, f2 = frozen_tag().move_to(P(-5.2, NY - 1.1)), frozen_tag().next_to(n_gen, RIGHT, buff=.25)
        self.at("frozen", -.25)
        self.play(FadeIn(f1, scale=1.6), FadeIn(f2, scale=1.6), run_time=.45)

        # the small network in the gap, built then trained
        mlp = self.mlp = MLPNet(-1.95, 1.05, NY, 2.2)
        n_mlp = label("MLP", MLP, Size.CAPTION).move_to(P(-.45, NY + 1.45))
        w_in = mlp.wires(z, "in")
        self.at("train", -.3)
        self.play(*mlp.build(), Create(w_in, lag_ratio=.05), FadeIn(n_mlp, rate_func=late(.5)), run_time=.9)
        self.remove(*mlp.get_family()); self.add(mlp)
        mlp.live()
        self.play(mlp.train.animate(rate_func=linear).set_value(4.5), mlp.learn.animate(rate_func=late(0, .3)).set_value(1), run_time=.6)

        # it works in the CLIP space: the floor opens under the pipeline, with the plain vector of the jelly beans
        sp = self.sp = Space3D(self, P(.6, -3.05), .72, yaw=-16, spin=2.6)
        sp.arrow("jb0", (.6, -.6, 2.5), PLAIN).light.set_value(.4)
        a = sp.arrow("jb", (.6, -.6, 2.5), PLAIN)
        a.to, a.c2 = np.array((-1.2, -1.6, 2.2)), ManimColor(MLP)
        sp.picture("jb", "things_jelly_beans_plain", 1.25, PLAIN, (.75, .35), "things_jelly_beans_mlp", MLP)
        self.add(alive(sp))
        self.at("normalized", -.2)
        self.play(sp.floor.animate.set_value(1), run_time=1.0)
        self.play(sp.v["jb"].grow.animate.set_value(1), sp.v["jb0"].grow.animate.set_value(1), run_time=.8)
        self.n_mlp = n_mlp

    # ------------------------------------------------------------------ two hidden layers of 2048, and the skip
    def inside(self):
        mlp, z = self.mlp, self.z
        hid = mlp.nodes[1:3]
        w = self.w2048 = VGroup(*[label("2048", MLP).move_to(P(L[0].get_center()[0], NY - 1.45)) for L in hid])
        self.at("has two", -.15)
        self.play(LaggedStart(*[Indicate(L, color=MLP, scale_factor=1.12) for L in hid], lag_ratio=.35), run_time=1.0)
        self.at("2048", -.25)
        self.play(FadeIn(w, shift=.15 * UP), run_time=Time.ENTER)

        # the skip: the plain vector goes around the network, the network only adds a shift
        v1 = self.v1 = column(MLP, XV, NY, .85, seed=31)
        w_out = mlp.wires(v1, "out")
        skip = curved(z.top(.5, .5) + .1 * UP, v1.top(.5, .5) + .1 * UP, -PI / 3.4, C.text, Stroke.NORMAL, tip=.2)
        plus = VGroup(Circle(.2, color=C.text, stroke_width=Stroke.NORMAL).set_fill(C.bg, 1),
                      math("+", Size.CAPTION)).move_to(skip.point_from_proportion(.5))
        self.at("adds a", -.3)
        self.play(Create(skip), FadeIn(plus, scale=.5, rate_func=late(.4)), FadeOut(self.n_mlp), run_time=.6)
        self.play(mlp.clock.animate(rate_func=linear).set_value(1.1), Create(w_out, lag_ratio=.05, rate_func=late(.55, .9)),
                  FadeIn(v1, rate_func=late(.6, .9)), run_time=.8)
        # in the space, the vector moves by that shift (dashed: from where it was)
        lk = self.jb_link = self.sp.link("jb0", "jb")
        self.at("plane")
        self.play(self.sp.v["jb"].go.animate.set_value(1), lk.show.animate(rate_func=late(.3)).set_value(1), run_time=1.0)
        # and the generator gets the corrected vector
        wire = self.wire = self.gen.wire(v1.top(.5, .5), MLP)
        new = tile("things_jelly_beans_mlp", ISZ, IPOS, MLP)
        self.play(Create(wire[0]), Create(wire[1], lag_ratio=0, rate_func=late(.35)), FadeIn(wire.heads, rate_func=late(.6)), run_time=.3)
        self.play(Pass(self.gen, wire, self.img, new, "things_jelly_beans_mlp", C.text), run_time=.9)
        self.img = new
        self.w_out, self.skip = w_out, VGroup(skip, plus)

    # ------------------------------------------------------------------ the loss: close to its own image, far from the others
    def loss(self):
        sp = self.sp
        eq = math(r"\mathcal{L} \;=\; \mse{\mathrm{MSE}} \;+\; \clip{\mathrm{InfoNCE}}", Size.BODY).move_to(P(-4.75, -.3))
        # three seen images, their true vector (white), and the corrected one (pink), still too close to each other
        pos = dict(flamingo=((-3.9, -.4, 2.1), (-1.0, -.6, 2.4)), orchid=((3.6, .6, 2.4), (.6, .2, 2.5)))
        side = dict(flamingo=(-.72, .3), jelly_beans=(-.8, .25), orchid=(.78, .3))
        sp.arrow("jelly_beans", (-2.6, -3.2, 1.1), TRUE)
        for n_, (t, p) in pos.items():
            sp.arrow(n_, t, TRUE)
            sp.arrow(n_ + "_m", p, MLP)
        for n_ in ("flamingo", "jelly_beans", "orchid"):
            sp.picture(n_, f"things_{n_}_seen", 1.3, TRUE, side[n_])
        jbp = next(im for im in sp.pics if im.name == "jb")
        sp.pics.remove(jbp)                     # no FadeOut: removing a child from the scene would stop the space
        self.at("Its loss", -.2)
        self.play(FadeIn(eq, shift=.2 * UP), dim(jbp, 1, 0), sp.v["jb0"].light.animate.set_value(0), self.jb_link.show.animate.set_value(0),
                  LaggedStart(*[sp.v[n_].grow.animate.set_value(1) for n_ in ("flamingo", "jelly_beans", "orchid")], lag_ratio=.25),
                  LaggedStart(*[sp.v[n_ + "_m"].grow.animate.set_value(1) for n_ in pos], lag_ratio=.25), run_time=1.1)
        pink = dict(flamingo="flamingo_m", jelly_beans="jb", orchid="orchid_m")
        # the two terms in their colours, in the space too (Adam, 20 Dec): MSE (yellow) pulls each pink vector to its
        # own white one; InfoNCE (green) pushes it away from the other images
        links = [sp.link(p, n_, C.mse, 3.4) for n_, p in pink.items()]
        push = [sp.link(o, p, C.clip, 2.6) for n_, p in pink.items() for o in pink if o != n_]
        k_mse = label("pulls each vector to its own image", C.mse).next_to(eq, DOWN, buff=.3).align_to(eq, LEFT)
        k_nce = label("pushes it away from the other images", C.clip).next_to(k_mse, DOWN, buff=.15).align_to(eq, LEFT)

        def move(frac):
            """Every pink tip goes ``frac`` of the way left to its own white tip."""
            an = []
            for n_, p in pink.items():
                a = sp.v[p]
                here = sp.at(p)
                a.tip, a.to = here, here + frac * (sp.v[n_].tip - here)
                a.color = a.c2 = ManimColor(MLP)
                a.go.set_value(0)
                an.append(a.go.animate.set_value(1))
            return an

        # MSE: each pink vector is pulled toward its own white one
        self.at("MSE", -.2)
        self.play(Indicate(eq[0][2:5], color=C.mse, scale_factor=1.12), *[k.show.animate.set_value(1) for k in links],
                  FadeIn(k_mse, shift=.1 * UP), *move(.45), run_time=.9)
        # InfoNCE: and pushed away from the other images, so the images stay apart
        self.at("contrastive", -.1)
        self.play(Indicate(eq[0][6:], color=C.clip, scale_factor=1.08), *[k.show.animate.set_value(1) for k in push],
                  FadeIn(k_nce, shift=.1 * UP), run_time=.8)
        self.at("separate", -.3)
        self.play(*move(.82), run_time=1.1)
        self.eq = VGroup(eq, k_mse, k_nce)

    # ------------------------------------------------------------------ which pairs? not the training images
    def pairs(self):
        sp = self.sp
        # a pair: the vector predicted from EEG, and the true vector of the image
        zc = column(PLAIN, -.75, -1.75, .8, seed=41)
        tc = column(TRUE, .55, -1.75, .8, seed=42)
        ph = tile("things_orchid_seen", 1.0, P(.72, -.05), TRUE)
        par = VGroup(text("(", 110, C.muted).move_to(P(-1.35, -1.75)), text(",", 90, C.muted).move_to(P(.05, -2.3)),
                     text(")", 110, C.muted).move_to(P(1.7, -1.75)))
        q = text("?", Size.TITLE, C.muted).move_to(P(2.6, -1.7))
        self.at("Which pairs", -.1)
        self.play(FadeOut(self.eq), sp.op.animate.set_value(0), run_time=Time.FAST)
        self.remove(sp)
        self.play(FadeIn(zc, shift=.3 * RIGHT), FadeIn(tc, shift=.3 * LEFT), FadeIn(ph, shift=.2 * DOWN), FadeIn(par), run_time=Time.ENTER)
        self.play(FadeIn(q, scale=.6), run_time=Time.FAST)
        pair = Group(zc, tc, ph, par)

        # two spaces: images the encoder was trained on, and new images
        A = Space3D(self, P(-3.55, -3.2), .47, yaw=-10, spin=2.4)
        B = Space3D(self, P(3.55, -3.2), .47, yaw=-22, spin=2.4)
        sides = (-.7, .25), (.75, .25), (-.7, .3)
        tr = dict(chicken=((-3.2, .3, 2.4), (-2.95, .25, 2.55)), bullet=((.3, -.4, 3.1), (.55, -.3, 2.95)),
                  aircraft_carrier=((3.0, .4, 2.0), (2.75, .6, 2.2)))
        te = dict(flamingo=((-3.4, -.2, 2.1), (-.9, -.4, 3.2)), jelly_beans=((.2, -1.4, 3.3), (1.6, .4, 2.0)),
                  orchid=((3.3, .6, 2.3), (1.0, -.2, 1.4)))
        for sp_, d in ((A, tr), (B, te)):
            for (n_, (t, p)), sd in zip(d.items(), sides):
                sp_.arrow(n_, t, TRUE); sp_.arrow(n_ + "_z", p, PLAIN)
                sp_.picture(n_, f"things_{n_}_seen", 1.5, TRUE, sd)
                sp_.link(n_ + "_z", n_)
        ta = label("images seen in training", C.text, Size.CAPTION).move_to(P(-3.55, .45))
        tb = label("new images", C.text, Size.CAPTION).move_to(P(3.55, .45))
        self.add(alive(A))
        self.at("Training", -.15)
        self.play(FadeOut(q), pair.animate.scale(.5).move_to(P(0, -.75)), A.floor.animate.set_value(1), FadeIn(ta), run_time=1.0)
        self.play(LaggedStart(*[A.v[n_].grow.animate.set_value(1) for n_ in tr], lag_ratio=.2),
                  LaggedStart(*[A.v[n_ + "_z"].grow.animate.set_value(1) for n_ in tr], lag_ratio=.2), run_time=1.0)
        # the encoder already saw them: they fly into it
        self.at("already", -.3)
        fly = Group(*[tile(f"things_{n_}_seen", .5, im[0].get_center()) for n_, im in zip(tr, A.pics)])
        self.add(fly)
        self.play(LaggedStart(*[f_.animate(rate_func=smooth).scale(.25).move_to(self.enc.c1.get_center()).fade(1) for f_ in fly],
                              lag_ratio=.15), run_time=1.2)
        self.remove(fly)
        # so its predictions sit on the true vectors ...
        self.at("too good", -.3)
        self.play(*[k.show.animate.set_value(1) for k in A.links], run_time=.6)
        # ... while on new images they are far
        self.add(alive(B))
        self.at("hide", -.3)
        self.play(B.floor.animate.set_value(1), FadeIn(tb), run_time=.8)
        self.play(LaggedStart(*[B.v[n_].grow.animate.set_value(1) for n_ in te], lag_ratio=.2),
                  LaggedStart(*[B.v[n_ + "_z"].grow.animate.set_value(1) for n_ in te], lag_ratio=.2), run_time=1.0)
        self.play(*[k.show.animate.set_value(1) for k in B.links], run_time=.7)

        # trained on such pairs, the MLP changes nothing: what comes out is what goes in
        ident = label("identity", MLP, Size.CAPTION).move_to(P(-.45, NY - 1.45))
        same = column(PLAIN, XV, NY, .85, seed=23)
        self.at("almost", -.3)
        self.play(FadeOut(self.w2048), FadeIn(ident, shift=.15 * UP), FadeOut(self.v1), FadeIn(same),
                  self.mlp.learn.animate.set_value(0), run_time=Time.ENTER)
        self.mlp.clock.set_value(-.2)
        self.play(self.mlp.clock.animate(rate_func=linear).set_value(1.1), run_time=1.0)

    # ------------------------------------------------------------------ out-of-sample pairs: validation, then cross-fitting
    def crossfit(self):
        self.at("To get", -.1)
        self.play(FadeOut(Group(*self.mobjects)), run_time=.6)
        self.clear()

        # the 10 subjects (Adam, 20 Dec): each one saw the same images, and each one's EEG is split the same way:
        # training images (cut later in 5 folds), validation images, and the 200 test images (drawn wider than to scale)
        xs = np.linspace(-5.7, 5.7, 10)
        heads = [brain3d(self, .95, P(x, -.45), yaw=-75 + 9 * k, electrodes=False) for k, x in enumerate(xs)]
        W, yS = 1.0, -1.18
        parts = (("train", 13232, C.line), ("val", 3308, C.frozen), ("test", 200, TRUE))
        tot = sum(n_ for _, n_, _ in parts)
        strips = []
        for x in xs:
            g, x0 = VGroup(), x - W / 2
            for name, n_, col in parts:
                w = max(W * n_ / tot, .07) - (.03 if name != "test" else 0)
                g.add(Rectangle(width=w, height=.14, stroke_width=0, fill_color=col, fill_opacity=1).move_to(P(x0 + w / 2, yS)))
                x0 += w + .03
            g[0].stretch_to_fit_width(W - .1 - g[1].width - g[2].width).align_to(P(x - W / 2, 0), LEFT)
            g[1].next_to(g[0], RIGHT, buff=.03); g[2].next_to(g[1], RIGHT, buff=.03)
            strips.append(g)
        keys = VGroup(*[VGroup(Square(.16, stroke_width=0, fill_color=col, fill_opacity=1), label(t_, C.text)).arrange(RIGHT, buff=.1)
                        for t_, col in (("training images", C.line), ("validation", C.frozen), ("test", TRUE))]).arrange(RIGHT, buff=.45)
        keys.move_to(P(0, -1.75))
        sub_h = label("10 subjects, the same images, each subject's EEG split the same way", C.muted, Size.CAPTION).move_to(P(0, .65))
        self.play(LaggedStart(*[FadeIn(h_) for h_ in heads], lag_ratio=.08), FadeIn(sub_h, rate_func=late(.4)), run_time=.9)
        self.at("out-of-sample", -.2)
        self.play(LaggedStart(*[GrowFromEdge(g, LEFT) for g in strips], lag_ratio=.06), FadeIn(keys, rate_func=late(.4)), run_time=.9)
        self.subjects = (heads, strips, keys, sub_h)

        # the THINGS-EEG2 images: training (5 folds, side by side), validation, test. Areas to scale, test enlarged
        y, R = 2.3, 6
        step = 12.6 / 52
        x0 = -6.3
        folds = [Wall(R, 8, 8 * step - .05, P(x0 + (8 * k + 4) * step, y), seed=10 + k) for k in range(5)]
        # validation and test sit far enough right that the folds, spread apart below, never reach them
        val = Wall(R, 10, 10 * step - .05, P(x0 + 45 * step + .5, y), seed=20)
        test = Wall(R, 1, step - .05, P(x0 + 50.5 * step + .75, y), seed=30)
        top = y + folds[0].H / 2 + .3
        n_tr = VGroup(label("training images"), label("13,232", C.text)).arrange(RIGHT, buff=.2).move_to(P(x0 + 20 * step, top))
        n_va = VGroup(label("validation"), label("3,308", C.text)).arrange(RIGHT, buff=.2).move_to(P(val.c[0], top))
        n_te = VGroup(label("test"), label("200", C.text)).arrange(DOWN, buff=.08).move_to(P(test.c[0], top + .15))
        for wl in folds + [val, test]:
            wl.show(np.zeros(wl.n))
        self.add(*folds, val, test)
        self.at("ways", .1)
        heads, strips, keys, sub_h = self.subjects
        # each subject's split goes up into the image sets: the strips' parts fly to their walls
        tr_w = Group(*folds)
        fly = [seg.copy() for g in strips for seg in g]
        dest = lambda k: (tr_w, val, test)[k % 3]
        self.play(*[Wave(wl) for wl in folds + [val, test]], FadeIn(VGroup(n_tr, n_va, n_te), rate_func=late(.4)),
                  *[f_.animate(rate_func=late(.1 * (j // 3) / 10 * 3, .55 + .045 * (j // 3))).move_to(dest(j).get_center())
                    .stretch_to_fit_width(.05).set_opacity(0) for j, f_ in enumerate(fly)], run_time=1.6)
        self.remove(*fly)

        # validation: each of the 10 subjects' encoders predicts the validation images
        yr = y - folds[0].H / 2 - .32
        rows = Group(*[pred_row(val.W, .12, 22, 50 + k).move_to(P(val.c[0], yr - .17 * k)) for k in range(10)])
        subj = label("10 subjects").next_to(rows, LEFT, buff=.25)
        self.at("Validation", -.2)
        self.play(*[FadeOut(h_) for h_ in heads], FadeOut(VGroup(*strips)), FadeOut(keys), FadeOut(sub_h), run_time=.5)
        self.play(LaggedStart(*[FadeIn(r_, shift=.25 * DOWN) for r_ in rows], lag_ratio=.1), FadeIn(subj), run_time=1.2)
        total = text("29,780 pairs", Size.SECTION, C.text).move_to(P(0, -3.45))
        self.at("30,000", -.3)
        self.play(FadeIn(total, shift=.2 * UP), run_time=Time.ENTER)
        # 10 % of them only say when to stop training
        held = VGroup(*[Rectangle(width=val.W * .1, height=.12, stroke_width=0, fill_color=C.frozen, fill_opacity=1)
                        .move_to(r_.get_right() + val.W * .05 * LEFT) for r_ in rows])
        stop = label("to stop training").next_to(held, DOWN, buff=.15).align_to(held, RIGHT)
        self.at("keeping", -.2)
        self.play(LaggedStart(*[FadeIn(h_) for h_ in held], lag_ratio=.05), FadeIn(stop), run_time=Time.ENTER)

        # cross-fitting: the training images in 5 folds
        self.at("5-fold", -.3)
        gap = .15
        nums = VGroup(*[text(str(k + 1), Size.CAPTION, C.muted).move_to(P(f_.c[0] + (k - 2) * gap, top)) for k, f_ in enumerate(folds)])
        self.play(*[f_.animate.shift((k - 2) * gap * RIGHT) for k, f_ in enumerate(folds)], FadeOut(n_tr), FadeIn(nums, rate_func=late(.4)),
                  run_time=1.0)
        for k, f_ in enumerate(folds):
            f_.c = f_.c + (k - 2) * gap * RIGHT

        # 5 extra encoders per subject, drawn small under the folds
        ye = -.95
        encs = [EncoderNet(f_.c[0] - .8, ye, .32, seed=5 + k) for k, f_ in enumerate(folds)]
        self.at("encoders", -.4)
        self.play(LaggedStart(*[FadeIn(e_, shift=.2 * UP) for e_ in encs], lag_ratio=.12), run_time=1.0)

        # each one learns on the four other folds and predicts the one it never saw
        self.at("each", -.2)
        for k, (f_, e_) in enumerate(zip(folds, encs)):
            self.play(light(f_, .25), e_.animate(rate_func=there_and_back).scale(1.1), run_time=.35)
            r_ = pred_row(f_.W, .12, 18, 70 + k).move_to(P(f_.c[0], ye - .62))
            self.play(light(f_, 1.), FadeIn(r_, shift=.2 * DOWN), run_time=.35)
        # for each of the 10 subjects
        x_a, x_b = folds[0].c[0] - folds[0].W / 2, folds[-1].c[0] + folds[-1].W / 2
        stack = Group(*[pred_row(x_b - x_a, .1, 90, 90 + k).move_to(P((x_a + x_b) / 2, ye - .62 - .14 * k)) for k in range(1, 10)])
        self.play(LaggedStart(*[FadeIn(s_, shift=.15 * DOWN) for s_ in stack], lag_ratio=.08), run_time=.9)

        # the two sources together
        cross = text("+ 132,320", Size.SECTION, PLAIN).next_to(total, RIGHT, buff=.35)
        self.at("170,000", -.6)
        self.play(FadeIn(cross, shift=.2 * LEFT), run_time=Time.ENTER)
        final = text("162,100 pairs", Size.SECTION, C.text).move_to(P(0, -3.45))
        self.play(FadeOut(VGroup(total, cross), shift=.2 * UP), FadeIn(final, shift=.2 * UP), run_time=Time.ENTER)

        # the test images were never used to choose anything
        self.at("All choices", -.1)
        lk = lock(.45, C.text).next_to(test, DOWN, buff=.25)
        self.play(light(test, .2), FadeIn(lk, shift=.2 * DOWN), run_time=Time.ENTER)
