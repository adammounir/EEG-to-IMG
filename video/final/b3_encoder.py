"""Block 3 (Kenzo): the baseline encoder, how it is trained, what it gives at test time, how it is scored, the gap.

Until Kenzo records it, the words are placed at an even pace over the time reserved in the soundtrack
(final/script_cues.py), so every animation is placed on a word with ``self.at``.

What is real and what is drawn:
- the ShallowCNN layers and the EEG are the charter's illustration (simulated EEG, as on the PR);
- the CLIP landscape is the toy encoder with two weights of the PR (style/landscape.py): its height is the
  CLIP loss of losses.py, the bars are the softmax of that same toy encoder along the descent;
- the test-time space and the DINOv2 space use 3 made-up dimensions (the real vectors have 1024); the places of
  the arrows, and the one 2-way pair shown, are drawn, not measured;
- no "illustration" label on screen (Adam, 19 Dec);
- the numbers of the gap (0.636, 0.633, 97.5 %, subjects) are from the report and E2-baseline.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nets import *  # noqa: E402,F403
import style.landscape as L  # noqa: E402
from space3d import Space3D  # noqa: E402
from viz import Space, number, mosaic  # noqa: E402
from elastic import Elastic  # noqa: E402

# E2-baseline.md: DINOv2 2-way of the images from the plain vector, subjects 0-9 (mean 0.636)
SUBJECTS = [0.589, 0.620, 0.646, 0.658, 0.673, 0.633, 0.615, 0.612, 0.676, 0.642]
rgb = lambda c: np.array(ManimColor(c).to_rgb())
TRAIL = "#7CC4F2"


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class B3EncoderGap(Elastic, Sync):
    BLOCK = "03_encoder_gap_kenzo"

    def construct(self):
        self.encoder()
        self.clip_loss()
        self.test_time()
        self.evaluation()
        self.gap()
        self.finish()

    def clear(self, *keep, run_time=Time.FAST):
        out = [m for m in self.mobjects if m not in keep]
        if out:
            self.play(FadeOut(Group(*out)), run_time=run_time)
        self.remove(*out)

    # ------------------------------------------------------------------ 1. the ShallowCNN, trial after trial
    def encoder(self):
        y, s = 0., 1.35
        enc = self.enc = EncoderNet(-5.9, y, s, seed=5)
        z = self.z = column(PLAIN, 3.35, y, 1.1, seed=1)
        fan = self.fan = enc.fan(z, n=12)
        names = ["EEG", "temporal conv.", "spatial conv.", "pooling", "linear head"]
        xs = [v.get_center()[0] for v in enc.layers] + [2.1]
        self.names = VGroup(*[label(n_, C.text).move_to(P(x, y - 1.75)) for n_, x in zip(names, xs)])
        title = VGroup(label("ShallowCNN", C.text, Size.CAPTION), label("0.7M parameters")).arrange(DOWN, buff=.12).move_to(P(-.6, 2.8))
        wins = enc.windows()
        self.add(wins)
        # one trial: the network is built as the window crosses it, the head fires, z appears
        self.play(*enc.build(), run_time=4.2)
        self.play(LaggedStart(*[Create(l_) for l_ in fan], lag_ratio=.015), FadeIn(z.shell, rate_func=late(0, .5)),
                  FadeIn(z.img, rate_func=late(.5)), run_time=1.0)
        self.remove(z.shell, z.img); self.add(z)
        self.play(ShowPassingFlash(fan.copy().set_stroke(C.text, 2.2, 1), time_width=.7), run_time=1.0)
        # a second trial, on the words: each layer is named when the window reaches it
        self.at("0.7 parameter", -.3)
        self.play(FadeIn(title, shift=.15 * DOWN), run_time=Time.ENTER)
        self.trial(seed=17, cues=("ShallowCNN", "temporal", "spatial", "pooling", "linear"))
        self.remove(wins)

    def trial(self, seed, cues=None):
        """One forward pass of a new EEG trial: the window crosses each layer, the head fires, z changes."""
        enc, z, fan = self.enc, self.z, self.fan
        new = EncoderNet(enc.x, enc.y, enc.s, seed=seed)
        zn = column(PLAIN, 3.35, enc.y, 1.1, seed=seed)
        enc.clock.set_value(0)
        imgs = [v.img for v in new.layers]
        if cues:
            self.at(cues[0], .1)
        self.play(Reveal(imgs[0]), *([FadeIn(self.names[0])] if cues else []), run_time=.5, rate_func=linear)
        if cues is None:
            self.play(enc.clock.animate(rate_func=linear).set_value(3),
                      *[Reveal(im, rate_func=late(k / 3, (k + 1) / 3, linear)) for k, im in enumerate(imgs[1:])], run_time=1.5)
        else:
            for k, (cue, im) in enumerate(zip(cues[1:4], imgs[1:])):
                self.at(cue, -.15)
                self.play(enc.clock.animate(rate_func=linear).set_value(k + 1), Reveal(im, rate_func=linear),
                          FadeIn(self.names[k + 1], rate_func=late(.3)), run_time=.75)
            self.at(cues[4], -.2)
        flash = fan.copy().set_stroke(C.text, 2.4, 1)
        self.play(enc.clock.animate(rate_func=linear).set_value(3.5), ShowPassingFlash(flash, time_width=.7),
                  FadeIn(zn.img, rate_func=late(.55)), *([FadeIn(self.names[4], rate_func=late(.2, .6))] if cues else []),
                  run_time=.75)
        for v, im in zip(enc.layers, imgs):
            v.img.pixel_array = im.pixel_array.copy()
        z.img.pixel_array = zn.img.pixel_array.copy()
        self.remove(*imgs, zn.img)

    # ------------------------------------------------------------------ 2. the CLIP loss: a landscape and the batch
    def clip_loss(self):
        self.at("We train", -.5)
        self.clear()
        names = ("zebra", "cat", "pizza")
        tex = {k: np.array(Photo(k).src.resize((384, 384), PImage.LANCZOS)) for k in names}
        r = L.Renderer(config.pixel_width, config.pixel_height, tuple(rgb(C.bg)), tex)
        f = L.clip(r.x, r.y)
        H = 2.6
        h = H * f / f.max()
        p = L.descent("clip")
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = np.linspace(0, d[-1], 500)
        path = np.stack([np.interp(u, d, p[:, i]) for i in (0, 1)], 1)
        q = L.Plot((.30, -.06, .86))
        T = {k: ValueTracker(0) for k in ("fade", "rise", "cards", "prog", "clock", "dup", "mask")}
        cols = [rgb(C.correct)] + [rgb("#C9D1DB")] * 2

        def draw(im=None):
            rise, c = T["rise"].get_value(), T["cards"].get_value()
            q.fade, q.surf, q.hmax = T["fade"].get_value(), min(1., 3 * rise), H
            q.h = rise * h + 1e-4
            q.axis, q.ticks = min(1., rise), []
            q.cards = [] if c < .03 else [(*xy, (.12 + .55 * c) * up, .72, k, col) for xy, k, col, up in zip([L.BEST, *L.Y[1:]], names, cols, (1, 1, 1.75))]
            n = int(round(T["prog"].get_value() * 499))
            q.trail = path[:n + 1] if T["prog"].get_value() > 0 else None
            q.trail_rgb = rgb(TRAIL)
            theta = 1.75 + .045 * T["clock"].get_value()         # turns one way only
            px = r.render([q], theta, .42 - .09 * rise, 10.4, (0, 0, .2 + .85 * rise))
            if im is not None:
                im.pixel_array = px
            return px

        land = ImageMobject(draw()).set_z_index(-5)
        land.height = config.frame_height; land.move_to(ORIGIN); land.add_updater(draw)
        T["clock"].add_updater(lambda m, dt: m.increment_value(dt))
        loss = text("loss", Size.LABEL, C.text).set_z_index(6)
        loss.add_updater(lambda m: m.move_to(self.screen(r, q, [L.X0, L.Y0, H * 1.08]) + .25 * UP).set_opacity(T["rise"].get_value()))
        self.add(T["clock"], land, loss)

        # the batch: the photo seen (white frame) and the other photos; bars = softmax of the toy encoder
        xs, yp, base, top = [-6.0, -4.85, -3.7, -2.55], -1.75, -1.1, 1.35
        ph = [Photo(k, .85, P(x, yp)) for k, x in zip(("zebra", "cat", "pizza", "zebra"), xs)]
        fr = [photo_frame(ph[0], C.correct, 5)] + [photo_frame(m, C.line, 2.5) for m in ph[1:]]
        title = label("CLIP loss", C.clip, Size.CAPTION).move_to(P(-4.85, 2.85))
        form = math(r"\mathcal{L} = -\log p_{\text{seen}}", Size.LABEL, C.text).next_to(title, DOWN, buff=.22)

        def probs():
            w = path[int(round(T["prog"].get_value() * 499))]
            l_ = L.encoder(*w) @ L.YV.T / L.TAU
            e = np.exp(l_ - l_.max())
            e = np.r_[e, e[0] * T["dup"].get_value() * (1 - T["mask"].get_value())]
            return e / e.sum()

        def bars():
            pr, g = probs(), VGroup()
            for k, (x, v) in enumerate(zip(xs, pr)):
                if k == 3 and T["dup"].get_value() < .02:
                    continue
                hh = max(v * (top - base), .02)
                g.add(Rectangle(width=.5, height=hh, stroke_width=0, fill_color=C.clip, fill_opacity=1).move_to(P(x, base + hh / 2)))
            return g
        bar_g = always_redraw(bars)
        floor = Line(P(xs[0] - .5, base), P(xs[2] + .5, base), color=C.line, stroke_width=Stroke.THIN)
        self.play(T["fade"].animate.set_value(1), T["cards"].animate(rate_func=late(.3)).set_value(1), FadeIn(title), FadeIn(form, rate_func=late(.3)),
                  LaggedStart(*[FadeIn(Group(a, b), shift=.15 * UP) for a, b in zip(ph[:3], fr[:3])], lag_ratio=.15), FadeIn(floor),
                  run_time=1.0)
        self.add(bar_g)
        self.play(T["rise"].animate.set_value(1), run_time=1.1)
        # gradient descent: the ball rolls down, the seen photo takes the probability
        self.play(T["prog"].animate(rate_func=linear).set_value(1), run_time=3.6)
        # the same photo, in another trial of the batch: not a wrong answer, it is masked
        self.at("ignoring", -.1)
        self.play(T["dup"].animate.set_value(1), FadeIn(Group(ph[3], fr[3]), shift=.15 * UP),
                  floor.animate.put_start_and_end_on(P(xs[0] - .5, base), P(xs[3] + .5, base)), run_time=.8)
        self.wait(.25)
        x = CrossMark(.42).move_to(ph[3]).set_z_index(40)
        self.play(T["mask"].animate.set_value(1), FadeIn(x, scale=.5), dim(ph[3], 1, .3), fr[3].animate.set_stroke(opacity=.3), run_time=.7)
        self.land = (land, T)

    def screen(self, r, q, p):
        if not hasattr(r, "mvp"):
            return ORIGIN
        u = r.project(q, p)
        return P(u[0] * config.frame_width / 2, u[1] * config.frame_height / 2)

    # ------------------------------------------------------------------ 3. test time: the vector, and where it points
    def test_time(self):
        # starts in the pause before "At test time" (the trials and their vectors need that time; Adam, 20 Dec)
        self.at("images.", .25)
        land, T = self.land
        self.play(FadeOut(Group(*[m for m in self.mobjects if m is not land])), T["fade"].animate.set_value(0), run_time=.35)
        land.clear_updaters(); self.remove(*self.mobjects)

        # the space: three training images (their true vectors, all about the same length R) and the encoder's
        # answers to 4 trials of one test image. The encoder answers in the normalised frame (targets z-scored).
        R, sig, mu = 3.6, np.array([.85, .85, .5]), np.array([.2, 0., 1.6])     # length, training std and mean
        dirs = {"orchid": (-.75, .85, .5), "flamingo": (.9, -.1, .45), "chicken": (-.45, -.8, .45)}
        raw = {k: R * unit(np.array(v, float)) for k, v in dirs.items()}
        nrm = lambda v: (v - mu) / sig
        rng = np.random.default_rng(4)
        n_t = nrm(R * unit(np.array([.3, .6, .75])))                     # the test image, normalised (never shown)
        trials = .55 * n_t + np.array([[-1.7, .5, .4], [1.6, -1.3, -.3], [-.6, 1.5, .1], [.7, -.7, -.2]])
        avg = trials.mean(0)
        u = mu + sig * avg                                                # normalisation undone
        fin = R * unit(u)                                                 # rescaled to the training mean norm

        sp = self.sp = Space3D(self, P(2.3, -2.2), .88, yaw=-25, spin=4.5, pitch=16)
        for k, v in raw.items():
            sp.arrow(k, nrm(v), TRUE, width=5)
            sp.v[k].to = v
            sp.v[k].light.set_value(.8)
            sp.picture(k, f"things_{k}_seen", 1.0, TRUE)
        for k, t in enumerate(trials):
            sp.arrow(f"t{k}", t, PLAIN)
        self.add(sp)
        frame = {"n": label("normalised space", PLAIN, Size.CAPTION), "r": label("CLIP space", C.text, Size.CAPTION)}
        for m in frame.values():
            m.move_to(P(2.2, 3.15))

        # the vector view: one column per trial, its height is the length of the arrow
        yb, c = -2.55, 2.6 / R
        tv = [np.clip(.5 + .35 * np.r_[t, t, t, t][:, None] + rng.normal(0, .15, (12, 1)), .05, .95) for t in trials]
        colv = lambda vals, x, n: Vol(x, yb + c * n / 2, .22, c * n, .36, PLAIN, rows=12, base=.62, values=vals)
        cols = [colv(v, -6.3 + .55 * k, np.linalg.norm(t)) for k, (v, t) in enumerate(zip(tv, trials))]
        tip = lambda k: sp.proj(trials[k])[0]
        fly = [FadeOut(cols[k].copy(), target_position=tip(k), scale=.15, rate_func=late(.1 * k, .5 + .1 * k)) for k in range(4)]
        # what the columns are (Adam, 20 Dec): one EEG trial of the test image gives one vector of 1024 numbers;
        # in the space it is drawn as an arrow (3 of its 1024 dimensions)
        tl = VGroup(*[label(f"{k + 1}").next_to(cols[k], DOWN, buff=.12) for k in range(4)])
        tl.align_to(P(0, yb - .12), UP)
        cap = VGroup(label("4 EEG trials of one test image", C.text), label("each one: a vector of 1024 numbers"))
        cap.arrange(DOWN, buff=.08, aligned_edge=LEFT).move_to(P(-4.9, 1.45))
        cap2 = label("drawn as an arrow in 3 of its 1024 dimensions", PLAIN).next_to(cap, DOWN, buff=.22).align_to(cap, LEFT)
        self.play(sp.floor.animate(rate_func=late(0, .55)).set_value(1), FadeIn(frame["n"], rate_func=late(0, .4)),
                  *[sp.v[k].grow.animate(rate_func=late(.15, .6)).set_value(1) for k in raw],
                  *[FadeIn(cols[k], shift=.2 * DOWN, rate_func=late(.25 + .1 * k, .55 + .1 * k)) for k in range(4)],
                  FadeIn(tl, rate_func=late(.5)), FadeIn(cap, shift=.1 * DOWN, rate_func=late(.3, .8)), run_time=1.0)
        self.play(*[sp.v[f"t{k}"].grow.animate(rate_func=late(.2 + .1 * k, .6 + .1 * k)).set_value(1) for k in range(4)],
                  *fly, FadeIn(cap2, rate_func=late(0, .4)), run_time=1.3)

        def move(name, new):
            a = sp.v[name]
            a.tip, a.to = sp.at(name).copy(), np.array(new, float)
            a.go.set_value(0)
            return a.go.animate.set_value(1)

        # average the trials: four arrows become one, shorter; four columns become one, shorter
        self.at("average", -.2)
        cavg = colv(np.mean(tv, 0), -5.45, np.linalg.norm(avg))
        cap_avg = VGroup(label("their average", C.text), label("one vector of 1024 numbers")).arrange(DOWN, buff=.08, aligned_edge=LEFT)
        cap_avg.move_to(cap, aligned_edge=LEFT)
        self.play(*[move(f"t{k}", avg) for k in range(4)], *[cl.animate.move_to(cavg).stretch_to_fit_height(cavg.h) for cl in cols],
                  FadeOut(tl), FadeOut(cap2), ReplacementTransform(cap, cap_avg), run_time=.8)
        self.add(cavg); self.remove(*cols)
        for k in (1, 2, 3):
            del sp.v[f"t{k}"]

        # undo the normalisation: the whole frame moves back to CLIP space, and the arrow with it
        self.at("undo", -.15)
        un_vals = np.clip(np.mean(tv, 0) * .5 + .3 + .25 * np.sin(np.arange(12))[:, None], .05, .95)
        cu = colv(un_vals, -5.45, np.linalg.norm(u))
        self.play(*[sp.v[k].go.animate.set_value(1) for k in raw], move("t0", u), Transform(cavg, cu),
                  FadeOut(frame["n"], shift=.15 * UP), FadeIn(frame["r"], shift=.15 * UP), run_time=1.4)

        # rescale: the arrow stretches to the length of the training vectors, the column to the dashed line
        self.at("rescale", -.15)
        ref = DashedLine(P(-6.75, yb + c * R), P(-4.15, yb + c * R), dash_length=.1).set_stroke(C.text, 1.8, .8)
        refl = label("training mean norm", C.text).next_to(ref, UP, buff=.12)
        self.play(Create(ref), FadeIn(refl), *[sp.v[k].light.animate.set_value(1) for k in raw], run_time=.6)
        self.play(move("t0", fin), cavg.animate.stretch_to_fit_height(c * R).align_to(P(0, yb), DOWN), run_time=1.2)
        self.play(*[sp.v[k].light.animate.set_value(.6) for k in raw], run_time=.6)

        # the plain vector, in both views
        self.at("This gives", .1)
        pv = label("plain vector", PLAIN, Size.CAPTION)
        pv.add_updater(lambda m: m.next_to(sp.proj(sp.at("t0"))[0], RIGHT, buff=.2))
        pv2 = label("plain vector", PLAIN, Size.CAPTION).next_to(cavg, DOWN, buff=.25)
        self.play(FadeIn(pv), FadeIn(pv2), FadeOut(cap_avg), Indicate(cavg, color=PLAIN, scale_factor=1.08), run_time=Time.ENTER)
        self.plain = cavg


    # ------------------------------------------------------------------ 4. generate, then score at every depth
    def evaluation(self):
        self.at("We generate", -.1)
        z, sp = self.plain, self.sp
        self.play(FadeOut(Group(*[m for m in self.mobjects if m is not z and m is not sp])), sp.op.animate.set_value(0),
                  z.animate.scale(.62).move_to(P(-6.35, -1.55)), run_time=.6)
        sp.clear_updaters(); self.remove(*[m for m in self.mobjects if m is not z])
        yb, yt, sz = -1.55, 1.55, 1.25
        gen = GeneratorNet(-5.75, yb, .62, shown=False)
        wire = gen.wire(z.get_top() + .02 * UP)
        img = tile("things_jelly_beans_plain", sz, P(-1.75, yb), PLAIN)
        a = arrow(P(-3.05, yb), P(-2.45, yb), C.muted)
        self.play(LaggedStart(*[FadeIn(b_, shift=.15 * RIGHT) for b_ in gen.blocks], lag_ratio=.12), Create(wire[:2]), FadeIn(wire.heads), run_time=.7)
        self.remove(*gen.blocks); self.add(gen)
        self.play(Pass(gen, wire, None, img, "things_jelly_beans_plain"), GrowArrow(a, rate_func=late(.6)), run_time=1.3)

        # the image seen, above; each metric compares the two images at one depth of a frozen network
        seen = tile("things_jelly_beans_seen", sz, P(-1.75, yt), C.correct)
        stages = {}
        for row, yy in (("t", yt), ("b", yb)):
            v1 = Vol(-.05, yy, .3, 1.05, .85, C.frozen, maps=4)
            v2 = Vol(1.95, yy, .42, .7, .6, C.frozen, maps=6)
            v3 = Vol(3.9, yy, .16, 1.15, .3, C.frozen, rows=9)
            wires = VGroup(*[Line(P(-1.1, yy + dy), v1.front(0, .5 + dy * .8)) for dy in (-.35, 0, .35)],
                           *[Line(v1.side(1, v), v2.front(0, .5)) for v in (.15, .5, .85)],
                           *[Line(v2.side(1, v), v3.front(0, v)) for v in (.2, .5, .8)]).set_stroke(C.frozen, 1.1, .5)
            stages[row] = (v1, v2, v3, wires)
        xs = [-1.75, stages["t"][0].get_center()[0], stages["t"][1].get_center()[0], stages["t"][2].get_center()[0]]
        names = ["PixCorr, SSIM", "AlexNet(2)", "AlexNet(5)", "Inception, CLIP|EffNet, SwAV"]
        links, tags = VGroup(), VGroup()
        for k, (x, n_) in enumerate(zip(xs, names)):
            top_ = yt - (sz / 2 + .08 if k == 0 else stages["t"][k - 1].h / 2 + .05)
            bot_ = yb + (sz / 2 + .08 if k == 0 else stages["b"][k - 1].h / 2 + .35)
            t_ = VGroup(*[text(w, Size.LABEL, C.text) for w in n_.split("|")]).arrange(DOWN, buff=.08).move_to(P(x, 0))
            links.add(VGroup(Line(P(x, top_), P(x, t_.get_top()[1] + .1)), Line(P(x, t_.get_bottom()[1] - .1), P(x, bot_)))
                      .set_stroke(C.text, 2, .85))
            tags.add(t_)
        frz = frozen_tag().move_to(P(2.0, 2.75))
        lo = Group(Line(P(-2.4, -3.15), P(2.85, -3.15)).set_stroke(C.line, 2),
                   label("low-level: pixels, edges, colours", C.text).move_to(P(.62, -3.5)))
        lo.add(mosaic("things_jelly_beans_seen", 7, .5).next_to(lo[1], LEFT, buff=.2))
        hi = Group(Line(P(3.25, -3.15), P(4.85, -3.15)).set_stroke(C.line, 2),
                   label("high-level: what it is", C.text).move_to(P(4.45, -3.5)))
        hi.add(tile("things_jelly_beans_seen", .5, ORIGIN, TRUE, 2).next_to(hi[1], LEFT, buff=.2))

        self.at("score", -.2)
        sh = lambda r_: [FadeIn(m, shift=.1 * RIGHT) for m in stages[r_][:3]]
        self.play(FadeIn(seen, shift=.15 * DOWN), *sh("t"), *sh("b"), FadeIn(frz),
                  Create(stages["t"][3], rate_func=late(.3)), Create(stages["b"][3], rate_func=late(.3)), run_time=.9)
        # one pass through both copies, then the links light up from the pixels to the deep features
        self.at("MindEye's", -.2)
        for k in range(4):
            fl = [ShowPassingFlash(stages[r_][3][3 * (k - 1):3 * k].copy().set_stroke(C.text, 2.2, 1), time_width=.8) for r_ in "tb"] if k else []
            br = [FadeIn(lo, shift=.1 * UP)] if k == 2 else [FadeIn(hi, shift=.1 * UP)] if k == 3 else []
            self.play(*fl, Create(links[k]), FadeIn(tags[k], scale=.9), *br, run_time=.36)
        self.gen_img = img

    # ------------------------------------------------------------------ 5. DINOv2 2-way, then the gap
    def gap(self):
        """DINOv2 2-way on a toy example (Adam, 20 Dec: slower, and in 2-D): the images become arrows in DINOv2's space;
        the space stops turning and flattens to a plane, where the two angles are compared; the comparison is then
        repeated with other images (a check when the generated image is nearer its own photo), and the share of checks
        is the 2-way accuracy. The arrows and the checks are an illustration, not measured."""
        self.at("plus an", -.2)
        self.clear()
        dv = [Vol(-6.35, 2.3, .3, 1.0, .8, C.frozen, maps=4), Vol(-5.4, 2.3, .4, .7, .6, C.frozen, maps=6),
              Vol(-4.35, 2.3, .16, 1.1, .3, C.frozen, rows=9)]
        dn = VGroup(label("DINOv2-Large", C.text, Size.CAPTION), frozen_tag()).arrange(RIGHT, buff=.3).move_to(P(-5.3, 1.25))
        dw = VGroup(*[Line(dv[0].side(1, v), dv[1].front(0, .5)) for v in (.2, .5, .8)],
                    *[Line(dv[1].side(1, v), dv[2].front(0, v)) for v in (.2, .5, .8)]).set_stroke(C.frozen, 1.1, .5)
        sp = self.sp = Space(self, P(2.15, -2.55), .95, yaw=-22, spin=4.0, pitch=16)
        deg = lambda a, r=4.2: np.array((r * np.cos(np.radians(a)), 0., r * np.sin(np.radians(a))))
        # the plane of the toy example is x-z: the flattened view shows the true angles
        sp.arrow("gen", deg(72), PLAIN); sp.picture("gen", "things_jelly_beans_plain", 1.1, PLAIN, (.1, .62))
        sp.arrow("seen", deg(50), TRUE); sp.picture("seen", "things_jelly_beans_seen", 1.1, TRUE, (.62, .25))
        others = [("o0", "things_orchid_seen", 148, True), ("o1", "things_flamingo_seen", 18, True),
                  ("o2", "things_chicken_seen", 84, False), ("o3", "things_aircraft_carrier_seen", 160, True)]
        for k, im, a, _ in others:
            sp.arrow(k, deg(a), OTHER)
            sp.picture(k, im, 1.0, OTHER, (-.55, .25) if a > 90 else (.6, .2))
        self.add(sp)
        self.play(LaggedStart(*[FadeIn(v, shift=.1 * RIGHT) for v in dv], lag_ratio=.2), Create(dw), FadeIn(dn),
                  sp.floor.animate(rate_func=late(.2)).set_value(1), run_time=1.0)

        # the generated image and the image seen go through it, and become arrows
        self.at("DINOv2-Large,", -.35)
        ray = lambda: Line(dv[2].front(1, .5), sp.proj((0, 0, 0))[0]).set_stroke(C.text, 2.5, 1)
        names = VGroup(label("generated image", PLAIN), label("its own photo", C.text))
        self.play(ShowPassingFlash(ray(), time_width=.6), sp.v["gen"].grow.animate(rate_func=late(.3)).set_value(1),
                  sp.v["seen"].grow.animate(rate_func=late(.45)).set_value(1), run_time=1.2)
        names[0].add_updater(lambda m: m.next_to(sp.screen("gen"), LEFT, buff=.75).shift(.1 * DOWN).set_opacity(sp.v["gen"].light.get_value()))
        names[1].add_updater(lambda m: m.next_to(sp.screen("seen"), RIGHT, buff=.15).shift(.5 * DOWN))

        # 2-way: the space stops and flattens, the two angles are compared
        self.at("using 2-way", -.3)
        q = VGroup(text("2-way", Size.CAPTION, C.text), label("is the generated image nearer its own photo", C.text),
                   label("than another photo?", C.text)).arrange(DOWN, buff=.08, aligned_edge=LEFT).move_to(P(-4.75, -.05))
        a_seen = sp.arc("gen", "seen", TRUE, r=1.7, fill=.18)
        self.play(*sp.flatten(1.6), sp.v["o0"].grow.animate(rate_func=late(.4)).set_value(1), FadeIn(q, rate_func=late(.3)),
                  FadeIn(names, rate_func=late(.5)), run_time=1.6)
        a_o = sp.arc("gen", "o0", OTHER, r=1.15, fill=.12)
        self.play(a_seen.show.animate.set_value(1), run_time=.6)
        self.play(a_o.show.animate.set_value(1), run_time=.7)
        marks = VGroup()
        slot = lambda k: P(-6.15 + .52 * k, -1.65)
        mk = lambda ok, k: (CheckMark(.34) if ok else CrossMark(.34)).move_to(slot(k))
        m0 = mk(True, 0)
        # the answer, then the same question with other photos, in the pause after "chance is 0.5"
        self.at("chance", -.1)
        self.play(FadeIn(m0, scale=.5), Indicate(names[1], color=C.text, scale_factor=1.06), run_time=.5)
        marks.add(m0)
        # the same question with other photos: mostly a check, sometimes a cross
        prev = ("o0", a_o)
        for j, (k, _, a, ok) in enumerate(others[1:], 1):
            arc_ = sp.arc("gen", k, OTHER, r=1.15, fill=.12)
            self.play(sp.v[prev[0]].light.animate.set_value(0), prev[1].show.animate.set_value(0),
                      sp.v[k].grow.animate.set_value(1), run_time=.45)
            sp.arcs.remove(prev[1])
            m = mk(ok, j)
            self.play(arc_.show.animate.set_value(1), FadeIn(m, scale=.5, rate_func=late(.5)), run_time=.5)
            marks.add(m)
            prev = (k, arc_)
        acc = label("2-way accuracy: the share of checks", C.text).next_to(marks, DOWN, buff=.22).align_to(marks, LEFT)
        self.play(FadeIn(acc, shift=.1 * UP), run_time=.5)

        # chance: answering at random wins half of the pairs
        coins = VGroup(*[(CheckMark(.3) if w else CrossMark(.3)) for w in (1, 0, 0, 1, 1, 0, 1, 0, 1, 0)]).arrange(RIGHT, buff=.12)
        coins.move_to(P(-4.55, -3.2))
        cl = label("random guess: 0.5", C.text).next_to(coins, UP, buff=.15).align_to(coins, LEFT)
        self.play(LaggedStart(*[FadeIn(m, scale=.4) for m in coins], lag_ratio=.12), FadeIn(cl), run_time=1.0)
        self.names = names
        self.results()

    # ------------------------------------------------------------------ 6. the gap: 2-way accuracy, on a scale from 0 to 1
    def results(self):
        """Adam, 20 Dec: the axis starts at 0 (it started at chance, which made 0.636 look small next to 1.0); below
        chance is shaded. Bars grow with their number counting up."""
        self.at("Under this", -.2)
        sp = self.sp
        self.names.clear_updaters()
        self.play(FadeOut(Group(*[m for m in self.mobjects if m is not sp])), sp.op.animate.set_value(0), run_time=.4)
        sp.clear_updaters(); self.remove(*self.mobjects)

        y0, y1 = -2.55, 2.35                          # 0 and 1.0
        ay = lambda v: y0 + v * (y1 - y0)
        xl, xr = -5.4, 5.55
        grid = VGroup(*[Line(P(xl, ay(v)), P(xr, ay(v))).set_stroke(C.line, 1, .3) for v in (.25, .75)])
        base = Line(P(xl, y0), P(xr, y0)).set_stroke(C.line, 2)
        ticks = VGroup(*[text(f"{v:g}" if v in (0, 1) else f"{v:.2f}", Size.LABEL, C.muted).next_to(P(xl, ay(v)), LEFT, buff=.2)
                         for v in (0, .25, .5, .75, 1.0)])
        below = Rectangle(width=xr - xl, height=ay(.5) - y0, stroke_width=0, fill_color=C.surface, fill_opacity=.85)
        below.move_to(P((xl + xr) / 2, (y0 + ay(.5)) / 2)).set_z_index(-2)
        chance = DashedLine(P(xl, ay(.5)), P(xr, ay(.5)), dash_length=.12).set_stroke(C.text, 2.2, .9)
        ceil = DashedLine(P(xl, y1), P(xr, y1), dash_length=.12).set_stroke(C.text, 1.6, .5)
        chl = label("chance 0.5", C.text).next_to(P(xr, ay(.5)), RIGHT, buff=.12)
        ttl = label("DINOv2 2-way accuracy", C.text, Size.CAPTION).move_to(P(.25, 3.35))

        def bar(x, tr, col, w=.42):
            def mk():
                h = max(ay(tr.get_value()) - y0, .02)
                return RoundedRectangle(corner_radius=min(.08, w / 2.5, h / 2.2), width=w, height=h, stroke_width=0,
                                        fill_color=col, fill_opacity=1).move_to(P(x, y0 + h / 2))
            return always_redraw(mk)

        def counter(x, tr, col=C.text, places=3):
            d = number(0, places, Size.CAPTION, col)
            d.add_updater(lambda m: m.set_value(tr.get_value()).next_to(P(x, ay(tr.get_value())), UP, buff=.12))
            return d

        self.play(FadeIn(below), Create(base), Create(chance), FadeIn(chl), FadeIn(ticks), Create(grid, lag_ratio=.1), FadeIn(ttl), run_time=.9)

        # the ceiling: generated from the true CLIP vectors
        self.at("ground-truth", -.2)
        tt = ValueTracker(0)
        tb, tv = bar(-4.35, tt, TRUE, w=.8), counter(-4.35, tt)
        tl = VGroup(label("true CLIP", C.text), label("vector", C.text)).arrange(DOWN, buff=.06).next_to(P(-4.35, y0), DOWN, buff=.2)
        self.add(tb, tv)
        self.play(tt.animate.set_value(1.0), Create(ceil, rate_func=late(.6)), FadeIn(tl), run_time=1.4)
        self.at("at 1 for", -.2)
        self.play(Indicate(tv, color=C.text, scale_factor=1.2), run_time=Time.ENTER)
        self.at("97.5", -.2)
        t1 = VGroup(text("97.5\\%", Size.CAPTION, C.text), label("top-1")).arrange(DOWN, buff=.06).move_to(P(-3.3, ay(.86)))
        self.play(FadeIn(t1, shift=.1 * LEFT), run_time=Time.ENTER)

        # plain EEG: ten subjects, one after the other, all above chance, far below the ceiling
        self.at("Plain EEG", -.2)
        xs = np.linspace(-1.9, 2.15, 10)
        trs = [ValueTracker(0) for _ in SUBJECTS]
        bars = [bar(x, t_, PLAIN) for x, t_ in zip(xs, trs)]
        heads = VGroup(*[Circle(.09, stroke_width=0, fill_color=PLAIN, fill_opacity=1).move_to(P(x, y0 - .3)) for x in xs])
        bl = label("THINGS-EEG2, 10 subjects", C.text).next_to(heads, DOWN, buff=.15)
        self.add(*bars)
        self.play(LaggedStart(*[t_.animate(rate_func=smooth).set_value(v) for t_, v in zip(trs, SUBJECTS)], lag_ratio=.16),
                  LaggedStart(*[FadeIn(h, scale=.4) for h in heads], lag_ratio=.16), FadeIn(bl), run_time=1.6)
        self.at("chance", -.1, n=1)
        self.play(chance.animate.set_stroke(PLAIN, 4), below.animate.set_fill(PLAIN, .16), rate_func=there_and_back, run_time=.9)
        self.add(chance.set_stroke(C.text, 2.2, .9), below.set_fill(C.surface, .85))

        # the mean, then the second dataset
        self.at("averages only", -.2)
        mt = ValueTracker(.5)
        mean = always_redraw(lambda: DashedLine(P(xs[0] - .35, ay(mt.get_value())), P(xs[-1] + .35, ay(mt.get_value())),
                                                dash_length=.08).set_stroke(C.text, 2.5))
        mv = number(.5, 3, Size.CAPTION, C.text)
        mv.add_updater(lambda m: m.set_value(mt.get_value()).next_to(P(xs[-1] + .35, ay(mt.get_value())), RIGHT, buff=.15))
        self.add(mean, mv)
        self.play(mt.animate.set_value(.636), *[b_.animate.set_opacity(.55) for b_ in bars], run_time=1.0)
        self.at("0.633", -.3)
        at_ = ValueTracker(0)
        ab, av = bar(4.25, at_, PLAIN, w=.8), counter(4.25, at_)
        al = label("Alljoined-1", C.text).next_to(P(4.25, y0), DOWN, buff=.2)
        self.add(ab, av)
        self.play(at_.animate.set_value(.633), FadeIn(al), run_time=1.2)

        # the gap: from what EEG gives to what the true vector gives
        g = DoubleArrow(P(5.1, ay(.636)), P(5.1, y1), buff=0, color=C.text, stroke_width=3, tip_length=.2)
        band = Rectangle(width=xr - (-2.4), height=y1 - ay(.636), stroke_width=0, fill_color=PLAIN, fill_opacity=.08)
        band.move_to(P((xr - 2.4) / 2, (y1 + ay(.636)) / 2))
        gl = label("the gap", C.text, Size.CAPTION).next_to(g, RIGHT, buff=.15)
        self.play(GrowFromCenter(g), FadeIn(band), FadeIn(gl), run_time=.8)
