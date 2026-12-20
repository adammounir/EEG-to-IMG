"""Block 7, version 3 (Adam, 20 Dec): Alljoined-1, the encoder pre-trained on THINGS-EEG2, and the gap that remains.
Julien removed the ATM comparison (and subject 8) from the report; this block follows his new text, plus 7.3 on the
encoder pre-training.

Numbers (report, Table 1 and Sec. 4.4 to 4.5; results/combine-datasets and results/transfer-eeg1 on the julien branch):
    Alljoined-1, DINOv2 2-way on the generated images: plain 0.633, THINGS-EEG2 MLP as is 0.612, fine-tuned on 768
    pairs 0.664, new MLP from scratch 0.711, snapping 0.712; 7 of 8 MindEye metrics better for all 3 seeds.
    Encoder, top-1 among the 192 Alljoined-1 test images: from scratch 1.9 %, pre-trained on THINGS-EEG2 then
    fine-tuned 2.7 %, both datasets mixed 0.6 % (chance 1/192 = 0.5 %).
    THINGS-EEG2: top-1 20.0 % in CLIP space; CLIP 2-way 0.934 for the vectors, 0.758 for their images; a DINOv2
    encoder: retrieval 16.1 -> 34.2 %, Inception 2-way of the images 0.645 -> 0.632.
Where the points stand on the sheet, and which cells light, are illustrations.

Cues: Adam's recording of 20 Dec (clips 7.1 to 7.4), Whisper word times in cues/07_alljoined_gap_adam.json; cue
phrases are written as Whisper hears them ("2.7%", "DynoV2"). PROVISIONAL = True falls back to an even pace on TEXT.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from viz import *  # noqa: E402,F403
from viz import Manifold, Ladder, Tally, MetricChart, method_key, KEY_PM, number, wall_fill  # noqa: E402
from nets import photos  # noqa: E402
from provisional import Voice  # noqa: E402
from elastic import Elastic  # noqa: E402

PROVISIONAL = False
TEXT = """Next, we test a second headset, Alljoined-1. Zero-shot, the THINGS-EEG2 MLP drops to 0.612, and fine-tuning it
on 768 pairs reaches only 0.664, showing that the MLP adapts to its own encoder. (beat) Training a new MLP from scratch
on those same 768 pairs reaches 0.711, matching snapping at 0.712 and improving 7 of 8 MindEye metrics across all 3
seeds, though this ranking should be confirmed on fresh data. (beat) The encoder, by contrast, does gain from the
larger dataset. Pre-trained on THINGS-EEG2 and fine-tuned on Alljoined-1, it raises top-1 retrieval among the 192 test
images from 1.9 to 2.7 percent, whereas training on both datasets mixed together stayed at chance. (beat) Still, most
of the gap remains. Top-1 is 20.0%, and vectors drop from 0.93 in CLIP space to 0.76 once rendered, likely because
they stay off the real embedding manifold. For the same reason, a DINOv2 encoder doubles retrieval to 34.2% without
improving translated images: encoders must be evaluated on generated images too."""
LENGTH = 92.0
DINO = interpolate_color(ManimColor(C.cnn), WHITE, .3)   # the DINOv2 blue, lifted so it reads on the orange sheet


class B7V3(Elastic, Voice):
    BLOCK = "07_alljoined_gap_adam"
    PROVISIONAL, TEXT, LENGTH = PROVISIONAL, TEXT, LENGTH

    def construct(self):
        self.headset()
        self.transfer()
        self.scratch()
        self.pretrain()
        self.gap()
        self.finish()

    def clear_all(self, run=.5, keep=()):
        """Everything goes but the colour key (and ``keep``)."""
        k = [getattr(self, "key", None), *keep]
        out = [m for m in self.mobjects if m not in k]
        self.play(FadeOut(Group(*out)), run_time=run)
        self.remove(*out)

    # ------------------------------------------------------------------ a second headset
    def headset(self):
        brain = brain3d(self, 3.4, P(-3.6, .2), yaw=-70)
        wall = Wall(6, 8, 5.0, P(3.3, .3), dataset="alljoined", seed=2)
        wall.show(np.zeros(wall.n))
        name = text("Alljoined-1", Size.SECTION).move_to(P(0, 3.05))
        sub = label("another headset, 64 electrodes", C.text, Size.CAPTION).move_to(P(-3.6, -2.2))
        sub2 = label("everyday photos", C.text, Size.CAPTION).move_to(P(3.3, -2.2))
        self.add(wall)
        self.play(FadeIn(brain), FadeIn(name, shift=.2 * DOWN), Wave(wall), run_time=1.6)
        self.at("headset", -.2)
        self.play(FadeIn(sub), FadeIn(sub2), run_time=Time.ENTER)

    # ------------------------------------------------------------------ 7.1 the THINGS-EEG2 MLP on another encoder
    def row(self, y, dataset, seed, name):
        """One pipeline: its images, its encoder (trained on that dataset), the plain vector, and a place for an MLP."""
        wall = Wall(4, 5, 1.25, P(-6.35, y), dataset=dataset, seed=seed)
        wall.show(np.ones(wall.n))
        enc = EncoderNet(-5.35, y, .36, seed=seed)
        z = column(PLAIN, -3.25, y, .5, seed=seed + 40)
        fan = enc.fan(z)
        lab = label(name, C.text, Size.CAPTION).next_to(wall, UP, buff=.15).align_to(wall, LEFT)
        e_lab = label("its encoder", PLAIN).next_to(enc, DOWN, buff=.18)
        return Group(wall, enc, z, fan, lab, e_lab), enc, z

    def transfer(self):
        """Adam, 20 Dec: the pipelines drawn, so that it is clear what was tried and with which data. Top: THINGS-EEG2,
        its encoder and the MLP trained behind it. Bottom: Alljoined-1 and its own encoder; the THINGS-EEG2 MLP is
        plugged in as it is (frozen), then fine-tuned on 768 Alljoined-1 pairs (its weights move). Right: DINOv2 2-way of
        the images generated for Alljoined-1."""
        self.at("Zero-shot", -.5)
        self.clear_all()
        yt, yb = 1.85, -1.45
        top, enc_t, z_t = self.row(yt, "things", 12, "THINGS-EEG2")
        bot, enc_b, z_b = self.row(yb, "alljoined", 4, "Alljoined-1")
        m_top = MLPNet(-2.75, -1.25, yt, 1.15, layers=(5, 7, 7, 5), seed=3)
        m_top.style()
        mt_lab = label("MLP, THINGS-EEG2 pairs", MLP).next_to(m_top, DOWN, buff=.18)
        slot = DashedVMobject(RoundedRectangle(width=1.9, height=1.6, corner_radius=.12).set_stroke(C.line, 2), num_dashes=40).move_to(P(-2.0, yb))
        out = VGroup(arrow(P(-.9, yb), P(-.25, yb), C.muted), label("SDXL-Turbo, images", C.muted).move_to(P(.65, yb + .35)))
        T = self.T_ = Tally(P(4.0, .35), cell=.17, gap=.045)
        cnt = self.cnt = T.counter(PLAIN).move_to(P(4.0, -1.45))
        cap = label("DINOv2 2-way, Alljoined-1 images", C.muted).next_to(T.cells, UP, buff=.18)
        self.key = method_key(KEY_PM, P(3.6, -3.72))
        self.play(FadeIn(top, lag_ratio=.1), FadeIn(m_top), FadeIn(mt_lab), run_time=.8)
        self.play(FadeIn(bot, lag_ratio=.1), Create(slot), FadeIn(out), FadeIn(T.cells, lag_ratio=.002), FadeIn(cap),
                  Create(T.chance_line), FadeIn(T.chance_lab), FadeIn(self.key), run_time=.9)
        self.play(*T.win(.5, C.line, run_time=.3), FadeIn(cnt), run_time=.3)
        self.play(*T.win(.633, PLAIN, run_time=.45), run_time=.45)
        # zero-shot: the THINGS-EEG2 MLP moves down, as it is, behind the Alljoined-1 encoder
        mlp = self.mlp = MLPNet(-2.75, -1.25, yb, 1.15, layers=(5, 7, 7, 5), seed=3)
        ice = frozen_tag().next_to(slot, DOWN, buff=.12)
        as_is = label("as it is", C.text).next_to(slot, UP, buff=.12)
        self.at("MLP drops", -.3)
        self.play(TransformFromCopy(m_top, mlp), FadeOut(slot), FadeIn(ice), FadeIn(as_is), run_time=1.0)
        self.remove(*mlp.get_family()); self.add(mlp)
        mlp.live()
        w_in = mlp.wires(z_b, "in")
        k0, k1 = T.k(.612), T.k(.633)
        self.at("0.612", -.4)
        self.play(Create(w_in), mlp.clock.animate(rate_func=linear).set_value(1.1), *T.recolor(100, k0, MLP), *T.recolor(k0, k1, C.surface),
                  T.score.animate.set_value(.612), cnt.animate.set_color(MLP), run_time=1.0)
        T.lit = k0
        lost = T.outline(k0, k1, PLAIN)
        self.play(Create(lost), run_time=.4)
        # fine-tuned: 768 Alljoined-1 pairs flow into it, its weights move
        pairs = Group(*[Group(column(PLAIN, -.12, 0, .22, seed=60 + k, rows=8), column(TRUE, .12, 0, .22, seed=80 + k, rows=8))
                        .shift(k * P(.12, .09)) for k in range(5)]).move_to(P(-2.0, -3.25))
        p_lab = label("768 Alljoined-1 pairs", C.text).next_to(pairs, RIGHT, buff=.25)
        tune = label("fine-tuned", C.text).move_to(as_is)
        self.at("fine-tuning", -.3)
        self.play(FadeIn(pairs, shift=.2 * UP), FadeIn(p_lab), FadeOut(ice), ReplacementTransform(as_is, tune), run_time=.7)
        flow = [p.copy() for p in pairs]
        self.play(*[f_.animate(rate_func=late(.12 * k, .55 + .1 * k)).move_to(mlp.get_center()).scale(.3).set_opacity(0) for k, f_ in enumerate(flow)],
                  mlp.learn.animate.set_value(1), mlp.train.animate(rate_func=linear).set_value(6), run_time=1.4)
        self.remove(*flow)
        self.at("0.664", -.4)
        mlp.clock.set_value(-.2)
        self.play(mlp.clock.animate(rate_func=linear).set_value(1.1), *T.win(.664, MLP, run_time=.8), FadeOut(lost), run_time=.9)
        # each MLP learns the errors of its own encoder: the THINGS-EEG2 pair belongs together, this one does not
        own = curved(enc_t.get_top() + .1 * UP, m_top.get_top() + .1 * UP, -PI / 3, C.text, Stroke.NORMAL)
        own_l = label("learned on this encoder's errors", C.text).next_to(own, UP, buff=.05)
        cross = CrossMark(.36).move_to((enc_b.get_right() + mlp.get_left()) / 2 + .95 * UP)
        self.at("adapts", -.3)
        self.play(Create(own), FadeIn(own_l), FadeIn(cross, scale=.5), run_time=.9)
        self.tested = [("THINGS-EEG2 MLP, as it is", .612), ("fine-tuned", .664)]
        self.parts7 = dict(top=top, m_top=m_top, mt_lab=mt_lab, bot=bot, out=out, mlp=mlp, w_in=w_in, pairs=pairs, p_lab=p_lab,
                           tune=tune, own=own, own_l=own_l, cross=cross, z_b=z_b)
        self.tally = VGroup(T, cnt, cap, T.chance_line, T.chance_lab)

    # ------------------------------------------------------------------ 7.2 a new MLP, from scratch
    def scratch(self):
        T, cnt, q = self.T_, self.cnt, self.parts7
        mlp = q["mlp"]
        new = MLPNet(-2.75, -1.25, -1.45, 1.15, layers=(5, 7, 7, 5), seed=11)
        fresh = label("new MLP, from scratch", C.text).move_to(q["tune"])
        self.at("scratch", -.3)
        self.play(FadeOut(mlp), FadeOut(q["w_in"]), FadeOut(q["cross"]), FadeOut(q["own"]), FadeOut(q["own_l"]),
                  q["top"].animate.set_opacity(.25), q["m_top"].animate.set_opacity(.25), q["mt_lab"].animate.set_opacity(.25),
                  *new.build(), ReplacementTransform(q["tune"], fresh), run_time=1.0)
        self.remove(*new.get_family()); self.add(new)
        new.live()
        flow = [p.copy() for p in q["pairs"]]
        self.at("768", -.3, n=1)
        self.play(*[f_.animate(rate_func=late(.12 * k, .55 + .1 * k)).move_to(new.get_center()).scale(.3).set_opacity(0) for k, f_ in enumerate(flow)],
                  new.learn.animate.set_value(1), new.train.animate(rate_func=linear).set_value(6), Create(new.wires(q["z_b"], "in")), run_time=1.3)
        self.remove(*flow)
        self.at("0.711", -.5)
        self.play(*T.win(.711, MLP, run_time=1.0), new.clock.animate(rate_func=linear).set_value(1.1), run_time=1.0)
        # snapping, from block 6: one cell more
        ks = T.k(.712)
        sn = T.outline(ks - 1, ks, SNAP)
        sl = VGroup(label("snapping", SNAP, Size.CAPTION), number(.712, 3, Size.CAPTION, SNAP)).arrange(RIGHT, buff=.15)
        sl.next_to(cnt, DOWN, buff=.2)
        self.at("matching", -.2)
        self.play(Create(sn), FadeIn(sl, shift=.1 * UP), run_time=.8)

        # metric by metric (viz.MetricChart): plain -> new MLP, Alljoined-1, 3 seeds; 7 of 8 better, all but PixCorr
        ch = MetricChart("alljoined", P(-.55, -.4), image="alljoined_a1_seen", word="a bedroom")
        src = source("Alljoined-1, 3 seeds", P(0, 3.5))
        self.at("improving", -.6)
        self.clear_all(.5)
        self.play(*ch.build(), FadeIn(src), *ch.place("plain", PLAIN), run_time=1.1)
        up = [1, 2, 3, 4, 5, 6, 7]
        self.play(LaggedStart(*[AnimationGroup(*ch.go("plain", "mlp", MLP, [i]), *ch.verdict(i, "check", MLP)) for i in up], lag_ratio=.14),
                  *ch.go("plain", "mlp", MLP, [0]), *ch.verdict(0, "same", C.muted), run_time=1.6)
        seeds = VGroup(*[Dot(P(-5.3 + .32 * i, -3.72), .085, color=C.line) for i in range(3)])
        s_lab = label("better in all 3 seeds", C.text).next_to(seeds, RIGHT, buff=.2)
        self.at("seeds", -.6)
        self.play(FadeIn(seeds), FadeIn(s_lab), LaggedStart(*[d.animate.set_color(MLP).scale(1.25) for d in seeds], lag_ratio=.25), run_time=.9)

        # the caveat, on a clean card (Adam, 20 Dec): no validation images were left to compare these variants
        self.at("Though", -.2)
        self.clear_all(.6)
        title = text("To confirm on fresh data", Size.SECTION, C.text)
        rule = Line(LEFT, RIGHT).set_stroke(MLP, 3).set_width(title.width * .55)
        sub = VGroup(label("no validation images were left to compare these variants,", C.muted, Size.CAPTION),
                     label("and the new MLP was tried last", C.muted, Size.CAPTION)).arrange(DOWN, buff=.1)
        card = VGroup(title, rule, sub).arrange(DOWN, buff=.35).move_to(P(0, .35))
        ghost = Wall(3, 14, 9.0, P(0, -2.55), dataset="alljoined", seed=31)
        ghost.show(np.ones(ghost.n), light=np.full(ghost.n, .22))
        self.add(ghost)
        self.play(FadeIn(title, shift=.15 * UP), GrowFromCenter(rule), Wave(ghost), run_time=1.0)
        self.play(FadeIn(sub, shift=.1 * UP), run_time=.7)

    # ------------------------------------------------------------------ 7.3 the encoder learns from more data
    def pretrain(self):
        self.at("by contrast", -.6)
        self.clear_all()
        enc = EncoderNet(-1.85, .55, .62, seed=5)
        things = Wall(8, 10, 3.0, P(-5.15, 1.55), seed=12)
        aj = Wall(3, 6, 1.75, P(-5.15, -1.55), dataset="alljoined", seed=4)
        for w in (things, aj):
            w.show(np.zeros(w.n))
        t_lab = label("THINGS-EEG2", C.text, Size.CAPTION).next_to(things.im, UP, buff=.15)
        a_lab = label("Alljoined-1", C.text, Size.CAPTION).next_to(aj.im, UP, buff=.15)
        test = Wall(12, 16, 3.6, P(4.6, .75), dataset="alljoined", seed=9)
        test.show(np.zeros(test.n))
        te_lab = label("192 test images", C.text, Size.CAPTION).next_to(test.im, UP, buff=.15)
        cnt = number(0, 1, Size.SECTION, PLAIN, unit_=r"\%").move_to(P(4.6, -2.15))
        c_lab = label("top-1 retrieval", C.muted, Size.CAPTION).next_to(cnt, DOWN, buff=.15)
        tr = ValueTracker(0)
        cnt.add_updater(lambda m: m.set_value(tr.get_value()))
        self.add(things, aj)
        self.play(*enc.build(), Wave(things), FadeIn(t_lab), run_time=1.3)

        def stream(wall, color, n=26, seed=0):
            """Photos (as light) run from a wall into the encoder."""
            rng = np.random.default_rng(seed)
            g = VGroup()
            for j in range(n):
                a = wall.pos(int(rng.integers(wall.n)))
                b = enc.c0.get_center() + P(0, rng.uniform(-.45, .45))
                g.add(Line(a, b).set_stroke(color, 2.2, 1))
            return [ShowPassingFlash(l_, time_width=.35, rate_func=late(.6 * j / n, .6 * j / n + .4)) for j, l_ in enumerate(g)]

        wins = enc.windows(C.text)
        self.add(wins)
        self.at("Pre-trained", -.2)
        enc.clock.set_value(0)
        self.play(*stream(things, C.text), enc.clock.animate(rate_func=linear).set_value(3.46), run_time=1.6)
        self.at("fine-tuned", -.2)
        enc.clock.set_value(0)
        self.play(Wave(aj), FadeIn(a_lab), run_time=.6)
        self.play(*stream(aj, PLAIN, 14, 3), enc.clock.animate(rate_func=linear).set_value(3.46), run_time=1.3)
        self.remove(wins)
        # retrieval among the 192 test images: from scratch, then pre-trained
        self.add(test)
        self.at("192", -.3)
        self.play(Wave(test), FadeIn(te_lab), run_time=.9)
        order = np.random.default_rng(21).permutation(test.n)
        l1, f1 = wall_fill(test, 4, PLAIN, order)           # 1.9 % of 192 = 3.6
        l2, f2 = wall_fill(test, 5, C.text, order)          # 2.7 % of 192 = 5.2
        l0, f0 = wall_fill(test, 1, C.muted, order[[0]])    # 0.6 % of 192 = 1.1
        dim_ = lambda w, l: UpdateFromAlphaFunc(w, lambda m, a, l=l: m.show(np.ones(m.n), light=1 + (l - 1) * a))
        scratch_l = label("from scratch", PLAIN, Size.CAPTION).next_to(c_lab, DOWN, buff=.1)
        self.at("1.9", -.4)
        self.play(dim_(test, l1), Create(f1), FadeIn(cnt), FadeIn(c_lab), tr.animate.set_value(1.9), run_time=1.0)
        self.at("2.7%", -.4)
        self.play(UpdateFromAlphaFunc(test, lambda m, a: m.show(np.ones(m.n), light=l1 + (l2 - l1) * a)),
                  ReplacementTransform(f1, f2[:4]), Create(f2[4]), tr.animate.set_value(2.7), cnt.animate.set_color(C.text),
                  Indicate(enc, color=C.text, scale_factor=1.04), run_time=1.0)
        # both datasets mixed together: back to chance
        self.at("mixed", -.3)
        mix = aj.im.copy()
        self.play(things.im.animate.move_to(P(-5.15, .1)).scale(.86), aj.im.animate.move_to(P(-5.15, .1)).scale(1.4).set_opacity(.55),
                  FadeOut(t_lab), FadeOut(a_lab), run_time=.9)
        ch = label("chance 0.5\\%", C.muted, Size.CAPTION).next_to(cnt, RIGHT, buff=.35)
        self.at("chance", -.5)
        wins = enc.windows(C.muted)
        self.add(wins)
        enc.clock.set_value(0)
        self.play(enc.clock.animate(rate_func=linear).set_value(3.46),
                  UpdateFromAlphaFunc(test, lambda m, a: m.show(np.ones(m.n), light=l2 + (l0 - l2) * a)),
                  FadeOut(f2), Create(f0), tr.animate.set_value(.6), cnt.animate.set_color(C.muted), FadeIn(ch), run_time=1.2)
        self.remove(wins)
        del mix

    def source_icon(self, center, title, sub, color, kind="mlp"):
        """Where a number comes from, drawn small: the networks that made it, and two words."""
        c = np.array(center, float)
        if kind == "mlp":
            net = Group(EncoderNet(c[0] - 1.15, c[1], .2, seed=5), MLPNet(c[0] + .05, c[0] + .75, c[1], .5, layers=(4, 5, 5, 4), seed=3, r=.035))
            net[1].style()
        elif kind == "gen":
            net = GeneratorNet(c[0] - .9, c[1], .3, shown=False)
            net = Group(*net.blocks) if hasattr(net, "blocks") else net
        else:
            net = Group(EncoderNet(c[0] - .8, c[1], .2, seed=9))
        t_ = VGroup(label(title, color), label(sub, C.muted).scale(.85)).arrange(DOWN, buff=.05)
        t_.next_to(net, DOWN, buff=.12)
        g = Group(net, t_)
        g.anchor = lambda: net.get_right() + .1 * RIGHT
        return g

    def beams(self, icon, pts, color, op):
        """Dashed lines from an icon to the points of the manifold it made."""
        mf = self.mf

        def mk():
            g = VGroup()
            o = op.get_value()
            if o <= .01:
                return g
            for p in pts:
                if p.show.get_value() < .05:
                    continue
                q = mf.proj(mf.where(p)[0])[0]
                g.add(DashedLine(icon.anchor(), q, dash_length=.09).set_stroke(color, 1.6, .55 * o * p.show.get_value()))
            return g
        return always_redraw(mk)

    # ------------------------------------------------------------------ 7.4 the gap that remains, and why
    def gap(self):
        self.at("Still", -.2)
        self.clear_all()
        # top-1 in CLIP space, THINGS-EEG2: one test image in five
        wall = Wall(5, 40, 11.6, P(0, 2.55), seed=7)
        wall.show(np.zeros(wall.n))
        order = np.random.default_rng(9).permutation(wall.n)
        light, fr = wall_fill(wall, 40, MLP, order)
        t1 = number(0, 1, Size.SECTION, MLP, unit_=r"\%").move_to(P(-4.6, .85))
        t1_lab = label("top-1, THINGS-EEG2", C.muted, Size.CAPTION).next_to(t1, DOWN, buff=.12)
        tr = ValueTracker(0)
        t1.add_updater(lambda m: m.set_value(tr.get_value()))
        self.add(wall)
        self.play(Wave(wall), run_time=.8)
        self.at("Top-1", -.3, n=1)
        self.add(t1)                                   # no fade: its digits change in the same animation
        # where this number comes from (Adam, 20 Dec): the corrected vectors, compared with the 200 test images in CLIP space
        s_vec = self.source_icon(P(-4.6, -1.15), "corrected vectors", "EEG, encoder, then MLP", MLP)
        self.play(UpdateFromAlphaFunc(wall, lambda m, a: m.show(np.ones(m.n), light=1 + (light - 1) * a)), Create(fr),
                  FadeIn(t1_lab), tr.animate.set_value(20.0), FadeIn(s_vec, shift=.1 * UP), run_time=1.2)

        # the vectors and the real ones: a sheet where the vectors of real photos lie
        # Adam, 20 Dec: fewer photos, steeper relief, a closer camera
        steep = lambda u, v: 1.9 * np.sin(.9 * u + .4) * np.cos(.75 * v - .2) + 1.1 * np.exp(-((u + 1.2) ** 2 + (v - 1.4) ** 2) / .7)
        mf = self.mf = Manifold(self, P(-.1, -2.15), 1.2, yaw=-30, spin=1.4, pitch=22, h=steep)
        names = ["flamingo", "jelly_beans", "orchid", "bullet"]
        spots = [(-2.1, -1.3), (-.4, -2.2), (1.5, -1.5), (-2.2, 1.0)]
        land = [(-1.5, -.7), (.3, -1.6), (1.0, -.8), (-1.5, .4)]
        for n_, (u, v) in zip(names, spots):
            mf.photo(f"things_{n_}_seen", u, v, .72)
        pts = []
        for (u, v), (lu, lv) in zip(spots, land):
            p = mf.point(u + .25, v + .2, 2.3, r=.13)
            p.slide = np.array((lu - u - .25, lv - v - .2))
            pts.append(p)
        gens = [mf.photo(f"things_{n_}_mlp", lu, lv, .66, frame=MLP) for n_, (lu, lv) in zip(names, land)]
        for g in gens:
            g.light.set_value(0)
        # the scores of the vectors, then of their images
        two_lines = lambda a, b: VGroup(label(a, C.muted, Size.CAPTION), label(b, C.muted, Size.CAPTION)).arrange(DOWN, buff=.05)
        vv = number(.93, 2, Size.SECTION, MLP).move_to(P(5.6, -.35))
        v_lab = two_lines("CLIP 2-way,", "vectors").next_to(vv, DOWN, buff=.12)
        iv = number(.76, 2, Size.SECTION, MLP).move_to(P(5.6, -2.05))
        i_lab = two_lines("CLIP 2-way,", "their images").next_to(iv, DOWN, buff=.12)
        self.at("vectors", -.2)
        t1.clear_updaters()
        sheet_l = label("where the CLIP vectors of real photos lie", C.image).move_to(P(.4, 3.45))
        self.play(FadeOut(wall), FadeOut(fr), VGroup(t1, t1_lab).animate.scale(.8).move_to(P(-5.6, 3.1)),
                  s_vec.animate.move_to(P(-5.3, 1.2)), run_time=.6)
        self.add(mf)
        self.play(mf.sheet.animate.set_value(1), FadeIn(sheet_l, rate_func=late(.4)), run_time=1.6)
        o_vec = ValueTracker(0)
        b_vec = self.beams(s_vec, pts, MLP, o_vec)
        self.add(b_vec)
        self.play(LaggedStart(*[p.show.animate.set_value(1) for p in pts], lag_ratio=.12), o_vec.animate.set_value(1),
                  FadeIn(vv), FadeIn(v_lab), run_time=1.0)
        s_gen = self.source_icon(P(-5.3, -1.2), "SDXL-Turbo", "renders the vectors", C.text, kind="gen")
        o_gen = ValueTracker(0)
        b_gen = self.beams(s_gen, pts, C.text, o_gen)
        self.add(b_gen)
        # rendered: the generator can only make real-looking images, so each point falls onto the sheet, off its photo
        self.at("rendered", -.6)
        self.play(FadeIn(s_gen, shift=.1 * UP), o_gen.animate.set_value(1), o_vec.animate.set_value(.3), run_time=.5)
        self.play(*[p.drop.animate.set_value(1) for p in pts], *[g.light.animate(rate_func=late(.6)).set_value(1) for g in gens],
                  FadeIn(iv, rate_func=late(.5)), FadeIn(i_lab, rate_func=late(.5)), run_time=1.6)
        self.play(o_gen.animate.set_value(0), o_vec.animate.set_value(0), run_time=.4)
        for p in pts:
            p.light.set_value(0)
        # the reason: the points floated above the sheet
        self.at("manifold", -.5)
        for p in pts:
            p.drop.set_value(0); p.light.set_value(.5)
        self.play(mf.glow.animate(rate_func=there_and_back).set_value(1), run_time=1.0)

        # a DINOv2 encoder: nearer its own photos (retrieval doubles), still above the sheet
        dpts = []
        for (u, v), (lu, lv) in zip(spots, land):
            p = mf.point(u + .1, v + .08, 1.8, color=DINO, r=.15, ring=C.text)
            p.slide = np.array((lu - u - .1, lv - v - .08)) * .9
            dpts.append(p)
        rv = number(16.1, 1, Size.SECTION, DINO, unit_=r"\%").move_to(P(5.6, 1.05))
        r_lab = label("retrieval, top-1", C.muted, Size.CAPTION).next_to(rv, DOWN, buff=.12)
        rt = ValueTracker(16.1)
        rv.add_updater(lambda m: m.set_value(rt.get_value()))
        self.at("DynoV2", -.3)
        s_dino = self.source_icon(P(-5.2, 1.2), "our encoder, DINOv2 targets", "translated into CLIP", DINO, kind="enc")
        o_d = ValueTracker(0)
        b_d = self.beams(s_dino, dpts, DINO, o_d)
        self.add(b_d)
        self.play(FadeOut(vv), FadeOut(v_lab), FadeOut(t1), FadeOut(t1_lab), FadeOut(s_vec), FadeIn(s_dino, rate_func=late(.4)),
                  *[p.show.animate.set_value(0) for p in pts], *[g.light.animate.set_value(.25) for g in gens],
                  FadeIn(rv), FadeIn(r_lab), iv.animate.move_to(P(5.6, -1.75)), run_time=.7)
        o_d.set_value(1)
        i_lab.add_updater(lambda m: m.next_to(iv, DOWN, buff=.12))
        self.at("doubles", -.3)
        self.play(LaggedStart(*[p.show.animate.set_value(1) for p in dpts], lag_ratio=.1), rt.animate.set_value(34.2), run_time=1.2)
        # its images: no better
        inc = number(.645, 3, Size.SECTION, PLAIN).move_to(P(5.6, -1.75))
        i2_lab = two_lines("Inception 2-way,", "images").next_to(inc, DOWN, buff=.12)
        it = ValueTracker(.645)
        inc.add_updater(lambda m: m.set_value(it.get_value()))
        self.at("without", -.3)
        self.play(FadeOut(iv), FadeOut(i_lab), FadeIn(inc), FadeIn(i2_lab), FadeIn(s_gen), o_d.animate.set_value(.3), run_time=.4)
        self.play(*[p.drop.animate.set_value(1) for p in dpts], it.animate.set_value(.632), inc.animate.set_color(DINO), run_time=1.3)
        self.play(o_d.animate.set_value(0), run_time=.3)
        # the lesson: judge the encoders on the images they give
        self.at("evaluated", -.3)
        self.play(*[g.light.animate.set_value(1) for g in gens], *[p.light.animate.set_value(0) for p in dpts], run_time=.6)
        self.play(mf.cs.animate(rate_func=there_and_back).set_value(.97), Indicate(Group(inc, i2_lab), color=C.text, scale_factor=1.06),
                  run_time=1.2)
