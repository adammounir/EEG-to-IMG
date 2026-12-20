"""Block 7 (Adam): Alljoined-1, the comparison with ATM, and the gap that remains.

Numbers: report Table 1 (Alljoined-1, 3 seeds; THINGS-EEG2 subject 8 against ATM), Sec. 4.5 and Discussion.
Images: report Figure 2, Alljoined-1, first seed. Each chart has its card: what is compared and on which data.
On the ATM chart each metric goes from chance to the true embedding (THINGS-EEG2 rows of Table 1), so that up is
always better. The blurred photo stands for the blurry image ATM decodes from EEG; the curve of real vectors is an
illustration.
"""
import sys
from pathlib import Path

from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from results_kit import *  # noqa: E402,F403
from elastic import Elastic  # noqa: E402

CARD, SRC = P(-4.85, 2.0), P(-4.85, 3.45)
# subject 8 (Table 1): ATM, ATM with the NICE encoder, ours (MLP 162k); chance and true embedding of THINGS-EEG2
ATM = [("PixCorr", .160, .142, .110, .052, .245), ("SSIM", .345, .276, .284, .279, .350),
       ("Alex(2)", .776, .739, .770, .5, .931), ("Alex(5)", .866, .832, .875, .5, .991),
       ("Incep", .734, .659, .740, .5, .999), ("CLIP", .786, .722, .769, .5, 1.0),
       ("SwAV", .582, .612, .563, .696, .267)]
ATM_C, NICE_C = "#C9D0D8", "#6B7580"
# Alljoined-1, 3 seeds (Table 1): name, plain, MLP 768 pairs, chance, true embedding
AJ = [("PixCorr", .066, .067, .033, .214), ("SSIM", .234, .265, .220, .281), ("Alex(2)", .641, .689, .5, .920),
      ("Alex(5)", .701, .777, .5, .981), ("Incep", .623, .691, .5, .996), ("CLIP", .647, .714, .5, .999),
      ("Eff", .946, .918, .979, .425), ("SwAV", .567, .556, .637, .244)]


class B7Alljoined(Elastic, Sync):
    BLOCK = "07_alljoined_gap_adam"

    def construct(self):
        self.headset()
        self.transfer()
        self.metrics()
        self.atm()
        self.gap()
        self.finish()

    def clear_all(self, run=Time.FAST):
        self.play(FadeOut(Group(*self.mobjects)), run_time=run)
        self.clear()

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

    # ------------------------------------------------------------------ the THINGS-EEG2 MLP does not transfer; a new one does
    def make_dino(self):
        src = source("Alljoined-1, 3 encoder seeds", SRC)
        card = image_card(CARD, "DINOv2-Large", gen="alljoined_a1_mlp", seen="alljoined_a1_seen", s=.9, sub="2-way, chance 0.5")
        ch = HChart(.5, .8, -.4, 6.2, -2.75, [.5, .6, .7, .8])
        plain_line = DashedLine(P(ch.ax(.633)[0], -2.75), P(ch.ax(.633)[0], 1.35), color=PLAIN, stroke_width=2, dash_length=.07)
        r_p = ch.row("plain", .633, .95, PLAIN)
        r_z = ch.row("THINGS MLP, as is", .612, .25, MLP)
        r_f = ch.row("fine-tuned, 768 pairs", .664, -.45, MLP)
        r_n = ch.row("new MLP, 768 pairs", .711, -1.15, MLP)
        r_s = ch.row("snapping", .712, -1.85, SNAP)
        for r in (r_z, r_f):
            r.bar.set_fill(opacity=0).set_stroke(MLP, 3)
        return src, card, ch, plain_line, r_p, r_z, r_f, r_n, r_s

    def transfer(self):
        src, card, ch, plain_line, r_p, r_z, r_f, r_n, r_s = self.make_dino()
        self.at("Zero", -.3)
        self.clear_all(.5)
        self.play(FadeIn(src), FadeIn(card), FadeIn(ch.base), *show_row(r_p), run_time=1.0)
        self.play(Create(plain_line), run_time=.5)
        self.at("0.61", -.4)
        self.play(*show_row(r_z), run_time=Time.ENTER)
        self.at("0.66", -.4)
        self.play(*show_row(r_f), run_time=Time.ENTER)
        # each MLP learns the errors of its own encoder: the encoder and its MLP, a pair
        enc = EncoderNet(-6.6, -2.75, .3)
        mlp = MLPNet(-4.55, -3.65, -2.75, .9, layers=(4, 6, 6, 4), r=.05)
        mlp.style()
        link = curved(P(-5.4, -2.25), P(-4.1, -2.25), -PI / 2.5, C.text, Stroke.NORMAL)
        own = label("its own encoder", C.text).move_to(P(-4.9, -3.6))
        self.at("errors", -.3)
        self.play(FadeIn(enc), FadeIn(mlp), Create(link), FadeIn(own), run_time=1.0)
        self.at("scratch", -.3)
        self.play(*show_row(r_n), run_time=Time.ENTER)
        self.at("matching", -.2)
        self.play(*show_row(r_s), run_time=Time.ENTER)
        self.dino = Group(src, card, ch.base, plain_line, r_p, r_z, r_f, r_n, r_s)
        self.pair = Group(enc, mlp, link, own)

    # ------------------------------------------------------------------ 7 of 8 metrics, and the images
    def metrics(self):
        self.at("It also", -.1)
        self.play(FadeOut(self.dino), FadeOut(self.pair), run_time=.5)
        s, xs = 1.0, [-6.25 + 1.08 * i for i in range(4)]
        ys = {"seen": 1.55, "plain": .4, "mlp": -.75}
        fr = {"seen": TRUE, "plain": PLAIN, "mlp": MLP}
        tiles = {r: Group(*[tile(f"alljoined_a{i}_{r}", s, P(x, y), fr[r], 3) for i, x in enumerate(xs)]) for r, y in ys.items()}
        src = source("Alljoined-1, first seed", P(-4.6, 2.6))
        # the 8 metrics, from chance to the true vector
        y0, y1 = -2.2, 1.8
        X = [-.95 + .95 * i for i in range(8)]
        Y = lambda f: y0 + (y1 - y0) * f
        lanes = VGroup(*[Line(P(x, y0), P(x, y1), color=C.surface, stroke_width=11) for x in X])
        roof = DashedLine(P(X[0] - .4, y1), P(X[-1] + .4, y1), color=TRUE, stroke_width=2, dash_length=.08)
        floor = DashedLine(P(X[0] - .4, y0), P(X[-1] + .4, y0), color=C.line, stroke_width=2, dash_length=.08)
        hi, lo = label("true vector", C.text).next_to(roof, UP, buff=.1).align_to(roof, RIGHT), label("chance").next_to(floor, RIGHT, buff=.1)
        names = VGroup(*[label(m[0], C.text).move_to(P(x, y0 - .4)) for m, x in zip(AJ, X)])
        src2 = source("Alljoined-1, 3 seeds, 8 MindEye metrics", P(2.4, 3.45))
        frac = lambda v, c, t: (v - c) / (t - c)
        pb = [P(x, Y(frac(p, c, t))) for (n, p, m, c, t), x in zip(AJ, X)]
        pm = [P(x, Y(frac(m, c, t))) for (n, p, m, c, t), x in zip(AJ, X)]
        blue = VGroup(*[marker(p, PLAIN, r=.12) for p in pb])
        pink = VGroup(*[marker(p, MLP, r=.12) for p in pm])
        checks = VGroup(*[CheckMark(.28).move_to(P(X[i], y1 + .75)) for i in range(1, 8)])
        three = label("better for all 3 seeds", C.text).move_to(P((X[1] + X[7]) / 2, y1 + 1.2))
        self.play(FadeIn(src), *[LaggedStart(*[FadeIn(t, shift=.1 * DOWN) for t in tiles[r]], lag_ratio=.1) for r in ("seen", "plain")],
                  FadeIn(src2), FadeIn(VGroup(lanes, roof, floor, hi, lo, names)), LaggedStart(*[FadeIn(b, scale=.5) for b in blue], lag_ratio=.06),
                  run_time=1.2)
        self.at("improves", -.3)
        self.play(LaggedStart(*[FadeIn(t, shift=.1 * DOWN) for t in tiles["mlp"]], lag_ratio=.1),
                  *[TransformFromCopy(b, p) for b, p in zip(blue, pink)], run_time=1.1)
        self.at("traces", -.6)
        self.play(LaggedStart(*[FadeIn(c, scale=.6) for c in checks], lag_ratio=.08), FadeIn(three, rate_func=late(.5)), run_time=1.0)

        # the caveat: the variant chosen on validation images gave 0.678
        self.at("Because", -.1)
        self.clear_all(.5)
        src, card, ch, plain_line, r_p, r_z, r_f, r_n, r_s = self.make_dino()
        keep = Group(src, card, ch.base, plain_line, r_p, r_n, r_s)
        r_v = ch.row("chosen on validation", .678, .25, MLP)
        r_v.bar.set_fill(MLP, .35)
        self.play(FadeIn(keep), run_time=.7)
        self.at("0.678", -.4)
        self.play(*show_row(r_v), run_time=Time.ENTER)
        q = text("?", Size.SECTION, C.text).next_to(r_n.val, RIGHT, buff=.25)
        new = label("to confirm on new data", C.text).next_to(q, DOWN, buff=.15)
        self.at("confirmation", -.4)
        self.play(FadeIn(q, scale=.6), FadeIn(new), run_time=Time.ENTER)

    # ------------------------------------------------------------------ against ATM, on subject 8
    def atm(self):
        self.at("And now", -.1)
        self.clear_all(.5)
        src = source("THINGS-EEG2, subject 8 only, protocols differ", P(0, 3.55))
        # ATM: an attention encoder, a diffusion prior, a blurry image from EEG, a caption. Ours: a small CNN and the MLP
        seen = PImage.open(REPORT / "things_flamingo_seen.png").convert("RGB")
        blur = np.asarray(seen.resize((64, 64)).filter(ImageFilter.GaussianBlur(5)).resize((256, 256), PImage.BICUBIC))
        bl = ImageMobject(blur).scale_to_fit_height(.9)
        atm_parts = Group(judge_net(ORIGIN, .75, ATM_C), judge_net(ORIGIN, .75, ATM_C), Group(bl, Square(.93, stroke_color=ATM_C, stroke_width=3)),
                          text(r"``a bird''", Size.CAPTION, ATM_C)).arrange(RIGHT, buff=.45).move_to(P(-3.2, 2.35))
        n_atm = label("ATM", C.text, Size.CAPTION).next_to(atm_parts, LEFT, buff=.35)
        ours = Group(EncoderNet(0, 0, .3), MLPNet(0, 1.2, 0, .9, layers=(4, 6, 6, 4), r=.05)).arrange(RIGHT, buff=.4).move_to(P(3.9, 2.35))
        ours[1].style()
        n_ours = label("ours", MLP, Size.CAPTION).next_to(ours, LEFT, buff=.35)
        self.play(FadeIn(src), FadeIn(n_atm), LaggedStart(*[FadeIn(m, shift=.15 * RIGHT) for m in atm_parts], lag_ratio=.25), run_time=1.6)

        # the chart: for each metric, three bars from chance to the true vector
        y0, y1 = -2.75, 1.05
        gx = [-5.4, -4.4, -2.6, -1.0, .6, 2.2, 3.8]
        gx = [-5.5, -4.3] + [-2.4 + 1.55 * i for i in range(5)]
        w = .3
        frac = lambda v, c, t: max(.015, (v - c) / (t - c))
        base = Line(P(-6.1, y0), P(5.9, y0), color=C.line, stroke_width=Stroke.THIN)
        names = VGroup(*[label(m[0], C.text).move_to(P(x, y0 - .32)) for m, x in zip(ATM, gx)])
        grp = VGroup(label("pixels").move_to(P(-4.9, y0 - .72)), label("deep features").move_to(P(.7, y0 - .72)))
        bars = {k: VGroup() for k in ("atm", "nice", "ours")}
        for (n, a, nn, o, c, t), x in zip(ATM, gx):
            for k, v, col, dx in (("atm", a, ATM_C, -w), ("nice", nn, NICE_C, 0), ("ours", o, MLP, w)):
                h = (y1 - y0) * frac(v, c, t)
                bars[k].add(Rectangle(width=w - .05, height=h, stroke_width=0, fill_color=col, fill_opacity=1).move_to(P(x + dx, y0 + h / 2)))
        key = VGroup(*[VGroup(Square(.2, stroke_width=0, fill_color=col, fill_opacity=1), label(t, C.text)).arrange(RIGHT, buff=.12)
                       for col, t in ((ATM_C, "ATM"), (NICE_C, "ATM with the NICE encoder"), (MLP, "ours: CNN + MLP"))]
                     ).arrange(RIGHT, buff=.55).move_to(P(.2, 1.55))
        self.at("subject 8", -.3)
        self.play(FadeIn(VGroup(base, names, grp)), FadeIn(key[0]),
                  LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars["atm"]], lag_ratio=.08), run_time=1.2)
        self.at("simpler", -.2)
        self.play(FadeIn(n_ours), FadeIn(ours, shift=.15 * LEFT), run_time=Time.ENTER)
        self.at("CNN", -.2)
        self.play(FadeIn(key[2]), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars["ours"]], lag_ratio=.08), run_time=1.2)
        deep = SurroundingRectangle(VGroup(*bars["atm"][2:], *bars["ours"][2:], names[2:]), color=C.text, buff=.15, corner_radius=.1)
        self.at("match", -.2)
        self.play(Create(deep), run_time=Time.ENTER)
        self.at("beat", -.3)
        self.play(FadeOut(deep), FadeIn(key[1]), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars["nice"]], lag_ratio=.08), run_time=1.2)
        pix = SurroundingRectangle(VGroup(*bars["atm"][:2], *bars["ours"][:2], names[:2]), color=C.text, buff=.15, corner_radius=.1)
        self.at("ATM stays", -.1)
        self.play(Create(pix), run_time=Time.ENTER)
        self.at("blurry", -.3)
        self.play(Indicate(atm_parts[2], color=C.text, scale_factor=1.25), run_time=1.0)

    # ------------------------------------------------------------------ what is still lost
    def gap(self):
        self.at("Still", -.1)
        self.clear_all(.5)
        src = source("THINGS-EEG2, 10 subjects", P(0, 3.55))
        # top-1: one test image in five
        wall = Wall(5, 40, 9.6, P(1.25, 2.0), seed=7)
        wall.show(np.ones(wall.n), light=np.full(wall.n, .28))
        hits = np.random.default_rng(9).choice(wall.n, 40, replace=False)     # 20 % of 200
        light = np.full(wall.n, .28); light[hits] = 1.
        fr = VGroup(*[Square(wall.side + .03, stroke_color=MLP, stroke_width=2.6).move_to(wall.pos(k)) for k in hits]).set_z_index(3)
        t1 = VGroup(label("top-1, CLIP space", C.text, Size.CAPTION), text(r"20.0\%", Size.BODY, MLP)).arrange(DOWN, buff=.15).move_to(P(-5.4, 2.0))
        self.play(FadeIn(src), FadeIn(wall), run_time=.6)
        self.at("Top", -.2)
        self.play(UpdateFromAlphaFunc(wall, lambda m, a: m.show(np.ones(m.n), light=.28 + (light - .28) * a)), Create(fr), FadeIn(t1), run_time=1.2)
        # the vectors are good in CLIP space, their images less so
        vc = vector_card(P(-4.85, -.55), MLP, s=.75, sub="vectors, 2-way")
        ic = image_card(P(-4.85, -2.75), "CLIP", s=.75, sub="their images, 2-way")
        ch = HChart(.5, 1.0, -1.6, 4.0, -3.65, [.5, .6, .7, .8, .9, 1.0])
        r_v = ch.row("", .934, -.55, MLP)
        r_i = ch.row("", .758, -2.75, MLP)
        r_i.bar.set_fill(MLP, .45)
        self.at("0.93", -.3)
        self.play(FadeIn(vc), FadeIn(ch.base), *show_row(r_v), run_time=1.0)
        self.at("0.76", -.3)
        self.play(FadeIn(ic), *show_row(r_i), run_time=1.0)
        # likely because the corrected vectors stay off the real ones: the curve of real vectors and ours beside it
        c0 = P(5.5, -3.45)
        ang = np.radians(np.linspace(40, 140, 40))
        real = VGroup(*[Dot(c0 + 1.5 * P(np.cos(a), np.sin(a)), .045, color=SNAP) for a in ang])
        off = VGroup(*[Dot(c0 + 1.1 * P(np.cos(a), np.sin(a)), .075, color=MLP) for a in np.radians([60, 78, 96, 115])])
        rl = label("real vectors", SNAP).move_to(c0 + P(0, 1.85))
        self.at("manifold", -.6)
        self.play(FadeIn(real, lag_ratio=.03), FadeIn(rl), run_time=.8)
        self.play(LaggedStart(*[FadeIn(d, scale=.4) for d in off], lag_ratio=.2), run_time=.8)

        # a better retrieval encoder does not give better images
        self.at("bottleneck", -.1)
        self.clear_all(.5)
        src2 = source("THINGS-EEG2, 10 subjects", P(0, 3.55))
        vc2 = vector_card(P(-4.85, 1.6), PLAIN, s=.8, sub="retrieval, top-1 of 200")
        ic2 = image_card(P(-4.85, -1.85), "Inception", gen="things_flamingo_plain", gen_color=PLAIN, s=.8, sub="images, 2-way")
        a = HChart(0, 40, -.9, 6.0, .05, [0, 10, 20, 30, 40], fmt="{:.0f}")
        b = HChart(.5, .7, -.9, 6.0, -3.55, [.5, .6, .7], fmt="{:.1f}")
        ra = [a.row("CLIP encoder", 16.1, 1.95, PLAIN, fmt=r"{:.1f}\%"), a.row("DINOv2 encoder", 34.2, 1.15, C.cnn, fmt=r"{:.1f}\%")]
        rb = [b.row("CLIP encoder", .645, -1.55, PLAIN), b.row("DINOv2 encoder", .632, -2.35, C.cnn)]
        self.play(FadeIn(src2), FadeIn(vc2), FadeIn(a.base), *show_row(ra[0]), run_time=1.0)
        self.at("doubles", -.3)
        self.play(*show_row(ra[1]), run_time=Time.ENTER)
        self.at("without", -.3)
        self.play(FadeIn(ic2), FadeIn(b.base), *show_row(rb[0]), *show_row(rb[1]), run_time=1.2)
        self.at("Encoders", -.1)
        self.play(Indicate(Group(ic2, *rb), color=C.text, scale_factor=1.04), run_time=1.2)
