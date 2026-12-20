"""Block 8 (Adam): perspectives, conclusion, end card.

The pipeline is the one of the report, drawn layer by layer (nets.py). The gradient, the folds, the other
encoders and generators are a sketch of future work, not a result. Where the vectors stand in the 3-D space is an
illustration; the EEG traces are simulated (an average of trials, then one trial).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from space3d import *  # noqa: E402,F403
from space3d import Space3D  # noqa: E402
from elastic import Elastic  # noqa: E402

NY, S = 1.35, .64
XE, XZ, XV, XG = -6.8, -3.2, 1.65, 2.6
IPOS, ISZ = P(6.25, NY), 1.22


def alive(sp):
    """Draw a space at once (its photos are not left at the centre for a frame) and keep it turning during waits:
    Manim only redraws in a wait when some updater takes ``dt``."""
    sp.draw()
    sp.add_updater(lambda m, dt: None)
    return sp


def trials(center, width=2.2, amp=.55, n=8, seed=3):
    """n trials of one channel (faint) and their average (bold): the response only shows in the average."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 120)
    erp = 1.0 * np.exp(-.5 * ((t - .3) / .05) ** 2) - .55 * np.exp(-.5 * ((t - .45) / .07) ** 2)
    xs = center[0] - width / 2 + width * t
    line = lambda y, w, o: VMobject(stroke_color=PLAIN, stroke_width=w, stroke_opacity=o).set_points_smoothly(
        [P(x, center[1] + amp * v) for x, v in zip(xs, y)])
    tr = [erp + np.convolve(rng.normal(0, .9, 130), np.ones(6) / 6, "same")[5:125] * 1.5 for _ in range(n)]
    faint = VGroup(*[line(y, 1.2, .28) for y in tr])
    mean = line(np.mean(tr, 0), 4.0, 1)
    one = line(tr[0], 3.2, 1)
    return faint, mean, one


class B8Conclusion(Elastic, Sync):
    BLOCK = "08_conclusion_adam"

    def construct(self):
        self.pipeline()
        self.joint()
        self.linear()
        self.general()
        self.conclusion()
        self.end()
        self.finish()

    # ------------------------------------------------------------------ the whole pipeline, as built in part 4
    def pipeline(self):
        enc = self.enc = EncoderNet(XE, NY, S)
        z = self.z = column(PLAIN, XZ, NY, .85, seed=23)
        fan = enc.fan(z)
        mlp = self.mlp = MLPNet(-1.95, 1.05, NY, 2.2)
        w_in = mlp.wires(z, "in")
        v1 = self.v1 = column(MLP, XV, NY, .85, seed=31)
        w_out = mlp.wires(v1, "out")
        gen = self.gen = GeneratorNet(XG, NY, S, "things_jelly_beans_plain", PLAIN)
        img = self.img = tile("things_jelly_beans_plain", ISZ, IPOS, PLAIN)
        wire = self.wire = gen.wire(v1.top(.5, .5), MLP)
        self.f1 = frozen_tag().move_to(P(-5.2, NY - 1.1))
        self.f2 = frozen_tag().move_to(P(4.0, NY - 1.1))
        wins = enc.windows()
        self.add(wins)
        self.play(*enc.build(), run_time=1.3)
        self.remove(wins)
        self.play(LaggedStart(*[Create(l_) for l_ in fan], lag_ratio=.02), FadeIn(z, rate_func=late(.3)), *mlp.build(),
                  Create(w_in, lag_ratio=.05, rate_func=late(.2)), run_time=1.2)
        self.remove(*mlp.get_family()); self.add(mlp)
        mlp.live()
        self.play(Create(w_out, lag_ratio=.05), FadeIn(v1, rate_func=late(.3)),
                  LaggedStart(*[FadeIn(b, shift=.15 * RIGHT) for b in gen.blocks], lag_ratio=.12),
                  FadeIn(img, rate_func=late(.6)), run_time=1.0)
        self.remove(*gen.blocks); self.add(gen)
        self.play(Create(wire[0]), Create(wire[1], lag_ratio=0, rate_func=late(.35)), FadeIn(wire.heads, rate_func=late(.6)),
                  FadeIn(self.f1, scale=1.5), FadeIn(self.f2, scale=1.5), run_time=.6)

    # ------------------------------------------------------------------ 1. train the encoder and the MLP together
    def joint(self):
        enc, mlp = self.enc, self.mlp
        # each correction belongs to its encoder ...
        br = Brace(Group(enc, self.z, mlp), DOWN, buff=.25, color=C.muted)
        self.at("each correction", -.2)
        self.play(GrowFromCenter(br), enc.animate(rate_func=there_and_back).scale(1.05), run_time=Time.ENTER)
        # ... and has to help the generator
        new = tile("things_jelly_beans_mlp", ISZ, IPOS, MLP)
        self.at("help", -.2)
        self.play(Pass(self.gen, self.wire, self.img, new, "things_jelly_beans_mlp", C.text), run_time=1.1)
        self.img = new
        # joint training: the gradient goes back through the MLP into the encoder, which is no longer frozen
        arc = ArcBetweenPoints(P(5.6, NY + 1.0), P(-4.6, NY + 1.1), angle=PI / 7, stroke_color=C.text, stroke_width=3)
        grad = DashedVMobject(arc, num_dashes=46)
        end = arc.point_from_proportion(1)
        tip = StealthTip(length=.2, color=C.text, fill_opacity=1)
        tip.rotate(angle_of_vector(end - arc.point_from_proportion(.97)))
        tip.shift(end - tip.tip_point)
        nabla = math(r"\nabla", Size.BODY).move_to(P(.5, NY + 2.25))
        self.at("joint", -.2)
        self.play(FadeOut(br), FadeOut(self.f1, scale=.6), Create(grad), FadeIn(tip, rate_func=late(.8)), FadeIn(nabla), run_time=1.2)
        # both learn: the windows run in the encoder, the weights of the MLP move
        wins = enc.windows()
        self.add(wins)
        enc.clock.set_value(0)
        self.at("train the", -.2)
        self.play(enc.clock.animate(rate_func=linear).set_value(3.46), mlp.train.animate(rate_func=linear).set_value(10), run_time=2.0)
        self.remove(wins)

        # alternating folds: four train the encoder, the fifth trains the MLP, and the roles turn
        y = -1.75
        step = 10.4 / 40
        folds = [Wall(5, 8, 8 * step - .05, P(-5.6 + (8 * k + 4) * step + .2 * k, y), seed=10 + k) for k in range(5)]
        cov = [Rectangle(width=f_.W + .06, height=f_.H + .06, stroke_width=4, stroke_color=PLAIN, fill_opacity=0).move_to(f_.c) for f_ in folds]
        key = VGroup(VGroup(Square(.22, stroke_width=4, stroke_color=PLAIN), label("trains the encoder", C.text)).arrange(RIGHT, buff=.15),
                     VGroup(Square(.22, stroke_width=4, stroke_color=MLP), label("trains the MLP", C.text)).arrange(RIGHT, buff=.15)
                     ).arrange(RIGHT, buff=1.0).move_to(P(0, -3.35))
        for f_ in folds:
            f_.show(np.zeros(f_.n))
        self.add(*folds)
        self.at("alternating", -.3)
        self.play(*[Wave(f_) for f_ in folds], FadeIn(key, rate_func=late(.4)), run_time=1.0)
        for j, c in enumerate(cov):
            c.set_stroke(MLP if j == 0 else PLAIN)
        self.play(*[Create(c) for c in cov], mlp.train.animate(rate_func=linear).set_value(12), run_time=.45)
        for k in range(1, 5):
            self.play(*[c.animate.set_stroke(MLP if j == k else PLAIN) for j, c in enumerate(cov)],
                      mlp.train.animate(rate_func=linear).set_value(12 + 2 * k), run_time=.45)
        self.play(FadeOut(Group(*folds, *cov, key)), FadeOut(VGroup(grad, tip, nabla)), FadeIn(self.f1, scale=1.5), run_time=.6)

    # ------------------------------------------------------------------ 2. a linear contrastive baseline
    def linear(self):
        mlp = self.mlp
        lin = MLPNet(-1.95, 1.05, NY, 2.2, layers=(7, 7), seed=4)
        lin.style()
        n_lin = label("linear", MLP, Size.CAPTION).move_to(P(-.45, NY + 1.45))
        loss = math(r"\clip{\mathrm{InfoNCE}}", Size.BODY).move_to(P(-.45, NY - 1.55))
        self.at("linear", -.3)
        self.play(FadeOut(mlp), FadeIn(lin), FadeIn(n_lin, shift=.15 * DOWN), run_time=.75)
        self.at("contrastive", -.2)
        self.play(FadeIn(loss, shift=.15 * UP), run_time=Time.ENTER)
        # same loss, with or without the hidden layers: the effect of each is measured apart
        self.at("separate", -.2)
        self.play(Indicate(loss, color=C.clip, scale_factor=1.12), run_time=.9)
        self.at("non-linearity", -.3)
        self.play(FadeOut(lin), FadeIn(mlp), FadeOut(n_lin), FadeOut(loss), run_time=.9)

    # ------------------------------------------------------------------ 3. other encoders, other generators, single trials
    def general(self):
        def ghosts(make, n=3):
            g = Group()
            for k in range(n):
                m = make(k + 1)
                m.set_opacity(.42 - .11 * k)
                for q in m.get_family():
                    if hasattr(q, "z_index"):
                        q.set_z_index(q.z_index - 3 - k)
                g.add(m)
            return g

        ge = ghosts(lambda k: EncoderNet(XE + .16 * k, NY + .16 * k, S, seed=5 + k))
        self.at("Testing", -.1)
        self.play(LaggedStart(*[FadeIn(m, shift=.1 * UR) for m in ge], lag_ratio=.3), run_time=1.0)
        gg = ghosts(lambda k: GeneratorNet(XG + .16 * k, NY + .16 * k, S, "things_jelly_beans_mlp", PLAIN))
        self.at("generators", -.2)
        self.play(LaggedStart(*[FadeIn(m, shift=.1 * UR) for m in gg], lag_ratio=.3), run_time=1.0)
        # single trial: today the EEG is an average of trials; one trial alone is much noisier
        faint, mean, one = trials(P(-3.6, -1.95), width=4.2, amp=.6)
        la = label("average of trials", C.text, Size.CAPTION).move_to(P(-3.6, -3.7))
        lb = label("one trial", C.text, Size.CAPTION).move_to(P(-3.6, -3.7))
        self.at("single", -.5)
        self.play(LaggedStart(*[Create(l_) for l_ in faint], lag_ratio=.08), Create(mean, rate_func=late(.4)), FadeIn(la), run_time=1.0)
        self.play(FadeOut(faint[1:]), FadeOut(mean), Transform(faint[0], one), FadeOut(la), FadeIn(lb), run_time=Time.ENTER)
        self.ghosts = Group(ge, gg, faint[0], lb)

    # ------------------------------------------------------------------ conclusion
    def conclusion(self):
        self.at("In conclusion", -.1)
        self.play(FadeOut(self.ghosts), run_time=Time.ENTER)
        # a shift in the CLIP space ...
        sp = Space3D(self, P(.3, -3.35), .85, yaw=-16, spin=2.6)
        sp.arrow("o0", (1.6, -.4, 2.6), PLAIN).light.set_value(.4)
        a = sp.arrow("o", (1.6, -.4, 2.6), PLAIN)
        a.to, a.c2 = np.array((-.4, -1.2, 2.3)), ManimColor(MLP)
        sp.picture("o", "things_orchid_plain", 1.3, PLAIN, (.8, .3), "things_orchid_mlp", MLP)
        lk_ = sp.link("o0", "o")
        self.add(alive(sp))
        self.play(sp.floor.animate.set_value(1), run_time=1.0)
        self.play(sp.v["o"].grow.animate.set_value(1), sp.v["o0"].grow.animate.set_value(1), run_time=.8)
        self.at("shift", -.2)
        self.play(sp.v["o"].go.animate.set_value(1), lk_.show.animate(rate_func=late(.3)).set_value(1), run_time=1.3)
        # ... between two frozen models
        self.at("two frozen", -.1)
        self.play(*[m.animate(rate_func=there_and_back).scale(1.35) for m in (self.f1, self.f2)], run_time=.8)
        # ... improves the reconstruction
        new = tile("things_orchid_mlp", ISZ, IPOS, MLP)
        self.at("improves", -.3)
        self.play(Pass(self.gen, self.wire, self.img, new, "things_orchid_mlp", C.text), run_time=1.1)
        self.img = new
        # ... on two headsets
        self.at("across", -.2)
        self.play(sp.op.animate.set_value(0), run_time=.5)
        self.remove(sp)
        heads = [brain3d(self, 2.9, P(x, -1.85), yaw=-60 + 40 * k) for k, x in enumerate((-4.2, 4.2))]
        names = VGroup(*[label(n, C.text, Size.CAPTION).move_to(P(x, -3.55)) for n, x in (("THINGS-EEG2", -4.2), ("Alljoined-1", 4.2))])
        self.play(LaggedStart(*[FadeIn(h_) for h_ in heads], lag_ratio=.35), FadeIn(names, rate_func=late(.3)), run_time=1.2)
        # ... without ever looking at the test images
        wall = Wall(5, 5, 2.2, P(0, -1.95), seed=31)
        wall.show(np.ones(wall.n), light=np.full(wall.n, .3))
        lk = lock(.7, C.text).move_to(wall.c).set_z_index(10)
        tl = label("test images", C.text, Size.CAPTION).move_to(P(0, -3.55))
        self.at("no", -.2, n=0)
        self.play(FadeIn(wall), FadeIn(lk, shift=.2 * DOWN), FadeIn(tl), run_time=Time.ENTER)
        self.bottom = Group(*heads, names, wall, lk, tl)

    # ------------------------------------------------------------------ next: the encoder and the interface designed together
    def end(self):
        enc, mlp = self.enc, self.mlp
        self.at("Next", -.1, n=1)
        both = RoundedRectangle(width=1.05 - XE + .9, height=3.3, corner_radius=Layout.CORNER, stroke_width=Stroke.THICK)
        both.set_stroke(color=[PLAIN, MLP]).move_to(P((XE + 1.05) / 2 + .2, NY + .05))
        self.play(FadeOut(self.bottom), FadeOut(self.f1), Create(both), run_time=1.2)
        wins = enc.windows()
        self.add(wins)
        enc.clock.set_value(0)
        self.at("designed", -.4)
        self.play(enc.clock.animate(rate_func=linear).set_value(3.46), mlp.train.animate(rate_func=linear).set_value(30),
                  mlp.clock.animate(rate_func=linear).set_value(1.1), run_time=1.6)
        self.remove(wins)

        # end card
        self.at("together", .6, n=1)
        self.play(FadeOut(Group(*self.mobjects)), run_time=Time.FAST)
        names = text(r"Julien Pigeon \quad Adam Mounir \quad Kenzo Dubreuil", Size.BODY)
        school = text(r"CentraleSupélec, Université Paris-Saclay", Size.CAPTION, C.muted)
        repo = text(r"github.com/adammounir/EEG-to-IMG", Size.CAPTION, C.muted)
        card = VGroup(names, school, repo).arrange(DOWN, buff=.35).move_to(ORIGIN)
        self.play(FadeIn(card, shift=.15 * UP), run_time=Time.ENTER)
