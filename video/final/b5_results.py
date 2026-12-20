"""Block 5 (Julien): THINGS-EEG2 results, the images, and what the MLP does to the vectors.

Rebuilt on 20 Dec (Adam): no bar or dot charts any more, every score comes out of where it is measured.
  * MindEye metrics: the seen photo and the generated image read by the same frozen network (as in part 3); when the
    image after the MLP replaces the plain one, the two copies agree more at every depth from AlexNet on.
  * DINOv2 2-way: one comparison in DINOv2 space (is the generated image closer to its own photo or to another?),
    then the 200 cells of the tally: chance wins half of them, the plain vector 63.6 %, the MLP 73.8 %.
  * top-1: the test images themselves, framed when the photo seen is the nearest of the 200.
  * the latent space: the flamingo's vectors are placed so that their angles are the report's cosines
    (0.40 -> 0.25 with its photo, 0.52 -> 0.16 with the mean of all images); the other vectors are an illustration.

Numbers: report Table 1 (THINGS-EEG2, 10 subjects, MLP with 162k pairs) and Sec. 4.2. Images: report Figure 2,
subject 4.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from viz import *  # noqa: E402,F403
from viz import Space, Tally, Ladder, MetricChart, method_key, KEY_PM, arc_value, number, unit, wall_fill  # noqa: E402
from elastic import Elastic  # noqa: E402

YAW, TURN = -14.0, 28.0        # camera of the latent space (still), and its turn for the angles (set after a look)
IMAGES = ["aircraft_carrier", "bullet", "chicken", "flamingo", "jelly_beans", "orchid"]


def flamingo_space():
    """Directions solved so that the angles are the report's cosines (see the docstring)."""
    from scipy.optimize import least_squares
    m = unit((0, -.12, 1))
    t = unit((-np.sin(np.radians(60)), 0, np.cos(np.radians(60))))

    def solve(c_t, c_m, guess):
        f = lambda x: [c_t - unit(x) @ t, c_m - unit(x) @ m, np.linalg.norm(x) - 1]
        return unit(least_squares(f, guess).x)

    zp = solve(.40, .52, (.3, -.8, .6))
    zm = solve(.25, .16, (-.5, -.9, 0))
    w = unit((zp - zm) - ((zp - zm) @ zp) * zp)
    jelly = unit(np.cos(np.radians(58)) * zp + np.sin(np.radians(58)) * w)    # nearer the plain vector than its own photo
    return m, t, zp, zm, jelly


def veil(m, buff=.15):
    """A dark sheet over a part of the screen, to dim it (walls cannot simply fade: their gaps are transparent)."""
    r = Rectangle(width=m.width + 2 * buff, height=m.height + 2 * buff, stroke_width=0, fill_color=C.bg, fill_opacity=0)
    return r.move_to(m).set_z_index(8)


class B5Results(Elastic, Sync):
    BLOCK = "05_things_mechanism_julien"

    def construct(self):
        self.test_set()
        self.metrics()
        self.dino()
        self.images()
        self.vectors()
        self.finish()

    def clear_all(self, run=Time.FAST):
        """Everything goes but the colour key."""
        key = getattr(self, "key", None)
        out = [m for m in self.mobjects if m is not key]
        self.play(FadeOut(Group(*out)), run_time=run)
        self.remove(*out)

    # ------------------------------------------------------------------ the 200 test images, never used before
    def test_set(self):
        wall = self.wall = Wall(8, 25, 10.0, P(0, .1), seed=3)
        wall.show(np.zeros(wall.n))
        head = text("THINGS-EEG2", Size.SECTION).move_to(P(0, 3.05))
        sub = label("200 test images, never used in training, 10 subjects", C.text, Size.CAPTION).move_to(P(0, -2.25))
        self.add(wall)
        self.play(FadeIn(head, shift=.2 * DOWN), Wave(wall), run_time=1.4)
        self.at("Unseen", -.1)
        self.play(FadeIn(sub, shift=.15 * UP), run_time=Time.ENTER)
        self.intro = Group(wall, head, sub)

    # ------------------------------------------------------------------ eight metrics: a dot per metric, plain -> MLP
    def metrics(self):
        """Adam, 20 Dec: the metrics as dots that go up or down (MetricChart, viz.py), low- and high-level shown."""
        ch = MetricChart("things", P(-.55, -.45), image="things_flamingo_seen", word="flamingo")
        src = source("THINGS-EEG2, 10 subjects", P(0, 3.5))
        self.key = method_key(KEY_PM, P(3.6, -3.72))
        self.at("found", -1.3)
        self.play(FadeOut(self.intro), run_time=.5)
        self.play(*ch.build(), FadeIn(src), FadeIn(self.key), run_time=1.3)
        self.play(*ch.place("plain", PLAIN), run_time=.7)
        # six metrics go up, from AlexNet to the deep features
        up = [2, 3, 4, 5, 6, 7]
        self.at("improves", -.25)
        self.play(LaggedStart(*[AnimationGroup(*ch.go("plain", "mlp", MLP, [i])) for i in up], lag_ratio=.18), run_time=1.6)
        self.play(LaggedStart(*[AnimationGroup(*ch.verdict(i, "check", MLP)) for i in up], lag_ratio=.12), run_time=.8)
        heads = VGroup(*[Circle(.085, stroke_width=0, fill_color=C.surface, fill_opacity=1) for _ in range(10)]).arrange(RIGHT, buff=.1)
        subj = VGroup(heads, label("better in all 10 subjects", C.text)).arrange(RIGHT, buff=.2).move_to(P(-2.4, -3.72))
        self.at("in all 10", -.2)
        self.play(FadeIn(subj), run_time=.3)
        self.play(LaggedStart(*[h.animate.set_fill(MLP) for h in heads], lag_ratio=.25), run_time=1.0)
        # the pixels: correlation stays, SSIM goes down
        self.at("Pixel", -.1)
        self.play(*ch.go("plain", "mlp", MLP, [0]), *ch.verdict(0, "same", C.muted), run_time=.7)
        self.at("SSSim", -.1)
        self.play(*ch.go("plain", "mlp", MLP, [1]), *ch.verdict(1, "down", C.wrong), run_time=.9)

    # ------------------------------------------------------------------ DINOv2: one comparison, then 200 of them
    def dino(self):
        self.at("Dinov2", -.3)
        self.clear_all(.5)
        sp = Space(self, P(-3.45, -2.55), .66, yaw=-18, spin=2.4, pitch=16)
        own, other = np.array((-3.4, -.6, 2.7)), np.array((3.3, .5, 2.2))
        g0, g1 = np.array((.2, -.9, 3.9)), np.array((-2.3, -1.1, 3.4))
        sp.arrow("own", own, TRUE); sp.picture("own", "things_flamingo_seen", 1.35, TRUE, (-.55, .35))
        sp.arrow("other", other, OTHER); sp.picture("other", "things_jelly_beans_seen", 1.35, OTHER, (.6, .35))
        g = sp.arrow("gen", g0, PLAIN)
        g.to, g.c2 = g1, ManimColor(MLP)
        sp.picture("gen", "things_flamingo_plain", 1.35, PLAIN, (.15, .7), after="things_flamingo_mlp", frame2=MLP)
        a_own = sp.arc("gen", "own", TRUE, r=1.55)
        a_oth = sp.arc("gen", "other", OTHER, r=1.0)
        head = label("DINOv2-Large space", C.muted, Size.CAPTION).move_to(P(-3.45, 3.3))
        self.add(sp)
        self.play(FadeIn(head), sp.floor.animate.set_value(1), sp.v["own"].grow.animate(rate_func=late(.3)).set_value(1),
                  sp.v["other"].grow.animate(rate_func=late(.3)).set_value(1), run_time=1.0)
        self.play(sp.v["gen"].grow.animate.set_value(1), run_time=.5)
        # the two angles: is the generated image nearer its own photo?
        self.at("in all 10", -.3, n=1)
        self.play(a_own.show.animate.set_value(1), a_oth.show.animate.set_value(1), run_time=.8)

        # the tally of all comparisons: chance wins half, the plain vector 0.636
        T = Tally(P(3.55, 1.25), cell=.19, gap=.05)
        cnt = T.counter(PLAIN).move_to(P(3.55, -.55))
        cap = label("2-way: own photo nearer than another", C.muted).next_to(T.cells, UP, buff=.18)
        self.at("Accuracy", -.4)
        self.play(FadeIn(T.cells, lag_ratio=.002), FadeIn(cap), run_time=.5)
        self.play(*T.win(.5, C.line, run_time=.6), FadeIn(cnt), Create(T.chance_line), FadeIn(T.chance_lab), run_time=.6)
        self.play(*T.win(.636, PLAIN, run_time=.9), run_time=.9)
        # after the MLP: the generated image moves toward its own photo
        self.at("0.74", -.3)
        self.play(sp.v["gen"].go.animate.set_value(1), cnt.animate.set_color(MLP), *T.win(.738, MLP, run_time=1.2), run_time=1.2)
        # the gap to the true vector, and the share the MLP closes
        gap = T.outline(T.k(.636), T.n, C.text)
        tv = T.true_lab
        pct = text(r"28\% of the gap", Size.CAPTION, MLP).next_to(cnt, RIGHT, buff=.45)
        self.at("closing", -.2)
        self.play(Create(gap), FadeIn(tv), FadeIn(pct, shift=.1 * LEFT), run_time=Time.ENTER)
        keep = VGroup(T, cnt, cap, gap, tv, pct, T.chance_line, T.chance_lab)

        # top-1: among the 200 test images, its own photo is the closest one
        wall = Wall(5, 40, 9.4, P(1.35, -2.75), seed=5)
        wall.show(np.ones(wall.n), light=np.full(wall.n, .25))
        hits = np.random.default_rng(4).permutation(wall.n)
        l8, f8 = wall_fill(wall, 8, PLAIN, hits)            # 3.8 % of 200 = 8 images, 7.8 % = 16
        l16, f16 = wall_fill(wall, 16, MLP, hits)
        t1 = label("top-1", C.text, Size.CAPTION).move_to(P(-5.6, -2.35))
        tr = ValueTracker(3.8)
        v1 = number(3.8, 1, Size.BODY, PLAIN, unit_=r"\%").move_to(P(-5.6, -2.95))
        v1.add_updater(lambda q: q.set_value(tr.get_value()).set_color(
            interpolate_color(ManimColor(PLAIN), ManimColor(MLP), float(np.clip((tr.get_value() - 3.8) / 4, 0, 1)))))
        self.at("top 1", -.6)
        self.play(sp.op.animate.set_value(0), FadeOut(head), keep.animate.shift(.35 * UP), FadeIn(wall, rate_func=late(.3)),
                  FadeIn(t1, rate_func=late(.3)), run_time=.6)
        sp.clear_updaters(); self.remove(sp)
        self.play(UpdateFromAlphaFunc(wall, lambda q, a: q.show(np.ones(q.n), light=.25 + (l8 - .25) * a)),
                  Create(f8), FadeIn(v1), run_time=.7)
        self.at("doubles", -.1)
        self.play(UpdateFromAlphaFunc(wall, lambda q, a: q.show(np.ones(q.n), light=l8 + (l16 - l8) * a)),
                  ReplacementTransform(f8, f16[:8]), Create(f16[8:]), tr.animate.set_value(7.8),
                  run_time=1.2)

    # ------------------------------------------------------------------ the images of subject 4
    def images(self):
        self.at("We see", -.1)
        self.clear_all()
        s, xs = 1.62, [-3.75 + 1.85 * i for i in range(6)]
        ys = {"seen": 1.85, "plain": .05, "mlp": -1.75}
        frames = {"seen": TRUE, "plain": PLAIN, "mlp": MLP}
        tiles = {r: Group(*[tile(f"things_{n}_{r}", s, P(x, y), frames[r], 3) for n, x in zip(IMAGES, xs)])
                 for r, y in ys.items()}
        heads = {r: label(t, C.text).move_to(P(-5.85, ys[r])) for r, t in
                 (("seen", "seen"), ("plain", "plain vector"), ("mlp", "after MLP"))}
        src = source("THINGS-EEG2, subject 4", P(0, 3.35))
        for k, r in enumerate(ys):
            self.play(*([FadeIn(src)] if k == 0 else []), FadeIn(heads[r]),
                      LaggedStart(*[FadeIn(t, shift=.15 * DOWN) for t in tiles[r]], lag_ratio=.08), run_time=0.5)
        veils = VGroup(*[Rectangle(width=s + .1, height=ys["seen"] - ys["mlp"] + s + .1, stroke_width=0, fill_color=C.bg,
                                   fill_opacity=0).move_to(P(x, (ys["seen"] + ys["mlp"]) / 2)) for x in xs]).set_z_index(10)
        self.add(veils)

        def focus(cols, color=C.text):
            box_ = VGroup(*[RoundedRectangle(width=s + .3, height=ys["seen"] - ys["mlp"] + s + .3, corner_radius=.12,
                                             stroke_color=color, stroke_width=3).move_to(P(xs[c], (ys["seen"] + ys["mlp"]) / 2))
                            for c in cols])
            dims = [v.animate.set_fill(opacity=0 if i in cols else .72) for i, v in enumerate(veils)]
            return box_, dims

        box_ = None
        for cue, cols, color in (("jelly", [4], C.text), ("orchid", [5], C.text),
                                 ("flamingo", [3], C.text), ("aircraft", [0, 1], C.wrong)):
            self.at(cue, -.2)
            nb, dims = focus(cols, color)
            anims = [*dims, Create(nb) if box_ is None else ReplacementTransform(box_, nb)]
            self.play(*anims, run_time=Time.ENTER)
            box_ = nb
        self.at("missed", .3)
        self.play(FadeOut(box_), veils.animate.set_fill(opacity=0), run_time=Time.FAST)

    # ------------------------------------------------------------------ inside CLIP space
    def vectors(self):
        self.at("Why do", -.1)
        self.clear_all()
        m, t, zp, zm, jelly = flamingo_space()
        R, Z = 4.3, 3.5                        # length of the photos' vectors and of the predicted ones
        # three images only, and a camera that does not turn (Adam, 20 Dec)
        dirs = {"flamingo": t, "jelly_beans": jelly, "orchid": unit((.85, .25, .45))}
        side = dict(flamingo=(-.55, .2), jelly_beans=(.0, .55), orchid=(.6, .25))
        sp = Space(self, P(-2.05, -3.0), 1.0, yaw=YAW, spin=0, pitch=15)
        sp.arrow("mean", 3.0 * m, C.muted, width=6)
        for n_, d in dirs.items():
            sp.arrow(n_, R * d, TRUE)
            if n_ == "flamingo":
                a = sp.arrow("fz", Z * zp, PLAIN)
                a.to = Z * zm
            else:
                a = sp.arrow(n_ + "_z", Z * unit(.8 * m + .35 * d), PLAIN)
                a.to = Z * unit(d - .7 * m + .25 * unit(np.cross(m, d)))
            a.c2 = ManimColor(MLP)
            sp.picture(n_, f"things_{n_}_seen", 1.15, TRUE, side[n_])
        zs = ["fz"] + [n_ + "_z" for n_ in dirs if n_ != "flamingo"]
        others = [n_ for n_ in dirs if n_ != "flamingo"]
        dimmed = others + [n_ + "_z" for n_ in others]
        head = label("CLIP space", C.muted, Size.CAPTION).move_to(P(-2.7, 3.35))
        self.add(sp)
        self.at("Let's", -.2)
        self.play(sp.floor.animate.set_value(1), FadeIn(head), run_time=.8)
        self.play(LaggedStart(*[sp.v[n_].grow.animate.set_value(1) for n_ in dirs], lag_ratio=.15), run_time=.9)
        self.play(LaggedStart(*[sp.v[z].grow.animate.set_value(1) for z in zs], lag_ratio=.12), run_time=.9)

        # top-1, counted by the test images: the photo seen is the nearest of the 200
        wall = Wall(10, 20, 4.9, P(4.25, 1.15), seed=8)
        wall.show(np.ones(wall.n), light=np.full(wall.n, .25))
        l14, f14 = wall_fill(wall, 14, PLAIN)      # 7.2 % of 200
        l40, f40 = wall_fill(wall, 40, MLP)        # 20.0 %
        t1 = label("top-1 in CLIP space", C.text, Size.CAPTION).next_to(wall, UP, buff=.2)
        tr = ValueTracker(7.2)
        v1 = number(7.2, 1, Size.SECTION, PLAIN, unit_=r"\%").next_to(wall, DOWN, buff=.35)
        v1.add_updater(lambda q: q.set_value(tr.get_value()).set_color(
            interpolate_color(ManimColor(PLAIN), ManimColor(MLP), float(np.clip((tr.get_value() - 7.2) / 12.8, 0, 1)))))
        self.at("Raw", -.2)
        self.play(FadeIn(wall), FadeIn(t1), run_time=.6)
        self.play(UpdateFromAlphaFunc(wall, lambda q, a: q.show(np.ones(q.n), light=.25 + (l14 - .25) * a)), Create(f14), FadeIn(v1),
                  run_time=.8)
        # the MLP moves every vector; 40 of the 200 photos are now found first
        self.at("rises", -.1, n=1)
        self.play(*[sp.v[z].go.animate.set_value(1) for z in zs], run_time=1.4)
        self.play(UpdateFromAlphaFunc(wall, lambda q, a: q.show(np.ones(q.n), light=l14 + (l40 - l14) * a)),
                  ReplacementTransform(f14, f40[:14]), Create(f40[14:]), tr.animate.set_value(20.0),
                  run_time=1.2)
        # the encoder's own space reaches 16.1 %: a mark after 32 photos
        c32 = wall.pos(31) + P(wall.side / 2 + (wall.step - wall.side) / 2, 0)
        tick = Line(c32 + .19 * UP, c32 + .19 * DOWN, color=C.text, stroke_width=3.5).set_z_index(5)
        tl = label(r"encoder's own space, 16.1\%", C.text).next_to(v1, DOWN, buff=.2)
        self.at("higher", -.1)
        self.play(Create(tick), FadeIn(tl), run_time=Time.ENTER)
        panel = Group(wall, f40, t1, v1, tick, tl)
        shade = veil(panel)
        self.add(shade)

        # the flamingo: its angle to its own photo grows, yet the photo is now the nearest
        ghost = sp.arrow("fz0", Z * zp, PLAIN, width=4.5)
        ghost.light.set_value(.6)
        a0 = sp.arc("fz0", "flamingo", PLAIN, r=2.0)
        a1 = sp.arc("fz", "flamingo", MLP, r=2.9)
        c0 = arc_value(sp, a0, lambda: .40, PLAIN, extra=-.6)
        c1 = arc_value(sp, a1, lambda: .25, MLP, extra=.5)
        nrm = VGroup(label("normalised space, cosine", C.muted), number(.08, 2, Size.CAPTION, C.text)).arrange(RIGHT, buff=.2)
        nrm.move_to(P(-2.7, 2.75))
        ntr = ValueTracker(.08)
        nrm[1].add_updater(lambda q: q.set_value(ntr.get_value()))
        self.at("At first", -.1)
        self.play(shade.animate.set_fill(opacity=.75), *[sp.v[n_].light.animate.set_value(.3) for n_ in dimmed],
                  *[im.show.animate.set_value(0) for im in sp.pics if im.name != "flamingo"], sp.turn.animate.set_value(TURN),
                  sp.cy.animate.set_value(-1.0), sp.cx.animate.set_value(-1.2), sp.cs.animate.set_value(1.3), run_time=1.0)
        self.at("Normalized", -.2, n=1)
        self.play(FadeIn(nrm), run_time=.5)
        self.at("0.08", -.1)
        self.play(ntr.animate.set_value(.15), nrm[1].animate.set_color(MLP), run_time=1.0)
        self.at("raw cosine", -.1)
        self.add(c0, c1)
        self.play(ghost.grow.animate.set_value(1), run_time=.5)
        self.play(a0.show.animate.set_value(1), run_time=.7)
        self.at("0.25", -.6)
        self.play(a1.show.animate.set_value(1), run_time=.8)

        # the reason: every predicted vector shares the mean of all images; the MLP removes it
        self.at("reason", -.3)
        self.play(*[sp.v[z].go.animate.set_value(0) for z in zs], a0.show.animate.set_value(0), a1.show.animate.set_value(0),
                  FadeOut(nrm), *[sp.v[n_].light.animate.set_value(1) for n_ in dimmed], ghost.light.animate.set_value(0),
                  sp.turn.animate.set_value(0), sp.cy.animate.set_value(-3.0), sp.cx.animate.set_value(-2.05), sp.cs.animate.set_value(1.0),
                  *[im.show.animate.set_value(1) for im in sp.pics], run_time=1.0)
        self.remove(c0, c1)
        sp.arcs.remove(a0); sp.arcs.remove(a1)
        ghost.grow.set_value(0)
        # its name sits in the free space above the bullet photo, with a thin lead to the tip (the space is crowded)
        mtxt = label("mean of all images", OTHER, Size.CAPTION)
        mtxt.move_to(P(-2.55 - mtxt.width / 2, 1.55))
        mlead = Line(ORIGIN, RIGHT, stroke_color=OTHER, stroke_width=1.6)
        ml = VGroup(mtxt, mlead)
        def _ml(q):
            o = sp.v["mean"].light.get_value() * min(1, sp.v["mean"].grow.get_value() * 2)
            mlead.put_start_and_end_on(mtxt.get_corner(DR) + P(.05, -.04), sp.screen("mean") + P(-.06, .06))
            mtxt.set_opacity(o); mlead.set_stroke(opacity=.8 * o)
        ml.add_updater(_ml)
        self.at("removes", -.2)
        self.add(ml)
        self.play(sp.v["mean"].grow.animate.set_value(1), run_time=.9)
        am = sp.arc("fz", "mean", OTHER, r=2.1)
        go = sp.v["fz"].go
        cm = arc_value(sp, am, lambda: .52 + (.16 - .52) * go.get_value(), C.text, extra=.5)
        self.at("lowering", -.2)
        self.add(cm)
        self.play(am.show.animate.set_value(1), run_time=.7)
        self.at("0.52", -.1)
        self.play(*[sp.v[z].go.animate.set_value(1) for z in zs], run_time=2.2)
        self.at("pushing", -.2)
        self.play(sp.v["mean"].light.animate.set_value(.3), am.show.animate.set_value(0), run_time=.8)
        self.remove(cm)
        sp.arcs.remove(am)

        # subtracting the mean alone: the vectors spread, but only 11 % of the photos are found first
        gz = [n_ + "_g" for n_ in dirs]
        for n_, z in zip(dirs, zs):
            a = sp.v[z]
            b = sp.arrow(n_ + "_g", a.tip, OTHER, width=4.5)
            b.to = a.tip - .55 * Z * m
        _, f22 = wall_fill(wall, 22, OTHER, width=3.4)
        f22.set_z_index(4)
        sub = VGroup(label("mean subtracted", OTHER, Size.CAPTION), number(11.0, 1, Size.CAPTION, OTHER, unit_=r"\%")).arrange(RIGHT, buff=.2)
        sub.next_to(tl, DOWN, buff=.22)
        self.at("Simple mean", -.1)
        self.play(*[sp.v[z].light.animate.set_value(.35) for z in zs], *[sp.v[g_].grow.animate.set_value(1) for g_ in gz],
                  shade.animate.set_fill(opacity=0), run_time=.9)
        self.play(*[sp.v[g_].go.animate.set_value(1) for g_ in gz], run_time=1.2)
        self.at("11%", -.3)
        self.play(Create(f22), FadeIn(sub), run_time=Time.ENTER)
        # the MLP's shift is not a subtraction: it is learned, image by image
        self.at("This confirms", -.1)
        self.play(*[sp.v[g_].light.animate.set_value(.25) for g_ in gz], *[sp.v[z].light.animate.set_value(1) for z in zs],
                  Indicate(f40, color=MLP, scale_factor=1.02), run_time=1.2)
