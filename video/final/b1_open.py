"""Block 1 (Adam): a photo, the EEG it gives, what comes back, the title, the team (with Adam's and Julien's papers).

Real images: THINGS-EEG2 subject 4, seen and generated from the plain vector (report, Figure 2).
The EEG is simulated and says so.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import *  # noqa: E402,F403
from elastic import Elastic  # noqa: E402


def julien_paper(height: float) -> ImageMobject:
    """First page of Julien's paper (bioRxiv 10.1101/2025.10.27.684791v2), title to the end of the abstract.
    Cropped once by assets/team/prepare.py."""
    m = ImageMobject(str(TEAM / "julien_p1.png"))
    m.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bicubic"])
    return m.scale_to_fit_height(height)


class B1Open(Elastic, Sync):
    BLOCK = "01_open_adam"

    def construct(self):
        # -- a photo, a head, a signal
        y0 = 0.35
        seen = tile("things_flamingo_seen", 2.4, P(-4.85, y0), TRUE)
        self.at("When someone")
        self.play(FadeIn(seen, scale=0.96), run_time=Time.ENTER)

        brain = brain3d(self, 2.95, P(-1.6, y0), lit=0.0)
        brain.brain.show.set_value(0)
        self.at("about 60")
        self.play(GrowArrow(arrow(P(-3.6, y0), P(-2.85, y0), C.muted)), FadeIn(brain), run_time=Time.ENTER)
        self.play(brain.brain.show.animate.set_value(1), run_time=1.2, rate_func=Ease.LINEAR)

        eeg = eeg_trace(2.3, 1.7, n=8).move_to(P(1.6, y0))
        sim = tag("simulated").next_to(eeg, DOWN, buff=0.35)
        self.at("record tiny")
        self.play(GrowArrow(arrow(P(-0.35, y0), P(0.4, y0), C.muted)), run_time=Time.FAST)
        ill = tag("illustration").next_to(brain.brain, DOWN, buff=0.05).match_y(sim)
        self.play(Create(eeg, lag_ratio=0), FadeIn(sim), FadeIn(ill), brain.brain.lit.animate.set_value(1),
                  run_time=1.6, rate_func=Ease.LINEAR)

        # -- can a model give the photo back?
        q_box = DashedVMobject(Square(2.4, stroke_color=C.muted, stroke_width=2.5), num_dashes=40).move_to(P(4.85, y0))
        q = text("?", Size.TITLE, C.muted).move_to(q_box)
        self.at("Can a model")
        self.play(GrowArrow(arrow(P(2.85, y0), P(3.6, y0), C.muted)), Create(q_box), FadeIn(q), run_time=Time.ENTER)

        # -- only partially: a real reconstruction pops into the box (a bird, not the flamingo) ...
        self.at("Only partially")
        rec = tile("things_flamingo_plain", 2.4, q_box.get_center(), PLAIN)
        self.play(FadeOut(q, scale=0.6, run_time=0.25), FadeOut(q_box, run_time=0.25),
                  GrowFromCenter(rec, rate_func=rate_functions.ease_out_back), run_time=0.55)
        # ... then the photo and its reconstruction become the first of two real pairs
        rows = {"flamingo": 1.25, "jelly_beans": -1.35}
        xs, xg, s = -1.65, 1.65, 2.25
        self.at("A flamingo", -0.6)
        self.play(FadeOut(Group(*[m for m in self.mobjects if m not in (seen, rec)])),
                  seen.animate.scale(s / 2.4).move_to(P(xs, rows["flamingo"])),
                  rec.animate.scale(s / 2.4).move_to(P(xg, rows["flamingo"])), run_time=Time.MOVE)

        def pair(name):
            y = rows[name]
            a = arrow(P(xs + 1.25, y), P(xg - 1.25, y), C.muted)
            g = tile(f"things_{name}_plain", s, P(xg, y), PLAIN)
            return a, g

        a1, g1 = pair("flamingo")[0], rec
        self.at("becomes a", n=0)
        self.play(GrowArrow(a1), run_time=Time.ENTER)
        s2 = tile("things_jelly_beans_seen", s, P(xs, rows["jelly_beans"]), TRUE)
        a2, g2 = pair("jelly_beans")
        self.at("Jelly beans")
        self.play(FadeIn(s2), run_time=Time.ENTER)
        self.at("become colored")
        self.play(GrowArrow(a2), FadeIn(g2, shift=0.2 * RIGHT), run_time=Time.ENTER)

        # the category survives: the arrows become "close to", the pairs draw together ...
        self.at("The category")
        approx = [math(r"\approx", Size.SECTION).move_to(a.get_center()) for a in (a1, a2)]
        pull = 0.22
        self.play(*[ReplacementTransform(a, b) for a, b in zip((a1, a2), approx)],
                  seen.animate.shift(pull * RIGHT), s2.animate.shift(pull * RIGHT),
                  g1.animate.shift(pull * LEFT), g2.animate.shift(pull * LEFT),
                  run_time=Time.MOVE, rate_func=Ease.MOVE)
        # ... but the exact object does not: "close to" becomes "not equal", the pairs part
        self.at("exact object", n=0)
        neq = [math(r"\neq", Size.SECTION, C.wrong).move_to(m.get_center()) for m in approx]
        self.play(*[ReplacementTransform(a, b) for a, b in zip(approx, neq)],
                  seen.animate.shift(2 * pull * LEFT), s2.animate.shift(2 * pull * LEFT),
                  g1.animate.shift(2 * pull * RIGHT), g2.animate.shift(2 * pull * RIGHT),
                  run_time=Time.MOVE, rate_func=Ease.MOVE)

        # -- title
        self.at("We want")
        self.play(FadeOut(Group(seen, g1, s2, g2, *neq)), run_time=Time.FAST)
        title = text("Learning to Correct EEG Embeddings", Size.SECTION, bold=True)
        title2 = text("for Image Generation", Size.SECTION, bold=True)
        tt = VGroup(title, title2).arrange(DOWN, buff=0.22).move_to(P(0, 0.4))
        self.play(enter_group(title, title2), run_time=Time.MOVE)

        # -- the team: the camera "zooms" on each person (a card grows out of the name), then all three
        self.at("We are three")
        who = ("Adam Mounir", "Julien Pigeon", "Kenzo Dubreuil")
        names = VGroup(*[text(n, Size.BODY, C.muted) for n in who])
        names.arrange(RIGHT, buff=1.2).move_to(P(0, -1.5))
        for m in names:
            baseline(m, -1.6)
        self.play(tt.animate.shift(0.9 * UP), FadeIn(names, shift=0.2 * UP), run_time=Time.ENTER)

        # logos (white): where each one is, and where each one comes from
        H = {"centralesupelec": 0.95, "inria": 0.62, "icm": 0.62, "kcl": 1.0}
        LOGOS = (("centralesupelec", "inria"), ("centralesupelec", "icm"), ("centralesupelec", "kcl"))

        def card(i, x):
            big = text(who[i], Size.SECTION, bold=True).move_to(P(x, 1.75))
            ls = Group(*[logo(n, H[n]) for n in LOGOS[i]]).arrange(RIGHT, buff=0.7).move_to(P(x, 0.05))
            return big, ls

        def zoom_in(i, big, ls):
            src = names[i].get_center()
            self.play(FadeIn(big, target_position=src, scale=0.4),
                      *[FadeIn(l, target_position=src, scale=0.2) for l in ls],
                      *[names[j].animate.set_color(C.text if j == i else C.muted) for j in range(3)],
                      run_time=Time.ENTER, rate_func=Ease.ENTER)

        def zoom_out(i, *ms, plain=()):
            src = names[i].get_center()
            self.play(*[FadeOut(m, target_position=src, scale=0.3) for m in ms],
                      *[FadeOut(m) for m in plain],
                      run_time=Time.FAST + 0.1, rate_func=Ease.EXIT)

        # Adam: CentraleSupelec, then Inria (the internship), then the paper
        self.at("I am Adam")
        self.play(FadeOut(tt, shift=0.3 * UP), names.animate.shift(1.5 * DOWN), run_time=Time.FAST)
        big, ls = card(0, -3.2)
        cs, inria = ls
        slot = [m.get_center() for m in ls]
        cs.move_to(P(-3.2, 0.05))                       # alone first, centred under the name
        zoom_in(0, big, [cs])
        self.at("internship", 0.1)
        self.play(cs.animate.move_to(slot[0]), FadeIn(inria.move_to(slot[1]), shift=0.25 * LEFT),
                  run_time=Time.ENTER, rate_func=Ease.ENTER)
        self.at("published a")
        pp = paper(3.3).move_to(P(3.15, 0.6))
        frame = SurroundingRectangle(pp, buff=0, stroke_color=C.text, stroke_width=Stroke.THIN)
        self.play(FadeIn(Group(pp, frame), shift=0.4 * LEFT), run_time=Time.ENTER, rate_func=Ease.ENTER)

        # Julien: CentraleSupelec and the Paris Brain Institute (PhD), then his paper, laid out like Adam's
        self.at("Julien holds")
        zoom_out(0, big, ls, plain=(Group(pp, frame),))   # the paper: no zoom, just a fade
        big, ls = card(1, -3.2)
        zoom_in(1, big, ls)
        self.at("PhD", -0.2)
        jp = julien_paper(3.7).move_to(P(3.15, 0.45))
        jframe = SurroundingRectangle(jp, buff=0, stroke_color=C.text, stroke_width=Stroke.THIN)
        self.play(FadeIn(Group(jp, jframe), shift=0.4 * LEFT), run_time=Time.ENTER, rate_func=Ease.ENTER)
        # Kenzo: CentraleSupelec and King's College London
        self.at("and Kenzo")
        zoom_out(1, big, ls, plain=(Group(jp, jframe),))
        big, ls = card(2, 0)
        zoom_in(2, big, ls)

        # all three, each with their logos, under the title
        self.at("fresh eyes", 0.5)
        zoom_out(2, big, ls)
        small = [Group(*[logo(n, H[n] * 0.55) for n in LOGOS[i]]).arrange(RIGHT, buff=0.35) for i in range(3)]
        names.shift(1.5 * UP)
        for i, g in enumerate(small):
            g.next_to(names[i], DOWN, buff=0.35)
        names.shift(1.5 * DOWN)
        self.play(FadeIn(tt, shift=0.3 * DOWN), names.animate.shift(1.5 * UP).set_color(C.text),
                  *[FadeIn(g, shift=1.5 * UP) for g in small],          # they rise with their names
                  run_time=Time.ENTER + 0.2, rate_func=Ease.ENTER)
        self.finish()
