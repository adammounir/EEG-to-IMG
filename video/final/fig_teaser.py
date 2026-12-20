"""Figure 1 of the report, drawn with the networks of the video (video/final/nets.py), light theme.

    cd video && VIDEO_THEME=light .venv/bin/manim -s -r 4125,720 --media_dir /tmp/teaser final/fig_teaser.py Teaser

The PNG (600 dpi, 6.875 x 1.2 in) becomes docs/report/fig/pipeline.pdf (PIL: Image.save(..., resolution=600)).

THINGS-EEG2 subject 4, flamingo (column 3 of the E6/E7 grid): seen | plain | after MLP (E16), as in the old figure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nets import *  # noqa: E402,F403

FW = 17.0
config.frame_width = FW
config.frame_height = FW * config.pixel_height / config.pixel_width

BLUE, ORANGE = "#2f6db5", "#e0663a"     # plain / after MLP, as in the report's other figures
NY, S = .2, .62
XE, XZ, XV, XG = -6.5, -3.1, 1.35, 2.35
L1, L2 = 24, 21                         # font sizes: about 7.5 pt and 6.5 pt in print
YL = -.6                               # labels under the pipeline


def lab(title, detail=None, color=None, x=0.0, y=YL, frozen=False):
    g = VGroup(label(title, color or C.text, L1))
    if detail or frozen:
        for line in (detail or "").split("|"):
            if line:
                g.add(label(line, C.muted, L2))
        if frozen:
            g.add(frozen_tag(L2))
    return g.arrange(DOWN, buff=.06).move_to(P(x, y), aligned_edge=UP)


def soften(mlp, color):
    """Light background: negative weights in light grey, neurons tinted from white."""
    for E in mlp.edges:
        for e in E:
            if ManimColor(e.get_stroke_color()).to_hex().lower() == ManimColor(C.text).to_hex().lower():
                e.set_stroke(color="#B9C0C8")
    for N, act in zip(mlp.nodes, mlp.act):
        for d, a in zip(N, act):
            d.set_fill(interpolate_color(ManimColor("#FFFFFF"), ManimColor(color), .85 * a), 1)


class Teaser(Scene):
    def construct(self):
        self.camera.background_color = "#FFFFFF"
        y = NY
        # seen image -> EEG and encoder
        seen = tile("things_flamingo_seen", 1.2, P(-7.85, y), C.text, 2.5)
        enc = EncoderNet(XE, y, S)
        z = column(BLUE, XZ, y, .72, seed=23)
        fan = enc.fan(z)
        a0 = Arrow(P(-7.15, y), P(XE - .15, y), buff=0, stroke_width=2.2, color=C.muted, tip_length=.14,
                   max_tip_length_to_length_ratio=1)

        # the MLP and its skip
        mlp = MLPNet(-2.4, .6, y, 1.3, color=ORANGE, r=.062)
        mlp.clock.set_value(1.0)
        mlp.style()
        soften(mlp, ORANGE)
        v1 = column(ORANGE, XV, y, .72, seed=31)
        w_in, w_out = mlp.wires(z, "in"), mlp.wires(v1, "out")
        skip = curved(z.top(.5, .5) + .08 * UP, v1.top(.5, .5) + .08 * UP, -PI / 8, C.text, 2.2, tip=.15)
        plus = VGroup(Circle(.14, color=C.text, stroke_width=2.4).set_fill("#FFFFFF", 1),
                      math("+", L1)).move_to(skip.point_from_proportion(.5))

        # generator, fed by the corrected vector
        gen = GeneratorNet(XG, y, S, "things_flamingo_mlp", ORANGE)
        wire = gen.wire(v1.top(.5, .5), ORANGE, 2.2)

        # outputs
        xo = XG + 3.56 * S + 1.6
        plain = tile("things_flamingo_plain", 1.2, P(xo, y), BLUE, 3)
        after = tile("things_flamingo_mlp", 1.2, P(xo + 1.35, y), ORANGE, 3)
        a1 = Arrow(P(XG + 3.56 * S + .42, y), P(xo - .67, y), buff=0, stroke_width=2.2, color=C.muted, tip_length=.14,
                   max_tip_length_to_length_ratio=1)

        self.add(seen, a0, enc, fan, z, w_in, mlp, w_out, v1, skip, plus, gen, wire, a1, plain, after)

        # labels
        e_lab = lab("encoder", "ShallowCNN", C.cnn, XE + 1.6, frozen=True)
        g_lab = lab("SDXL-Turbo", "+ IP-Adapter", C.text, XG + 1.1, frozen=True)
        labels = VGroup(
            lab("seen image", None, C.text, -7.85),
            lab("EEG", "63 electrodes|1 s", C.eeg, XE - .1),
            e_lab,
            lab("plain vector", "CLIP, 1024-d", BLUE, XZ),
            lab("MLP (ours)", "residual, 2 blocks of 2048", ORANGE, -.9),
            lab("corrected", "vector", ORANGE, XV),
            g_lab,
            lab("plain", None, BLUE, xo),
            lab("after MLP", None, ORANGE, xo + 1.35),
        )
        self.add(labels)
        everything = Group(*self.mobjects)
        everything.shift(-(everything.get_left()[0] + everything.get_right()[0]) / 2 * RIGHT)
