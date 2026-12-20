"""End of the video, after the main voice: how the video was made (Adam's voice, clean_v2/adam_9.wav, laid in by
build.py VOICE_AT seconds into this part), then "Thank you" with the references set as a paper's bibliography.

1. How it was made, on the words of the voice (Whisper times of adam_9, in seconds from the start of the clip):
   "Every animation" 4.7: a few real lines of this kit (nets.py), and the network they draw, built line by line;
   "using Manim" 9.1: the Manim Community banner, the library that grew out of 3Blue1Brown's own;
   "We then recorded" 15.0: a waveform of the voice and a timeline of the parts, edited together.
2. Thank you: the three of us, the repository, and the numbered references of the script (Google Doc "EEG-to-IMG
   video script v2", section "Final slide").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from nets import *  # noqa: E402,F403

VOICE_AT = 0.6          # the voice starts this long after the part (build.py)
END_LEN = 38.0
REPO = "github.com/adammounir/EEG-to-IMG"

SNIPPET = '''net = MLPNet(-2.4, .6, y, 1.3, color=MLP)
self.play(*net.build())      # neurons, then every weight
net.live()
self.play(net.clock.animate.set_value(1))  # forward pass'''

# authors, title, venue (italic), year
REFS = [
    (r"Y.~Takagi and S.~Nishimoto", "High-resolution image reconstruction with latent diffusion models from human brain activity", "CVPR", "2023"),
    (r"P.~S.~Scotti et al.", r"Reconstructing the mind's eye: fMRI-to-image with contrastive learning and diffusion priors", "NeurIPS", "2023"),
    (r"G.~Buzs\'aki, C.~A.~Anastassiou and C.~Koch", "The origin of extracellular fields and currents: EEG, ECoG, LFP and spikes",
     "Nature Reviews Neuroscience", "2012"),
    (r"P.~L.~Nunez and R.~Srinivasan", "Electric Fields of the Brain: The Neurophysics of EEG", "Oxford University Press", "2006"),
    (r"S.~J.~Luck", "An Introduction to the Event-Related Potential Technique", "MIT Press", "2014"),
    (r"A.~T.~Gifford et al.", "A large and rich EEG dataset for modeling human visual object recognition", "NeuroImage", "2022"),
    (r"J.~Xu et al.", "Alljoined: a dataset for EEG-to-image decoding", "arXiv:2404.05553", "2024"),
    (r"R.~T.~Schirrmeister et al.", "Deep learning with convolutional neural networks for EEG decoding and visualization",
     "Human Brain Mapping", "2017"),
    (r"Y.~Song et al.", "Decoding natural images from EEG for object recognition", "ICLR", "2024"),
    (r"W.~Bousselham et al.", "MaskInversion: localized embeddings via optimization of explainability maps", "ICLR", "2026"),
    (r"A.~Radford et al.", "Learning transferable visual models from natural language supervision", "ICML", "2021"),
    (r"A.~Sauer et al.", "Adversarial diffusion distillation", "ECCV", "2024"),
    (r"H.~Ye et al.", "IP-Adapter: text compatible image prompt adapter for text-to-image diffusion models", "arXiv:2308.06721", "2023"),
    (r"M.~Oquab et al.", "DINOv2: learning robust visual features without supervision", "TMLR", "2024"),
    (r"A.~Ramesh et al.", "Hierarchical text-conditional image generation with CLIP latents", "arXiv:2204.06125", "2022"),
]


class B9End(VideoScene):
    def construct(self):
        self.t0 = self.renderer.time
        self.made()
        self.thanks()
        rest = END_LEN - (self.renderer.time - self.t0)
        if rest > 0:
            self.wait(rest)

    def until(self, t, lead=.25):
        """Wait until the voice reaches t seconds (minus lead)."""
        dt = self.t0 + VOICE_AT + t - lead - self.renderer.time
        if dt > 1 / 30:
            self.wait(dt)

    # ------------------------------------------------------------------ 1. how it was made
    def made(self):
        head = text("How this video was made", Size.SECTION).move_to(P(0, 3.2))
        self.play(FadeIn(head, shift=.2 * DOWN), run_time=.9)
        # "Every animation you saw in this video was coded in Python": the code, and what it draws
        code = Code(code_string=SNIPPET, language="python", formatter_style="monokai", add_line_numbers=False,
                    background="window", background_config={"fill_color": C.surface, "stroke_color": C.line},
                    paragraph_config={"font": "Menlo", "font_size": 20})
        code.scale_to_fit_width(6.6).move_to(P(-3.3, .55))
        net = MLPNet(1.4, 5.6, .55, 2.5, layers=(6, 9, 9, 6), color=MLP, seed=2)
        lines = code.code_lines if hasattr(code, "code_lines") else code[2]

        def hl(m):
            r = Rectangle(width=code.width - .3, height=m.height + .1, stroke_width=0, fill_color=MLP, fill_opacity=.22)
            return r.move_to(P(code.get_x(), m.get_y()))
        bar = hl(lines[0])
        self.until(4.68)
        self.play(FadeIn(code, shift=.2 * RIGHT), FadeIn(bar), run_time=.8)
        self.play(*net.build()[: len(net.nodes)], run_time=.9)
        self.play(bar.animate.become(hl(lines[1])), *net.build()[len(net.nodes):], run_time=1.3)
        net.live()
        self.play(bar.animate.become(hl(VGroup(lines[2], lines[3]))), run_time=.4)
        self.play(net.clock.animate(rate_func=linear).set_value(1.1), run_time=1.3)
        # "using Manim, the open-source library that grew out from 3Blue1Brown's work"
        banner = ManimBanner(dark_theme=True).scale(.3).move_to(P(-2.2, -2.55))
        cap = VGroup(label("Manim Community, open source", C.text, Size.CAPTION),
                     label("grew out of 3Blue1Brown's own animation library", C.muted)).arrange(DOWN, buff=.08, aligned_edge=LEFT)
        cap.move_to(P(2.6, -2.55))
        self.until(9.13)
        self.play(banner.create(), run_time=1.4)
        self.play(banner.expand(), FadeIn(cap, shift=.1 * LEFT), run_time=1.0)
        net.clock.set_value(-.2)
        self.play(net.clock.animate(rate_func=linear).set_value(1.1), run_time=1.2)
        # "We then recorded the voice-over and edited everything together by hand."
        self.until(14.96)
        self.play(FadeOut(Group(code, bar, net, banner, cap)), run_time=.5)
        rng = np.random.default_rng(4)
        n = 120
        env = np.abs(np.sin(np.linspace(0, 9, n))) * .7 + .3 * rng.random(n)
        env[(np.arange(n) % 37) > 31] *= .08                  # pauses between sentences
        wav = VGroup(*[Line(P(-5.2 + 10.4 * k / n, -e * .55 + .9), P(-5.2 + 10.4 * k / n, e * .55 + .9)) for k, e in enumerate(env)])
        wav.set_stroke(C.text, 2.6, .85)
        mic = label("voice-over", C.muted, Size.CAPTION).next_to(wav, UP, buff=.25).align_to(wav, LEFT)
        cols_ = [C.eeg, PLAIN, MLP, TRUE, SNAP, C.cnn, C.text, C.muted]
        w = [1.0, 1.5, 1.2, 1.4, 1.1, 1.6, 1.3, .8]
        x0 = -5.2
        clips = VGroup()
        for k, (c_, ww) in enumerate(zip(cols_, w)):
            ww = ww * 10.4 / sum(w)
            clips.add(RoundedRectangle(width=ww - .08, height=.5, corner_radius=.08, stroke_width=0, fill_color=c_, fill_opacity=.55)
                      .move_to(P(x0 + ww / 2, -1.0)))
            x0 += ww
        shuffled = clips.copy()
        for k, c_ in enumerate(shuffled):
            c_.shift(P(rng.uniform(-.6, .6), rng.uniform(-.9, .9)))
        tl = label("edited by hand", C.muted, Size.CAPTION).next_to(clips, DOWN, buff=.3).align_to(clips, LEFT)
        play = Line(P(-5.2, 1.9), P(-5.2, -1.4)).set_stroke(C.text, 2.5)
        self.play(LaggedStart(*[GrowFromCenter(l_) for l_ in wav], lag_ratio=.01), FadeIn(mic), run_time=1.2)
        self.add(shuffled)
        self.play(FadeIn(shuffled, lag_ratio=.1), FadeIn(tl), run_time=.6)
        self.play(*[Transform(a, b) for a, b in zip(shuffled, clips)], run_time=1.2)
        self.add(play)
        self.play(play.animate(rate_func=linear).shift(10.4 * RIGHT), run_time=2.2)
        self.until(20.4, lead=0)
        self.play(FadeOut(Group(*self.mobjects)), run_time=.6)

    # ------------------------------------------------------------------ 2. thank you, repository, references
    def thanks(self):
        title = text("Thank you", Size.TITLE).move_to(P(0, 3.25))
        names = label("Julien Pigeon, Adam Mounir, Kenzo Dubreuil, CentraleSupélec", C.muted, Size.CAPTION).next_to(title, DOWN, buff=.18)
        repo = VGroup(label("code", C.muted, Size.CAPTION), text(REPO, Size.CAPTION, C.eeg)).arrange(RIGHT, buff=.25)
        repo.next_to(names, DOWN, buff=.2)
        rh = text(r"\textsc{References}", 26, C.text).move_to(P(0, 1.55))
        rule = Line(P(-6.6, 1.3), P(6.6, 1.3)).set_stroke(C.line, 1.5)

        def entry(k, a, t_, v, y):
            body = rf"{a}{'' if a.endswith('.') else '.'} {t_}. \textit{{{v}}}, {y}."
            num = text(rf"[{k}]", 17, C.muted)
            txt = text(rf"\parbox[t]{{8.6cm}}{{\raggedright {body}}}", 17, C.text)
            return VGroup(num, txt).arrange(RIGHT, buff=.15, aligned_edge=UP)
        es = [entry(k + 1, *r) for k, r in enumerate(REFS)]
        half = (len(es) + 1) // 2
        cols = [VGroup(*es[:half]).arrange(DOWN, buff=.11, aligned_edge=LEFT),
                VGroup(*es[half:]).arrange(DOWN, buff=.11, aligned_edge=LEFT)]
        body = VGroup(*cols).arrange(RIGHT, buff=.45, aligned_edge=UP)
        body.scale_to_fit_width(min(body.width, 13.2)).next_to(rule, DOWN, buff=.2)
        if body.get_bottom()[1] < -3.85:
            body.scale((rule.get_y() - .2 + 3.85) / body.height).next_to(rule, DOWN, buff=.2)
        self.play(FadeIn(title, shift=.2 * DOWN), run_time=.8)
        self.play(FadeIn(names), FadeIn(repo, shift=.1 * UP), run_time=.7)
        self.play(FadeIn(rh), Create(rule), run_time=.6)
        self.play(LaggedStart(*[FadeIn(e, shift=.08 * UP) for e in es], lag_ratio=.12), run_time=2.6)
