# Video: graphic charter

Theme, reusable components and animation conventions for the project video, made with
[Manim Community](https://docs.manim.community/). The video itself is not here yet: this folder
is the kit to build it.

![Palette](stills/01_palette.png)

## Install

You need Python 3.11+, a LaTeX distribution with `newtx` and `dvisvgm` (TeX Live or MacTeX full),
and the libraries that Manim builds against. `ffmpeg` is only used for the GIF preview.

```bash
# macOS
brew install cairo pango pkgconf ffmpeg
# Ubuntu / Debian
sudo apt install build-essential python3-dev libcairo2-dev libpango1.0-dev pkg-config ffmpeg texlive-full

cd video
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
manim checkhealth
```

## Render

Always run from `video/`, so that Manim reads `manim.cfg`.

```bash
manim -pql scenes/pipeline_demo.py PipelineDemo                  # quick preview
manim -qh scenes/pipeline_demo.py PipelineDemo                   # 1080p
manim -qh --save_sections scenes/pipeline_demo.py PipelineDemo   # one file per step, for editing
manim -pql scenes/style_guide.py StyleGuide                      # animated tour of the charter
manim -pql -s scenes/style_guide.py S09_Losses                   # a single board
```

Outputs go to `media/`, which is not committed. `-qh` renders at 60 fps; add `--fps 30` for the
final 30 fps files.

To update the committed files:

```bash
manim -s -qh -a scenes/style_guide.py
for f in media/images/style_guide/S[01]*.png; do
  n=$(basename "$f"); n=${n%%_ManimCE*}
  cp "$f" "stills/$(echo "${n#S}" | tr A-Z a-z).png"
done

manim -ql scenes/pipeline_demo.py PipelineDemo
cp media/videos/pipeline_demo/480p15/PipelineDemo.mp4 previews/pipeline_demo.mp4
ffmpeg -y -i previews/pipeline_demo.mp4 -vf "fps=12,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" previews/pipeline_demo.gif
```

## Write a scene

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from style import Block, C, Caption, Time, VideoScene, enter


class MyScene(VideoScene):  # not Scene: VideoScene applies the theme
    def construct(self):
        self.next_section("intro")
        self.play(enter(Block("CNN", "ours", color=C.cnn), Caption("One line, one idea.")))
        self.wait(Time.HOLD)
```

## Conventions

**Colour.** One colour is one concept, in the whole video. Scenes use `C.<name>`, never a hex code.

| Name | Colour | Meaning |
|---|---|---|
| `C.eeg` | `#56B4E9` sky blue | EEG, brain, encoder side, *z* |
| `C.image` | `#E69F00` orange | image, vision, DINOv2 vector *y* |
| `C.cnn` | `#4E74FF` blue | CNN |
| `C.transformer` | `#F77CB0` pink | Transformer |
| `C.mse` | `#F0E442` yellow | MSE loss |
| `C.clip` | `#009E73` green | CLIP loss |
| `C.wrong` | `#D55E00` vermillion | wrong answer, with a cross |
| `C.correct` | `#FFFFFF` white | right answer: thick outline and check mark, never green |
| `C.frozen` | `#98A2AE` grey | pretrained and frozen: dashed border, lock, "frozen" |

Colour never works alone: add a label, an icon or a border style. The seven concept colours have
a contrast of at least 4.5:1 on the background and stay distinct in simulated deuteranopia and
protanopia.

**Blocks**, as in Figure 1 of the proposal: tinted with a solid border = written by us; grey with a
dashed border = pretrained and frozen; thin plain border = data.

**Text.** LaTeX, Times (`newtx`), through `text()` and `math()`. Sizes: `Size.TITLE`, `SECTION`,
`BODY`, `CAPTION`, and `LABEL` as the minimum. Colour part of an equation with `\eeg{z}`,
`\img{y}`, `\cnn{}`, `\tfm{}`, `\mse{}`, `\clip{}`.

**Layout.** Title at the top (`place_title`), content in the middle, a one-line `Caption` at the
bottom. `columns(n)` gives the centres of *n* columns.

**Rhythm.** Durations come from `Time`, entrances and exits from `enter`, `enter_group`, `leave` and
`swap`. Call `self.next_section()` at each step.

**Honesty.** All the signals and scores drawn by the components are synthetic, and say "simulated"
or "illustrative" on screen. `ResultsTable` shows "to measure" until we pass real numbers.

**Light theme.** `VIDEO_THEME=light manim ...` works, but it is a draft: MSE and Image are too close
in it.

## Components

| Component | What it shows |
|---|---|
| `Block` | a block of the pipeline: `kind="ours"`, `"frozen"` or `"data"` |
| `FlowArrow` | an arrow; `flow(arrow)` sends a dot of data along it |
| `EEGTraces` | simulated multichannel EEG, from -0.2 to 0.8 s, with image onset |
| `EEGMatrix` | the same trial as a 64 x 120 heatmap; `traces_to_matrix()` links the two |
| `EmbeddingVector` | a vector of R^1536 (*z* or *y*) as a strip of cells |
| `ImageCard` | a placeholder photo; `mark("correct")` or `mark("wrong")` |
| `ConvKernel` | a temporal or spatial convolution window; `slide()` moves it |
| `PatchTokens` | 10 patches, then 10 tokens, positional embeddings and `attention()` arcs |
| `SimilarityMatrix` | the B x B matrix of CLIP, with its diagonal outlined |
| `RankingList` | test images sorted by similarity, with the Top-1 and Top-5 windows |
| `ResultsTable` | encoder x (MSE, CLIP); `reveal()` fills a cell |
| `TitleCard`, `SectionCard` | full-screen cards; the second one has a progress bar |
| `Caption`, `EquationCard` | one-line caption; equation with a short explanation |

All the boards are in [`stills/`](stills), and the demo in
[`previews/pipeline_demo.mp4`](previews/pipeline_demo.mp4).
