# Video: graphic charter

The look of the project video, made with [Manim Community](https://docs.manim.community/): a theme,
reusable pieces, and the scenes built with them. The boards in [`stills/`](stills) come from the
code of the scenes, so the charter always matches the videos.

| Scene | Video | What it explains |
|---|---|---|
| [`pipeline_train_test.py`](scenes/pipeline_train_test.py) | [1 min 31](previews/pipeline_train_test.mp4) | training, then test: *z*, one *y* per test image, ranking, prediction, Top-1 and Top-5 |
| [`eeg_timeline.py`](scenes/eeg_timeline.py) | [37 s](previews/eeg_timeline.mp4) | what happens in the brain during the second of EEG we use |
| [`loss_landscapes.py`](scenes/loss_landscapes.py) | [24 s](previews/loss_landscapes.mp4) | MSE and CLIP as two landscapes, for a toy encoder |
| [`losses_explained.py`](scenes/losses_explained.py) | [1 min 51](previews/losses_explained.mp4) | what MSE and CLIP read in a batch, the temperature, the same photo twice, and an ambiguous EEG |
| [`inside_cnn.py`](scenes/inside_cnn.py) | [1 min 33](previews/inside_cnn.mp4) | why the CNN reads time, then space, then averages, and why it uses dropout |

![Pipeline](stills/07_pipeline.png)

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
manim -pql scenes/pipeline_train_test.py PipelineTrainTest        # quick preview
manim -qh --fps 30 scenes/pipeline_train_test.py PipelineTrainTest # 1080p
manim -pql -s scenes/style_guide.py S04_Rhythm                    # a single board
```

Outputs go to `media/`, which is not committed. To update the committed files:

```bash
# boards
manim -s -qh -a scenes/style_guide.py
for f in media/images/style_guide/S*.png; do
  n=$(basename "$f"); n=${n%%_ManimCE*}
  cp "$f" "stills/$(echo "${n#S}" | tr A-Z a-z).png"
done

# one video and its GIF (fps: 8 for the pipeline, 10 for the timeline, 12 for the landscapes, 8 at 720 px and 96 colours for the losses and the CNN)
ffmpeg -y -i media/videos/eeg_timeline/1080p30/EEGTimeline.mp4 -c:v libx264 -crf 23 -preset slow -pix_fmt yuv420p -movflags +faststart previews/eeg_timeline.mp4
ffmpeg -y -i previews/eeg_timeline.mp4 -vf "fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" previews/eeg_timeline.gif
```

## Next videos

The goal: every training choice is explained and justified in the final video. Nothing below is started.

| # | Scene | What it would show | Needs |
|---|---|---|---|
| 1 | Inside the Transformer | ten tokens of 0.1 s, attention between them, why we add the position | nothing |
| 2 | Overfitting and early stopping | training and validation curves that split, and the epoch we keep | nothing for a toy version, real curves for the final one |
| 3 | Results | CNN and Transformer with MSE and CLIP, next to chance and EEGNet, with real Top-5 examples | the final runs, with `--save-preds` |
| 4 | Why DINOv2 | close vectors for photos that look alike, and why we freeze it | the choice of the target: DINOv2 or CLIP ViT-H/14 |
| 5 | Split by image | why a photo seen in training must never be in the test set | nothing |
| 6 | From *z* to a picture | the image generation of `generate.py` | a choice: do we show it? |

Scenes 1, 2 and 3 come first. Scenes 4 and 5 can become still images if time is short.

Still images with a voice-over are enough for the training setup (AdamW, weight decay, gradient
clipping, three seeds) and for CNN vs Transformer side by side.

## Write a scene

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from manim import *
from style import *


class MyScene(VideoScene):  # not Scene: VideoScene applies the theme
    def construct(self):
        photo = Photo("dog", 2, P(-3, 0))
        y = Vol(2, 0, .2, 1.95, .42, C.image, rows=16, values=np.random.rand(16, 1))
        self.play(FadeIn(photo), FadeIn(Caption("One photo gives one vector.")))
        self.play(GrowArrow(arrow(P(-1.8, 0), P(1.8, 0))), FadeIn(y))
        self.wait(Time.READ)
```

## Conventions

**Colour.** One colour is one concept, in the whole video. Scenes use `C.<name>`, never a hex code.

| Name | Colour | Meaning |
|---|---|---|
| `C.eeg` | `#56B4E9` sky blue | EEG, encoder side, *z*; frame of the **predicted** image |
| `C.image` | `#E69F00` orange | image, DINOv2 vector *y* |
| `C.cnn` | `#4E74FF` blue | CNN |
| `C.transformer` | `#F77CB0` pink | Transformer |
| `C.mse` | `#F0E442` yellow | MSE loss |
| `C.clip` | `#009E73` green | CLIP loss |
| `C.wrong` | `#D55E00` vermillion | wrong answer, with a cross |
| `C.correct` | `#FFFFFF` white | frame of the image **really seen**, check mark; never green |
| `C.frozen` | `#98A2AE` grey | pretrained and frozen: snowflake and the word "frozen" |
| `LOBES` | coral, violet, teal | areas of the cortex, only on the brain and its legend |

Colour never works alone: add a name, a frame or an icon. The seven concept colours have a contrast
of at least 4.5:1 on the background and stay distinct in simulated deuteranopia and protanopia.

**Networks** are 3-D boxes, linked to each other. Slices of a CNN box are feature maps, slabs of a
Transformer box are tokens, cells are neurons. White lines show what one neuron reads in the layer
before. The output vector appears before the links that fill it.

**Photos** are real COCO photos (CC BY 2.0). Add the author to [`assets/CREDITS.md`](assets/CREDITS.md)
for each new one. No logo, no drawn placeholder.

**Rhythm.** One idea at a time: one thing moves, the rest is darkened (`veil`), and a short sentence
says what happens. Leave `Time.READ` to read it. When a step repeats, show the first example slowly
and the next ones faster. Do not stop between two layers. Cameras turn slowly.

**Text.** LaTeX, Times (`newtx`), through `text()` and `math()`. Sizes: `Size.TITLE`, `SECTION`,
`BODY`, `CAPTION`, `STEP` (sentence of a step) and `LABEL` as the minimum. Colour part of an equation
with `\eeg{z}`, `\img{y}`, `\cnn{}`, `\tfm{}`, `\mse{}`, `\clip{}`.

**Layout.** Title at the top, content in the middle, a one-line `Caption` at the bottom. When the
figure needs the whole frame, title and caption leave, and the sentence goes beside the figure.

**Honesty.** The EEG, the brain activity, the similarities and the ranking are illustrations, and say
"simulated", "illustration", "toy" or "illustrative example" on screen. `ResultsTable` shows
"to measure" until we pass real numbers.

**Light theme.** `VIDEO_THEME=light manim ...` is only a draft.

## Pieces

| Piece | What it shows |
|---|---|
| `Photo`, `photo_frame` | a COCO photo; frame of the predicted or of the seen image |
| `Img` | a matrix (EEG, activations) on any face; `Reveal` uncovers it along time |
| `Vol` | a 3-D layer, or a vector when it is thin |
| `Tokens` | a layer of the Transformer, one slab per token |
| `beam`, `patch` | the window of a convolution and the neuron it feeds |
| `arrow`, `curved`, `elbow` | data going in, choice between two encoders, vector going to the loss |
| `frozen_tag`, `snowflake` | "frozen" |
| `lines` | the sentence of a step |
| `Net`, `veil` (`pipeline_train_test.py`) | the whole pipeline, and the shade over the lane that waits |
| `Brain` (`style/brain.py`) | 3-D cortex with the activity of three areas |
| `Renderer`, `Plot` (`style/landscape.py`) | loss landscapes |
| `Sphere`, `ball_descent` (`style/sphere.py`) | a loss as the colour of a sphere, and the path of *z* on it |
| `Scalp`, `topography` (`style/scalp.py`) | the 64 electrodes seen from above, with one weight or one value each |
| `SimilarityMatrix`, `EquationCard`, `ResultsTable` | losses and results |
| `TitleCard`, `SectionCard`, `Caption`, `Board` | cards, caption, board of the charter |
