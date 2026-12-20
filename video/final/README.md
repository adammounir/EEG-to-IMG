# Final video (script V2)

One scene per block of the script, timed on the voice of `audio/out_v2/soundtrack.wav`.

| Block | Voice | Scene |
|---|---|---|
| 1 | Adam | [`b1_open.py`](b1_open.py) |
| 2, 3 | Kenzo | [`b2_b3_kenzo.py`](b2_b3_kenzo.py) (provisional timing, see below) |
| 4 | Julien | [`b4_mlp.py`](b4_mlp.py) |
| 5 | Julien | [`b5_results.py`](b5_results.py) |
| 6 | Julien | [`b6_baselines.py`](b6_baselines.py) |
| 7 | Adam | [`b7_alljoined.py`](b7_alljoined.py) |
| 8 | Adam | [`b8_conclusion.py`](b8_conclusion.py) |

## Build

From `video/`:

```bash
.venv/bin/python final/build.py          # everything, 1080p
.venv/bin/python final/build.py 5        # render block 5 again, then the whole video
.venv/bin/python final/build.py -q l 5   # quick silent check of block 5, written in media/ only
```

The video is written to `final/out/` (not committed): `eeg_to_img_1080p30.mp4` is the full video, and `part_N_1080p30.mp4` is part N with its own stretch of the soundtrack, for reviewing one part at a time. `final/out/silent/` keeps the silent parts that the full video is assembled from. `--no-render` rebuilds those files without running Manim. `final/part_texts.py` writes `part_N.txt`, which holds the spoken text of each part with timings.

## Shared drawings

- `nets.py`: the networks drawn layer by layer (`EncoderNet`, `GeneratorNet` with its forward pass `Pass`, `MLPNet`) and `Wall`, the test images as a grid where single images light up or fall.
- `people3d.py`: the MRI scanner, the person walking with an EEG cap, the busts of the subjects (`bust`) and the translucent skull around the brain (`skull_on`), in 3-D.
- `space3d.py`: the CLIP latent space in perspective (`Space3D`): floor grid, vectors as arrows, photos at their tips, a camera that turns.
- `tag()` in `common.py` draws nothing any more: no "illustration" or "simulated" label on screen, in any part. Say in the docstring of the scene what is an illustration.

Used in block 2. `Pipeline` in `common.py` is the older version, with boxes.

## Timing on the voice

A scene waits for a word of the voice with `self.at("words")`. The times of the words come from
Whisper and are kept in `cues/<block>.json`.
`cues/blocks.json` (written by `build.py`) says when each block starts in the soundtrack.

### Pacing (Adam, 19 Dec)

Clear visuals matter more than a short video (13–14 min is fine). So the voice leaves room:

- `audio/cues_v2.json` sets a pause of at least `sentence_pause` (1.3 s) after every sentence and
  `comma_pause` (0.55 s) after every comma, plus longer `beats` (up to 2.5 s) after the key visuals;
- every scene but block 2 is `class BX(Elastic, Sync)`: [`elastic.py`](elastic.py) measures, in a
  quick pass without drawing, each stretch between two cues, then plays its animations slower
  (up to x1.8) so they fill the time the voice leaves, ending 0.35 s before the next cue.

Where a visual still feels rushed, add a beat after the sentence in `cues_v2.json`, rebuild the
soundtrack and carry the cues over (below). The scene then slows down by itself.

### When the soundtrack changes

1. rebuild the soundtrack: in `audio/`,
   `CLEAN=clean_v2 OUT=out_v2 CUES=cues_v2.json TRANSCRIPTS=transcripts_v2 .venv-enhance/bin/python -I assemble.py`
   (keep a copy of the previous `cues_v2.json`);
2. carry the word cues over with `audio/remap_cues.py <previous cues_v2.json> cues_v2.json ../final/cues <raw words>`.
   The assembly only changes pause lengths, so the checked words of `cues/*.json` keep exact times.
   For a new recording, run Whisper with word times on the raw clean clip (not on the block file:
   its long pauses throw the word times off by seconds), convert with `audio/words2cues.py` into
   `<raw words>/<clip>.json`, and fix misheard terms (THINGS-EEG2, Alljoined-1...) in the cue file;

   ```bash
   whisper-cli -m audio/models/whisper/ggml-large-v3-turbo-q5_0.bin -l en -f audio/transcripts_v2/kenzo_2.16k.wav \
       -ml 1 -sow -oj -ojf -dtw large.v3.turbo -of <tmp>/kenzo_2_dtw
   ```
3. if the voice uses other words than the script, change the matching `self.at(...)` phrases;
4. build again.

## Colours of the methods

| | Colour | Name in `common.py` |
|---|---|---|
| plain vector (encoder) | sky blue `C.eeg` | `PLAIN` |
| MLP, our correction | pink `C.transformer` (no Transformer in this video) | `MLP` |
| snapping, real training vectors | orange `C.image` | `SNAP` |
| seen image, true vector | white `C.correct` | `TRUE` |
| other baselines | grey `C.frozen` | `OTHER` |

Every number is from the report or from `results/experiments/E16-*` (branch `julien`). Clouds of
points, vector fans, the EEG and the similarity matrix are illustrations; the docstring of each scene says which (no label on screen).
