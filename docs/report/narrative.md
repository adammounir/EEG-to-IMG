# Story: follow the information

## Introduction

EEG can drive an image generator: an encoder turns the EEG into an image vector, and a generator draws from it.
The images often keep the category of what was seen, but rarely the exact object.
So information is lost somewhere between the brain and the image.
Our question: where is it lost, and where can it be recovered?

Our pipeline:

`EEG signal → encoder (ShallowCNN) → CLIP vector → generator (SDXL-Turbo + IP-Adapter) → image`

It has four links where information can be lost:

1. the signal: which electrodes and moments carry the image;
2. the encoder: how much of it reaches the vector;
3. the hand-off: which vector we give the generator;
4. the generator: how much of its input it keeps.

We test each link in turn.
Data: THINGS-EEG2 (10 subjects, ~16,500 training images), and Alljoined-1 (another headset, about 30× fewer images) to check that results transfer.
Score: 2-way identification of the generated image by DINOv2, an image model the pipeline does not use.
Chance is 0.5. A perfect decoder (images from the true CLIP vector) reaches 1.000.

## Act 1. The gap (E2)

The plain pipeline scores 0.636 on 10 subjects. A perfect decoder scores 1.000.
Every subject is above chance, but far from the ceiling.
The category survives (food, animals, vehicles). The exact object rarely does.
Where is the rest lost?

Figure: seen vs generated images (`E2-grid.jpg`).

## Act 2. Link 1, the signal: not lost here (E3, E4)

We replace one scalp region or one 100 ms window with another image's EEG, and measure the drop.
We do it for the encoder's vector and for the generated image.
Both depend on the same signal: posterior electrodes, 100–400 ms after onset. This matches the visual cortex.
The two maps match within noise. The generator relies on no other part of the signal.
Keeping only the most informative electrodes does not help: all electrodes stay best (E4).

Figure: encoder vs generation maps (`E3-maps.png`).

## Act 3. Link 2, the encoder: a better encoder is not enough (E7)

Decoding into DINOv2 instead of CLIP doubles retrieval (averaged top-1 16 → 34 %).
But the generator reads CLIP vectors.
Translated to CLIP, the advantage is lost: the images do not improve (E7).
So the gain is lost after the encoder, when the vector is handed to the generator.
This is the surprise of the story.

## Act 4. Link 3, the hand-off: this is where the gain is (E1, E5, E6, E8, E12)

Clue (E1): training in the generator's raw space doubles retrieval there, but the images do not improve (subject 0: 0.589 → 0.574).
Its vectors do not look like real image vectors.
So the generator needs realistic inputs.

Our idea: correct the vector itself, and leave the encoder and the generator unchanged.
It comes from MaskInversion, which optimises an embedding at test time while the model stays frozen.
MaskInversion knows its target. We do not: the seen image is unknown at test time.
So every correction uses training images only.

Snapping is the simplest version: the mean of the 20 real training-image vectors nearest to the prediction. No training (E5).
Images improve in every subject: 0.636 → 0.714. Same gain on Alljoined: 0.633 → 0.712.
The learned version is an MLP trained on the encoder's errors, on images it never trained on (E6).
It gives the best images on THINGS-EEG2: 0.724, all 10 subjects.
On validation images, it beats a diffusion prior, the usual tool for this step.
But it learns how THINGS encoders err.
On Alljoined it fails zero-shot (0.621), and works once fine-tuned on Alljoined training images (0.676, E8). Snapping stays best there.
A better encoder adds little once the hand-off works.
Snapping from the DINOv2 encoder gives only slightly better images than from the CLIP encoder (E12).

Figure: seen | plain | snapped | corrected (`E6-E7-sub4.jpg`, `E8-alljoined.jpg`).
Animation: the prediction moving onto the cloud of real image vectors.

## Act 5. Link 4, the generator: a limit we cannot move from outside (E10)

Even corrected, information is lost inside the generator.
The MLP's vectors score 0.93 in CLIP space. Their images score 0.72.
A generated image keeps only part of its input (cosine 0.385 with it).
A test-time loop on the generator's input, the closest to MaskInversion, diverges (E10).
A correction learned through an emulator of the generator fails too.
Next step: fine-tune the generator on EEG predictions.

## Act 6. The scoreboard (E11)

The papers' 8 metrics confirm the ranking.
Rescaled from chance (0 %) to a perfect decoder (100 %), high-level scores rise from about 20 % to about a third, on both datasets.

| High-level share | THINGS-EEG2 | Alljoined |
|---|---|---|
| Plain (E2) | 21 % | 20 % |
| Snap (E5) | 31 % | 32 % |
| Learned correction (E6 / E8) | 32 % | 25 % |
| DINOv2 encoder + snap (E12) | 34 % | 32 % |

The clear gains all come from the hand-off.

## Conclusion

Following the information link by link answers our question.

- Signal: the image uses the same EEG as the encoder.
- Encoder: a twice better encoder barely changes the images.
- Hand-off: correcting the vector gives every clear gain, on both datasets.
- Generator: it keeps only part of its input. This is the next limit.

Our approach is original in two ways.
First, we map what drives the generated image, not only the encoder. To our knowledge, this had not been measured.
Second, we improve the images without retraining the encoder or the generator: we correct the vector between them.
The idea comes from MaskInversion, which optimises an embedding while the model stays frozen.
But at test time we do not know the seen image.
So we correct from training images only: their nearest vectors (snapping), or the encoder's errors on them (learned correction).
This gives the best images of all our methods, on both datasets, and never uses a test image.

The EEG takes the images about a third of the way to a perfect decoder.
The category survives. The exact object rarely does.

---

## Notes for the team

Left out of the main text (appendix, one line each):

- E6b, MLP then snapping: the two gains do not add up.
- E9, alignment of subjects: small effect, three seeds, fits no link.
- E4 details: the held-out subjects, the 0.1–0.6 s window.

Why this arc works:

- Every act answers the same question: where is the information lost?
- The failures carry the story: E3, E4 and E7 rule out a link; E10 locates the last limit.
- It ends on one claim and one honest limit: fix the hand-off; the generator keeps only part of its input.
