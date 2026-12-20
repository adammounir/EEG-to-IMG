# Experiments

One file per experiment: question, why, method, results, conclusion. Numbers come from `runs/` and `data/generated/` (summarized in [runs.csv](../runs.csv), [images.csv](../images.csv), and [benchmark.md](../benchmark.md)). Raw generated images live in `data/` (git-ignored).

| | Experiment | File |
|---|---|---|
| E1 | Target space: z-scored or raw CLIP embeddings | [E1-target-space.md](E1-target-space.md) |
| E2 | Baseline on 10 subjects | [E2-baseline.md](E2-baseline.md) |
| E3 | Explainability maps: what in the EEG drives the prediction and the image | [E3-maps.md](E3-maps.md) |
| E4 | From maps to preprocessing: electrode and window selection | [E4-selection.md](E4-selection.md) |
| E5 | Moving predictions onto real image embeddings (nearest neighbours) | [E5-snap.md](E5-snap.md) |
| E6 | A learned correction of EEG embeddings, transferred zero-shot to Alljoined | [E6-refiner.md](E6-refiner.md) |
| E7 | Decoding into DINOv2, then translating to CLIP | [E7-bridge.md](E7-bridge.md) |
| E8 | Adapting the correction to Alljoined with cross-validated predictions | [E8-adapt.md](E8-adapt.md) |
| E9 | Euclidean alignment of each subject's EEG on Alljoined | [E9-alignment.md](E9-alignment.md) |
| E10 | Matching the generated image, not only the input vector | [E10-invert.md](E10-invert.md) |
| E11 | Benchmark with the papers' metrics | [E11-benchmark.md](E11-benchmark.md) |
| E12 | A better encoder through snapping (DINOv2 neighbours, CLIP embeddings) | [E12-better-encoder-snap.md](E12-better-encoder-snap.md) |
| E13 | One encoder for all subjects, and an architecture shaped by the maps | [E13-shared-mapcnn.md](E13-shared-mapcnn.md) |
| E14 | Fixing the embeddings inside the encoder: CLIP loss + cosine to the target | [E14-mixed-loss.md](E14-mixed-loss.md) |
| E15 | Number of neighbours in snapping, and the generator on its own | [E15-snap-k-and-generator.md](E15-snap-k-and-generator.md) |
| E16 | The correction network on five times more pairs (Adam's cross-fitting), and how far it can go | [E16-crossfit-mlp.md](E16-crossfit-mlp.md) |

## Common setup

- **Data.** THINGS-EEG2: 10 subjects, 63 electrodes, 1 s after image onset at 120 Hz. Per subject, 13,232 training and 3,308 validation images (4 repeats each), and 200 test images of concepts never seen in training (~80 repeats each). Alljoined-1: 8 subjects pooled, 64 electrodes, 574 / 194 / 192 images, 4–8 repeats. Splits are by image.
- **Encoder.** `ShallowCNN` (0.7 M parameters): temporal convolution, spatial convolution, pooling, linear layer. It predicts the CLIP ViT-H/14 embedding (1024-d) of the seen image. Loss: contrastive (CLIP loss), targets z-scored per dimension. One model per subject on THINGS-EEG2. The epoch is chosen on validation.
- **Generator.** Frozen SDXL-Turbo with the ViT-H IP-Adapter, 1 step, 512 px, empty prompt, the same starting noise for every image.
- **Retrieval scores.** Each prediction is ranked among the test images by cosine similarity: top-1, top-5, and 2-way identification (share of other images ranked below the right one; chance 0.5). "Averaged" means the predictions of all repeats of an image are averaged first.
- **Image score.** DINOv2-large embeds the generated and the seen images. 2-way identification of each generated image among the seen ones (chance 0.5), with a 95 % bootstrap interval over images. DINOv2 is not used by the pipeline, so the score does not judge it with its own model.

