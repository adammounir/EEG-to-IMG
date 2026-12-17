# E8. Adapting the correction to Alljoined with cross-validated predictions

**Question.** The correction of E6 works on THINGS-EEG2 but not zero-shot on Alljoined. Does it work once adapted to Alljoined, with the few Alljoined pairs available?

**Why.** A refiner learns how an encoder errs. The Alljoined encoder errs differently (other headset, 574 training images), so it needs Alljoined pairs (EEG prediction, true embedding). Predictions on training images are not usable: the encoder has seen them. Cross-validation gives one out-of-sample prediction per training image. The THINGS-EEG2 refiner is a good starting point: fine-tuning it on few pairs is the transfer version of the idea.

**Method.** `adapt.py`.
1. Folds: the 574 Alljoined training images are split into 5 folds (by image). For each fold, the same encoder as E4 (e) (ShallowCNN, all electrodes, seed 0, `train.py` unchanged) is trained on the 4 other folds, with the same validation images for early stopping. It predicts the held-out fold's trials, averaged per image. This gives 574 out-of-sample pairs; 10 % of the images stop the refiner's training.
2. Refiners (raw CLIP → raw CLIP): `things-mlp` (E6, zero-shot), `ridge` and `mlp` (Alljoined pairs only), `ft-mlp` (E6's MLP fine-tuned on Alljoined pairs, learning rate 1e-4).
3. Choice without test images: the 194 Alljoined validation images are predicted by the E4 (e) seed-0 encoder (which never trained on them), refined, generated and scored with DINOv2. The best method is kept.
4. Test: the chosen method on the test predictions of the E4 (e) encoders (seeds 0–2), against no correction. DINOv2 2-way, 192 images, 95 % bootstrap interval.

**Results** (`night-10`).

*Fold encoders.* Each predicts its held-out fold (~115 images) at per-trial top-5 8.3–9.4 % (chance 4.3 %), so the 574 pairs are out-of-sample but noisy.

*In CLIP space* (2-way / top-1 against the true embeddings, test, mean over 3 seeds; descriptive, does not predict images, E1):

| none | ridge | things-mlp (E6) | mlp | ft-mlp |
|---|---|---|---|---|
| 0.751 / 5.0 % | 0.665 / 2.6 % | 0.765 / 4.3 % | **0.839 / 7.3 %** | 0.829 / 6.9 % |

*Method choice on validation images* (194 images, DINOv2 2-way [95 % CI]): none 0.647 [0.605, 0.690], ridge 0.625, things-mlp 0.625, mlp 0.649, **ft-mlp 0.663** [0.619, 0.702]. ft-mlp is chosen automatically; its margin over none is within the interval.

*Test images* (192 images, DINOv2, seeds 0–2):

| Generated from | 2-way (per seed) | Mean ± SD | Top-1 | Top-5 |
|---|---|---|---|---|
| Plain prediction | 0.622, 0.653, 0.624 | 0.633 ± 0.017 | 2.6 % | 8.9 % |
| E8 ft-mlp | 0.687, 0.678, 0.662 | 0.676 ± 0.012 | 4.3 % | **15.8 %** |
| E5 snap, K = 20 (for reference) | 0.719, 0.698, 0.717 | **0.712 ± 0.012** | **4.9 %** | 15.3 % |

![Alljoined, seed 0: seen | plain | E5 snap | E8 ft-mlp](figures/E8-alljoined.jpg)

**Conclusion.** With 574 Alljoined pairs, the correction transfers: starting from the THINGS-EEG2 refiner and fine-tuning it improves Alljoined images in every seed (+0.043 in 2-way, top-5 8.9 → 15.8 %), where the zero-shot refiner did not (E6, 0.621). Knowledge learned on the large dataset helps, but only once it is adapted to the new headset. Still, snapping (E5), which needs no training, is better in 2-way (0.712 vs 0.676) and equal in top-5. The refined images look different from the snapped ones (more indoor scenes with people); 8 images are too few to say more. Three seeds and one split of the folds: the comparison between E5 and E8 is not tested statistically.

Setup and scores: [README](README.md).
