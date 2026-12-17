# E6. A learned correction of EEG embeddings, transferred zero-shot to Alljoined

**Question.** Can we learn, on THINGS-EEG2, a map that moves EEG-predicted embeddings to where real image embeddings lie, and does it transfer to Alljoined without retraining?

**Why.** The idea follows MaskInversion (Bousselham et al.), which optimises an embedding until the model's explanation matches a target. At decoding time the target image is unknown, so the correction is learned beforehand from pairs (EEG prediction, true embedding). The correction works in CLIP space, which both datasets share. So it can be applied to the Alljoined encoder unchanged.

**Method.** `refine.py`. Pairs: each THINGS-EEG2 model predicts its subject's validation images (never used to fit the encoder), averaged per image and converted to raw CLIP space. That gives 33,080 pairs over 10 subjects; 10 % of the images are held out to stop training. Refiners (raw CLIP space → raw CLIP space):
- ridge regression;
- residual MLP, loss = MSE + contrastive term (`mlp`), or MSE alone (`mlp-mse`);
- conditional diffusion prior (as DALL-E 2 / MindEye): it samples one plausible embedding instead of the mean of the plausible ones. The EEG is dropped 10 % of the time in training, and sampling uses classifier-free guidance w = 1, 3, 6.

Method selection uses no test image: the held-out validation images of subject 0 (330) are refined, generated and scored with DINOv2. The best method is then applied to the THINGS-EEG2 test sets (10 subjects) and, unchanged, to Alljoined (all electrodes, seeds 0–2).

**Results in CLIP space** (2-way / top-1 against the true embeddings; mean over 10 subjects or 3 seeds). These do not predict image quality (E1); they show what each refiner does to the vectors.

| Method | THINGS held-out val (subject 0) | THINGS test | Alljoined test (zero-shot) | Cosine with own image, THINGS test |
|---|---|---|---|---|
| none | 0.753 / 3.3 % | 0.811 / 7.1 % | 0.751 / 5.0 % | 0.396 |
| ridge | 0.610 / 0.9 % | 0.656 / 2.7 % | 0.566 / 1.6 % | 0.646 |
| mlp | **0.867 / 7.0 %** | **0.928 / 17.3 %** | **0.765** / 4.3 % | 0.245 |
| mlp-mse | 0.636 / 0.6 % | 0.694 / 3.3 % | 0.658 / 3.1 % | 0.639 |
| prior, w = 1 | 0.587 / 1.5 % | 0.607 / 2.8 % | 0.548 / 0.2 % | 0.407 |
| prior, w = 3 | 0.676 / 3.6 % | 0.730 / 5.7 % | 0.573 / 1.4 % | 0.410 |
| prior, w = 6 | 0.711 / 2.1 % | 0.786 / 7.6 % | 0.590 / 1.6 % | 0.379 |

Regression (ridge, mlp-mse) gives realistic vectors (cosine 0.64, as true embeddings) but pulls them toward the mean: discrimination drops. The contrastive MLP recovers the discrimination lost when converting to raw space (17.3 % top-1, as in the encoder's own space), but its vectors lie far from real ones, like the raw-target model of E1. Guidance moves the prior from "generic" toward the EEG. In CLIP space, nothing transfers to Alljoined beyond the MLP's small gain (0.751 → 0.765).

**Results on validation images** (subject 0, 330 held-out validation images, DINOv2 2-way [95 % CI]); used only to choose the method.

| Method | 2-way | Top-1 | Top-5 |
|---|---|---|---|
| none | 0.658 [0.624, 0.689] | 1.8 % | 8.8 % |
| ridge | 0.644 [0.613, 0.676] | 2.4 % | 7.0 % |
| **mlp** | **0.682** [0.648, 0.712] | 3.0 % | 10.3 % |
| mlp-mse | 0.651 [0.619, 0.683] | 2.7 % | 9.1 % |
| prior, w = 1 | 0.559 [0.527, 0.590] | 1.8 % | 3.3 % |
| prior, w = 3 | 0.594 [0.563, 0.628] | 1.2 % | 6.4 % |
| prior, w = 6 | 0.606 [0.575, 0.639] | 1.5 % | 6.7 % |

The MLP is chosen (selected automatically, before any test image is scored). Its gain over no correction (+0.024) is within the interval. The diffusion prior makes the images worse, even with guidance: with 33,000 pairs it learns the distribution of embeddings but too little of the link to the EEG.

**Results on test images** (`night-8`, DINOv2 2-way, 200 test images per subject; Alljoined 192 images, 3 seeds).

| | none (E2) | E5 snap, K = 20 | **E6 MLP** |
|---|---|---|---|
| THINGS-EEG2, 2-way (mean ± SD, 10 subjects) | 0.636 ± 0.028 | 0.714 | **0.724 ± 0.020** |
| THINGS-EEG2, top-1 / top-5 | 3.7 % / 10.5 % | 7.0 % / – | **7.8 % / 21.3 %** |
| Subjects improved vs none | – | 10 / 10 (p = 0.002) | **10 / 10 (p = 0.002)** |
| Alljoined zero-shot, 2-way (3 seeds) | 0.633 ± 0.017 | night-9 | 0.621 ± 0.016 |

Per subject (THINGS-EEG2, 2-way none → MLP): 0.589 → 0.720, 0.620 → 0.734, 0.646 → 0.740, 0.658 → 0.726, 0.673 → 0.745, 0.633 → 0.685, 0.615 → 0.712, 0.612 → 0.706, 0.676 → 0.752, 0.642 → 0.725. Every subject's 95 % interval with the MLP lies above 0.64. The MLP also beats snapping in 7 of 10 subjects (0.724 vs 0.714, Wilcoxon p = 0.049).

![Subject 4, test: seen | E2 | E5 snap | E6 MLP | E7 DINOv2 route](figures/E6-E7-sub4.jpg)

**Conclusion.** The learned correction is the largest gain of the project on THINGS-EEG2: +0.088 in 2-way, top-1 doubled, all subjects better. The method was chosen on validation images only. On validation (subject 0) the gain looked small (+0.024); on test it is large for every subject. A likely reason (not tested): validation images have 4 repeats, test images 80, so the test input is cleaner and the correction has more signal to work on. Interestingly, the MLP's vectors are far from real embeddings (cosine 0.245), yet the generator turns them into better images: the discriminative direction matters more than realism here, unlike E1.

The correction does not transfer to Alljoined (0.633 → 0.621, within the seed spread). The refiner learned how *THINGS* encoders err. The Alljoined encoder errs differently (other headset, 574 training images), so a zero-shot correction is not enough. A correction learned on Alljoined itself would need out-of-sample predictions there, i.e. cross-validation over its 574 images.

## E6b. MLP correction followed by snapping

**Question.** E5 showed that realistic inputs help the generator; the MLP makes predictions more discriminative but leaves them unrealistic. Do the two gains add up?

**Method.** The MLP output is snapped to the mean of its 20 nearest training-image embeddings (cosine around the mean image embedding; `generate.py --embeddings ... --snap 20`). Chosen against "snap alone" on the same validation images, then tested on THINGS-EEG2 (10 subjects) and Alljoined (3 seeds, zero-shot refiner; the snap bank is Alljoined's own training images, no EEG). The same job replicates E5 on Alljoined.

**Results** (`night-9`, DINOv2 2-way).

| | Validation, subject 0 (330) | THINGS test, 10 subjects | Alljoined test, 3 seeds |
|---|---|---|---|
| none | 0.658 | 0.636 ± 0.028 | 0.633 ± 0.017 |
| snap in raw CLIP space | 0.623 | – | – |
| snap in the encoder's space (E5) | – | 0.714 ± 0.023 | **0.712 ± 0.012** |
| mlp | **0.682** | **0.724 ± 0.020** | 0.621 ± 0.016 |
| mlp + snap in raw CLIP space (E6b) | 0.630 | 0.634 ± 0.029 | 0.628 ± 0.033 |

On validation images, mlp + snap is worse than mlp alone: by the rule fixed in advance it would not be chosen. Test confirms it: worse than mlp in all 10 subjects (p = 0.002), no better than no correction (top-5 11.5 vs 18.6 % for snap alone).

**Conclusion.** The gains do not add up. The MLP output can only be snapped in raw CLIP space (it has no encoder space), and that variant of snapping already hurts plain predictions (0.658 → 0.623 on validation). Why raw-space neighbours are worse is not tested; one difference is that the encoder's space is z-scored per dimension, so all dimensions weigh the same, while in raw space a few large dimensions dominate the cosine. A snap after the MLP would need a better neighbourhood measure (e.g. the MLP trained to output the encoder's z-space); not tested.
