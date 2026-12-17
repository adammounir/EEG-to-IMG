# E9. Euclidean alignment of each subject's EEG on Alljoined

**Question.** Does aligning each subject's EEG before training improve decoding and images on Alljoined?

**Why.** On Alljoined one encoder learns from 8 pooled subjects. Each subject has its own head shape, electrode contact and noise, so the same image gives different signals across subjects. Euclidean alignment (EA, He & Wu 2019) removes part of this: it whitens each subject's trials with the inverse square root of its mean trial covariance, so that every subject has an identity mean covariance. It is a fixed linear transform per subject, needs no labels, and suits a CNN on raw signals (Riemannian alignment works on covariance matrices instead, for covariance-based classifiers). On THINGS-EEG2 each encoder sees one subject, so EA should change little there; it is not tested.

**Method.** `train.py --align` (`data.euclidean_align`). For each subject, the covariance is averaged over its training trials only; the same transform is applied to its validation and test trials. Everything else as E4 (e): ShallowCNN, all electrodes, seeds 0–2, CLIP and DINOv2 targets. Images from averaged predictions, plain and snapped (K = 20, E5), DINOv2 2-way on the 192 test images, against the unaligned runs (same seeds and noise).

**Results** (`night-11`, 17 min).

*Retrieval* (test, %, mean ± SD over seeds 0–2):

| | CLIP, trial top-5 | CLIP, averaged top-5 | DINOv2, trial top-5 | DINOv2, averaged top-5 |
|---|---|---|---|---|
| No alignment (E4 e) | 5.47 ± 0.08 | 9.55 ± 0.20 | 7.07 ± 0.29 | 12.96 ± 0.68 |
| Euclidean alignment | 5.55 ± 0.06 | 9.66 ± 0.39 | 6.87 ± 0.03 | 13.00 ± 0.20 |

*Images* (DINOv2 2-way, 192 test images):

| | Per seed | Mean ± SD | Top-1 | Top-5 |
|---|---|---|---|---|
| Plain, no alignment | 0.622, 0.653, 0.624 | 0.633 ± 0.017 | 2.6 % | 8.9 % |
| Plain, aligned | 0.645, 0.648, 0.658 | 0.650 ± 0.007 | 3.3 % | 10.1 % |
| Snap K = 20, no alignment (E5) | 0.719, 0.698, 0.717 | **0.712 ± 0.012** | 4.9 % | 15.3 % |
| Snap K = 20, aligned | 0.696, 0.662, 0.703 | 0.687 ± 0.022 | 4.7 % | 16.1 % |

**Conclusion.** Euclidean alignment changes nothing measurable. Retrieval is within one standard deviation for both targets; images move by +0.017 (plain, 2 of 3 seeds) and −0.025 (snapped, 0 of 3), in opposite directions and within the seed spread. Differences between the 8 pooled subjects do not seem to be the bottleneck on Alljoined (not tested further). Not pursued.

Setup and scores: [README](README.md).
