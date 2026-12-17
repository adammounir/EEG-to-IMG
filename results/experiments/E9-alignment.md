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

*With the papers' metrics* (E11, mean over seeds 0–2):

| | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|
| Plain, no alignment | 0.641 | 0.701 | 0.623 | 0.647 | 0.946 | 0.567 |
| Plain, aligned | 0.670 | 0.725 | 0.658 | 0.667 | 0.937 | 0.563 |
| Snap, no alignment (E5) | 0.664 | 0.745 | 0.685 | 0.692 | 0.876 | 0.514 |
| Snap, aligned | 0.654 | 0.739 | 0.698 | 0.690 | 0.870 | 0.515 |

**Conclusion.** Euclidean alignment does not change decoding (retrieval within one standard deviation for both targets). On the images of the plain prediction it gives a small gain that is consistent across metrics: aligned is better in all 3 seeds on AlexNet(2), AlexNet(5), Inception, CLIP and EffNet-B (e.g. Inception +0.035, CLIP +0.020; DINOv2 +0.017 in 2 of 3 seeds). The gain is smaller than snapping's or E8's, three seeds allow no test, and it adds nothing on top of snapping (equal on the papers' metrics, −0.025 with DINOv2). Differences between the 8 pooled subjects are not the main bottleneck on Alljoined.

Setup and scores: [README](README.md).
