# E9. Euclidean alignment of each subject's EEG on Alljoined

**Question.** Does aligning each subject's EEG before training improve decoding and images on Alljoined?

**Why.** On Alljoined one encoder learns from 8 pooled subjects. Each subject has its own head shape, electrode contact and noise, so the same image gives different signals across subjects. Euclidean alignment (EA, He & Wu 2019) removes part of this: it whitens each subject's trials with the inverse square root of its mean trial covariance, so that every subject has an identity mean covariance. It is a fixed linear transform per subject, needs no labels, and suits a CNN on raw signals (Riemannian alignment works on covariance matrices instead, for covariance-based classifiers). On THINGS-EEG2 each encoder sees one subject, so EA should change little there; it is not tested.

**Method.** `train.py --align` (`data.euclidean_align`). For each subject, the covariance is averaged over its training trials only; the same transform is applied to its validation and test trials. Everything else as E4 (e): ShallowCNN, all electrodes, seeds 0–2, CLIP and DINOv2 targets. Images from averaged predictions, plain and snapped (K = 20, E5), DINOv2 2-way on the 192 test images, against the unaligned runs (same seeds and noise).

**Results.** Pending (`night-11`).

Setup and scores: [README](README.md).
