# E11. Benchmark with the papers' metrics

**Question.** Do the gains measured with DINOv2 hold with the metrics used in the literature?

**Why.** Our judge (DINOv2 2-way) is not standard. EEG and fMRI reconstruction papers (MindEye, then most EEG work on THINGS-EEG2) report 8 metrics: low level (PixCorr, SSIM, AlexNet layers 2 and 5) and high level (Inception, CLIP, EffNet-B, SwAV).

**Method.** `score.py --benchmark`, with MindEye's definitions: images resized to 425 px; PixCorr = Pearson correlation of pixels; SSIM on grayscale images (scikit-image, Gaussian window σ = 1.5); AlexNet(2), AlexNet(5), Inception-v3, CLIP ViT-L/14: 2-way identification with the Pearson correlation of features (chance 0.5); EffNet-B1, SwAV ResNet-50: mean correlation distance to the seen image (lower is better). Same image folders as E2–E10 (averaged EEG, same starting noise). Tables made by `collect_results.py` (`results/benchmark.md`). Wilcoxon over subjects (THINGS-EEG2); 3 seeds are too few for a test (Alljoined).

**Results** (`bench`, 6 min).

## THINGS-EEG2 (10 subjects, 200 test images)

| Method | n | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 10 | 0.086 ± 0.019 | 0.312 ± 0.012 | 0.716 ± 0.017 | 0.783 ± 0.018 | 0.645 ± 0.022 | 0.666 ± 0.024 | 0.942 ± 0.006 | 0.624 ± 0.011 |
| E5 snap, K = 20 | 10 | 0.091 ± 0.014 | 0.323 ± 0.008 | 0.713 ± 0.017 | 0.800 ± 0.021 | 0.696 ± 0.034 | 0.735 ± 0.031 | 0.897 ± 0.015 | 0.578 ± 0.010 |
| E6 MLP correction | 10 | 0.088 ± 0.023 | 0.305 ± 0.015 | 0.762 ± 0.022 | 0.840 ± 0.021 | 0.706 ± 0.019 | 0.753 ± 0.022 | 0.910 ± 0.011 | 0.589 ± 0.013 |
| E7 DINOv2 route | 10 | 0.089 ± 0.020 | 0.326 ± 0.007 | 0.673 ± 0.013 | 0.755 ± 0.021 | 0.632 ± 0.026 | 0.663 ± 0.024 | 0.934 ± 0.008 | 0.595 ± 0.008 |
| E10 generator-side correction | 10 | 0.082 ± 0.021 | 0.302 ± 0.013 | 0.753 ± 0.024 | 0.833 ± 0.019 | 0.690 ± 0.027 | 0.758 ± 0.029 | 0.914 ± 0.015 | 0.590 ± 0.014 |
| Ceiling: true CLIP embeddings | 1 | 0.245 | 0.350 | 0.931 | 0.991 | 0.999 | 1.000 | 0.388 | 0.267 |

Better than the plain prediction (same subjects/seeds), Wilcoxon p when n ≥ 6:

| Method | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|
| E5 snap, K = 20 | 7/10, p = 0.275 | 10/10, p = 0.002 | 5/10, p = 1.000 | 8/10, p = 0.064 | 9/10, p = 0.004 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |
| E6 MLP correction | 7/10, p = 0.625 | 3/10, p = 0.049 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |
| E7 DINOv2 route | 7/10, p = 0.432 | 9/10, p = 0.004 | 0/10, p = 0.002 | 0/10, p = 0.002 | 3/10, p = 0.131 | 3/10, p = 0.492 | 9/10, p = 0.014 | 10/10, p = 0.002 |
| E10 generator-side correction | 4/10, p = 0.275 | 1/10, p = 0.006 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |

## Alljoined (seeds 0-2, 192 test images)

| Method | n | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 3 | 0.066 ± 0.009 | 0.234 ± 0.023 | 0.641 ± 0.009 | 0.701 ± 0.002 | 0.623 ± 0.019 | 0.647 ± 0.013 | 0.946 ± 0.012 | 0.567 ± 0.010 |
| E5 snap, K = 20 | 3 | 0.080 ± 0.012 | 0.240 ± 0.020 | 0.664 ± 0.006 | 0.745 ± 0.012 | 0.685 ± 0.011 | 0.692 ± 0.011 | 0.876 ± 0.001 | 0.514 ± 0.005 |
| E6 MLP, zero-shot | 3 | 0.052 ± 0.011 | 0.233 ± 0.021 | 0.661 ± 0.030 | 0.699 ± 0.026 | 0.612 ± 0.008 | 0.653 ± 0.013 | 0.945 ± 0.007 | 0.581 ± 0.017 |
| E8 MLP fine-tuned on Alljoined | 3 | 0.057 ± 0.005 | 0.258 ± 0.018 | 0.690 ± 0.018 | 0.767 ± 0.017 | 0.653 ± 0.025 | 0.707 ± 0.032 | 0.920 ± 0.012 | 0.571 ± 0.017 |
| E9 Euclidean alignment | 3 | 0.066 ± 0.006 | 0.244 ± 0.005 | 0.670 ± 0.011 | 0.725 ± 0.018 | 0.658 ± 0.010 | 0.667 ± 0.012 | 0.937 ± 0.002 | 0.563 ± 0.004 |
| E10 generator-side correction | 3 | 0.055 ± 0.008 | 0.247 ± 0.018 | 0.690 ± 0.016 | 0.771 ± 0.007 | 0.648 ± 0.012 | 0.706 ± 0.036 | 0.922 ± 0.014 | 0.569 ± 0.016 |
| Ceiling: true CLIP embeddings | 1 | 0.214 | 0.281 | 0.920 | 0.981 | 0.996 | 0.999 | 0.425 | 0.244 |

Better than the plain prediction (same subjects/seeds), Wilcoxon p when n ≥ 6:

| Method | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|
| E5 snap, K = 20 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E6 MLP, zero-shot | 0/3 | 2/3 | 2/3 | 1/3 | 1/3 | 2/3 | 2/3 | 0/3 |
| E8 MLP fine-tuned on Alljoined | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 |
| E9 Euclidean alignment | 1/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| E10 generator-side correction | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 |

**Conclusion.**
- The DINOv2 conclusions hold. On THINGS-EEG2, E6 (MLP correction) improves the 6 network metrics in all 10 subjects (p = 0.002 each): AlexNet(2) 0.716 → 0.762, AlexNet(5) 0.783 → 0.840, Inception 0.645 → 0.706, CLIP 0.666 → 0.753. E5 (snapping) improves the high-level metrics (Inception 0.696, CLIP 0.735, best EffNet-B and SwAV) but not AlexNet(2).
- On Alljoined, E5 is best on Inception, EffNet-B and SwAV; E8 (MLP fine-tuned on Alljoined) is best on AlexNet and CLIP. Both beat the plain prediction on every network metric in all 3 seeds. E6 zero-shot does not.
- E7 (DINOv2 route) and E10 (generator side) bring nothing beyond E6, as with DINOv2.
- Pixel metrics barely move, and even the ceiling is low (PixCorr 0.245, SSIM 0.350): IP-Adapter conditions on a semantic embedding, so layout and colours are not reproduced even from the true embedding. Our pipeline cannot be judged on low-level fidelity.
- **As percentages** (`results/benchmark.md`): each metric is rescaled from chance (0 %) to the generator's ceiling with the true embedding (100 %). Chance is 0.5 for 2-way metrics; for PixCorr, SSIM, EffNet-B and SwAV it is measured between each generated image and the seen image of another trial (5 shifts, 1,000 pairs per folder). Best methods on THINGS-EEG2: E6 reaches 61 % (AlexNet(2)), 69 % (AlexNet(5)), 41 % (Inception), 51 % (CLIP); E12 52 % low level and 34 % high level (means of 4 metrics). On Alljoined, E5, E8 and E12 reach 25–32 % high level. The percentages for PixCorr and SSIM are unstable: their whole range is small (SSIM: chance 0.290, ceiling 0.350), so small differences give large swings. The 2-way metrics are the cleanest to report: chance 0.5, perfect 1, ceiling ≈ 1 for Inception and CLIP. A percentage is a share of the distance between an unrelated image and the ceiling of this generator, not a share of variance explained by the EEG.
- The numbers use the papers' definitions but not their protocol (our encoder, one model per subject, 80 repeats averaged, SDXL-Turbo with IP-Adapter). They compare our methods with each other, not with published systems.
