# Benchmark: MindEye's 8 metrics

PixCorr, SSIM: pixels (425 px). AlexNet(2), AlexNet(5), Inception, CLIP: 2-way identification (chance 0.5). EffNet-B, SwAV: correlation distance (lower is better). `score.py --benchmark`.

## THINGS-EEG2 (10 subjects, 200 test images)

| Method | n | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 10 | 0.086 ± 0.019 | 0.312 ± 0.012 | 0.716 ± 0.017 | 0.783 ± 0.018 | 0.645 ± 0.022 | 0.666 ± 0.024 | 0.942 ± 0.006 | 0.624 ± 0.011 |
| E5 snap, K = 20 | 10 | 0.091 ± 0.014 | 0.323 ± 0.008 | 0.713 ± 0.017 | 0.800 ± 0.021 | 0.696 ± 0.034 | 0.735 ± 0.031 | 0.897 ± 0.015 | 0.578 ± 0.010 |
| E6 MLP correction | 10 | 0.088 ± 0.023 | 0.305 ± 0.015 | 0.762 ± 0.022 | 0.840 ± 0.021 | 0.706 ± 0.019 | 0.753 ± 0.022 | 0.910 ± 0.011 | 0.589 ± 0.013 |
| E7 DINOv2 route | 10 | 0.089 ± 0.020 | 0.326 ± 0.007 | 0.673 ± 0.013 | 0.755 ± 0.021 | 0.632 ± 0.026 | 0.663 ± 0.024 | 0.934 ± 0.008 | 0.595 ± 0.008 |
| E12 DINOv2 encoder + snap | 10 | 0.096 ± 0.009 | 0.333 ± 0.007 | 0.723 ± 0.025 | 0.805 ± 0.020 | 0.710 ± 0.034 | 0.739 ± 0.026 | 0.883 ± 0.017 | 0.562 ± 0.016 |
| E10 generator-side correction | 10 | 0.082 ± 0.021 | 0.302 ± 0.013 | 0.753 ± 0.024 | 0.833 ± 0.019 | 0.690 ± 0.027 | 0.758 ± 0.029 | 0.914 ± 0.015 | 0.590 ± 0.014 |
| Ceiling: true CLIP embeddings | 1 | 0.245 | 0.350 | 0.931 | 0.991 | 0.999 | 1.000 | 0.388 | 0.267 |

Better than the plain prediction (same subjects/seeds), Wilcoxon p when n ≥ 6:

| Method | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|
| E5 snap, K = 20 | 7/10, p = 0.275 | 10/10, p = 0.002 | 5/10, p = 1.000 | 8/10, p = 0.064 | 9/10, p = 0.004 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |
| E6 MLP correction | 7/10, p = 0.625 | 3/10, p = 0.049 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |
| E7 DINOv2 route | 7/10, p = 0.432 | 9/10, p = 0.004 | 0/10, p = 0.002 | 0/10, p = 0.002 | 3/10, p = 0.131 | 3/10, p = 0.492 | 9/10, p = 0.014 | 10/10, p = 0.002 |
| E12 DINOv2 encoder + snap | 7/10, p = 0.193 | 10/10, p = 0.002 | 7/10, p = 0.375 | 9/10, p = 0.004 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |
| E10 generator-side correction | 4/10, p = 0.275 | 1/10, p = 0.006 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 | 10/10, p = 0.002 |

As % of the way from chance (0 %) to the generator's ceiling with the true embedding (100 %); chance of PixCorr, SSIM, EffNet-B, SwAV measured on unrelated pairs: pixcorr 0.053, ssim 0.290, effnet 0.978, swav 0.687:

| Method | PixCorr | SSIM | AlexNet(2) | AlexNet(5) | Inception | CLIP | EffNet-B | SwAV | Low level | High level |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 17 % | 36 % | 50 % | 58 % | 29 % | 33 % | 6 % | 15 % | **40 %** | **21 %** |
| E5 snap, K = 20 | 20 % | 55 % | 49 % | 61 % | 39 % | 47 % | 14 % | 26 % | **46 %** | **31 %** |
| E6 MLP correction | 18 % | 25 % | 61 % | 69 % | 41 % | 51 % | 12 % | 23 % | **43 %** | **32 %** |
| E7 DINOv2 route | 19 % | 60 % | 40 % | 52 % | 26 % | 33 % | 8 % | 22 % | **43 %** | **22 %** |
| E12 DINOv2 encoder + snap | 22 % | 71 % | 52 % | 62 % | 42 % | 48 % | 16 % | 30 % | **52 %** | **34 %** |
| E10 generator-side correction | 15 % | 19 % | 59 % | 68 % | 38 % | 52 % | 11 % | 23 % | **40 %** | **31 %** |

## Alljoined (seeds 0-2, 192 test images)

| Method | n | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 3 | 0.066 ± 0.009 | 0.234 ± 0.023 | 0.641 ± 0.009 | 0.701 ± 0.002 | 0.623 ± 0.019 | 0.647 ± 0.013 | 0.946 ± 0.012 | 0.567 ± 0.010 |
| E5 snap, K = 20 | 3 | 0.080 ± 0.012 | 0.240 ± 0.020 | 0.664 ± 0.006 | 0.745 ± 0.012 | 0.685 ± 0.011 | 0.692 ± 0.011 | 0.876 ± 0.001 | 0.514 ± 0.005 |
| E6 MLP, zero-shot | 3 | 0.052 ± 0.011 | 0.233 ± 0.021 | 0.661 ± 0.030 | 0.699 ± 0.026 | 0.612 ± 0.008 | 0.653 ± 0.013 | 0.945 ± 0.007 | 0.581 ± 0.017 |
| E8 MLP fine-tuned on Alljoined | 3 | 0.057 ± 0.005 | 0.258 ± 0.018 | 0.690 ± 0.018 | 0.767 ± 0.017 | 0.653 ± 0.025 | 0.707 ± 0.032 | 0.920 ± 0.012 | 0.571 ± 0.017 |
| E9 Euclidean alignment | 3 | 0.066 ± 0.006 | 0.244 ± 0.005 | 0.670 ± 0.011 | 0.725 ± 0.018 | 0.658 ± 0.010 | 0.667 ± 0.012 | 0.937 ± 0.002 | 0.563 ± 0.004 |
| E9 alignment + E5 snap | 3 | 0.075 ± 0.011 | 0.239 ± 0.007 | 0.654 ± 0.003 | 0.739 ± 0.009 | 0.698 ± 0.034 | 0.690 ± 0.010 | 0.870 ± 0.005 | 0.515 ± 0.006 |
| E12 DINOv2 encoder + snap | 3 | 0.087 ± 0.007 | 0.250 ± 0.005 | 0.650 ± 0.014 | 0.731 ± 0.006 | 0.687 ± 0.023 | 0.702 ± 0.023 | 0.874 ± 0.012 | 0.514 ± 0.006 |
| E10 generator-side correction | 3 | 0.055 ± 0.008 | 0.247 ± 0.018 | 0.690 ± 0.016 | 0.771 ± 0.007 | 0.648 ± 0.012 | 0.706 ± 0.036 | 0.922 ± 0.014 | 0.569 ± 0.016 |
| Ceiling: true CLIP embeddings | 1 | 0.214 | 0.281 | 0.920 | 0.981 | 0.996 | 0.999 | 0.425 | 0.244 |

Better than the plain prediction (same subjects/seeds), Wilcoxon p when n ≥ 6:

| Method | PixCorr ↑ | SSIM ↑ | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ |
|---|---|---|---|---|---|---|---|---|
| E5 snap, K = 20 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E6 MLP, zero-shot | 0/3 | 2/3 | 2/3 | 1/3 | 1/3 | 2/3 | 2/3 | 0/3 |
| E8 MLP fine-tuned on Alljoined | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 |
| E9 Euclidean alignment | 1/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 2/3 |
| E9 alignment + E5 snap | 2/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E12 DINOv2 encoder + snap | 3/3 | 2/3 | 2/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| E10 generator-side correction | 0/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 1/3 |

As % of the way from chance (0 %) to the generator's ceiling with the true embedding (100 %); chance of PixCorr, SSIM, EffNet-B, SwAV measured on unrelated pairs: pixcorr 0.028, ssim 0.220, effnet 0.978, swav 0.641:

| Method | PixCorr | SSIM | AlexNet(2) | AlexNet(5) | Inception | CLIP | EffNet-B | SwAV | Low level | High level |
|---|---|---|---|---|---|---|---|---|---|---|
| E2 plain prediction | 21 % | 22 % | 34 % | 42 % | 25 % | 29 % | 6 % | 19 % | **30 %** | **20 %** |
| E5 snap, K = 20 | 28 % | 32 % | 39 % | 51 % | 37 % | 38 % | 18 % | 32 % | **38 %** | **32 %** |
| E6 MLP, zero-shot | 13 % | 21 % | 38 % | 41 % | 23 % | 31 % | 6 % | 15 % | **28 %** | **19 %** |
| E8 MLP fine-tuned on Alljoined | 16 % | 61 % | 45 % | 55 % | 31 % | 41 % | 10 % | 18 % | **44 %** | **25 %** |
| E9 Euclidean alignment | 21 % | 39 % | 41 % | 47 % | 32 % | 33 % | 8 % | 20 % | **37 %** | **23 %** |
| E9 alignment + E5 snap | 26 % | 30 % | 37 % | 50 % | 40 % | 38 % | 20 % | 32 % | **36 %** | **32 %** |
| E12 DINOv2 encoder + snap | 32 % | 48 % | 36 % | 48 % | 38 % | 41 % | 19 % | 32 % | **41 %** | **32 %** |
| E10 generator-side correction | 15 % | 44 % | 45 % | 56 % | 30 % | 41 % | 10 % | 18 % | **40 %** | **25 %** |
