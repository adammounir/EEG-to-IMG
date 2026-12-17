# E12. A better encoder through snapping: neighbours found in DINOv2 space, CLIP embeddings averaged

**Question.** Does a better EEG encoder give better images if its predictions reach the generator by snapping instead of a learned translation?

**Why.** Encoders that predict DINOv2 features retrieve about twice as well as CLIP encoders (THINGS-EEG2 averaged top-1 34.2 vs 16.1 %, E7), as NeuroCLIP's tuned encoder does. In E7 the gain was lost in the DINOv2 → CLIP mapper. Snapping (E5) needs no mapper: the K nearest training images are found in the space where the encoder is good, and the generator receives the mean of their true CLIP ViT-H/14 embeddings, which are real image embeddings. NeuroCLIP itself cannot be used: no code or weights are given in the paper, its best variant (ViT-B/32) is a 512-d space the IP-Adapter cannot read, and its ViT-H/14 variant takes 200 min per subject on an A100.

**Method.** `generate.py --run <DINOv2 run> --average --snap 20`: averaged test prediction → 20 nearest training images by cosine in the encoder's z-scored DINOv2 space → mean of their raw CLIP ViT-H/14 embeddings → SDXL-Turbo + IP-Adapter. K = 20 as fixed in E5 (no tuning). Encoders already trained: THINGS-EEG2 DINOv2-L layer 16 (E7, 10 subjects); Alljoined DINOv2-large (E4 e, seeds 0–2). Same starting noise. Judged with the papers' metrics (E11); DINOv2 2-way only for reference, since neighbours are chosen in a DINOv2 space. Compared with E5 (neighbours found in CLIP space) and E6/E8.

**Results** (`e12`, 13 min; papers' metrics, mean ± SD).

| THINGS-EEG2, 10 subjects | AlexNet(2) ↑ | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ | SSIM ↑ |
|---|---|---|---|---|---|---|---|
| E2 plain | 0.716 ± 0.017 | 0.783 ± 0.018 | 0.645 ± 0.022 | 0.666 ± 0.024 | 0.942 ± 0.006 | 0.624 ± 0.011 | 0.312 |
| E5 snap, CLIP encoder | 0.713 ± 0.017 | 0.800 ± 0.021 | 0.696 ± 0.034 | 0.735 ± 0.031 | 0.897 ± 0.015 | 0.578 ± 0.010 | 0.323 |
| E6 MLP | **0.762 ± 0.022** | **0.840 ± 0.021** | 0.706 ± 0.019 | **0.753 ± 0.022** | 0.910 ± 0.011 | 0.589 ± 0.013 | 0.305 |
| **E12 snap, DINOv2 encoder** | 0.723 ± 0.025 | 0.805 ± 0.020 | **0.710 ± 0.034** | 0.739 ± 0.026 | **0.883 ± 0.017** | **0.562 ± 0.016** | **0.333** |

Paired over subjects (Wilcoxon): E12 vs E5: better on EffNet-B, SwAV and SSIM in 10/10 (p = 0.002), no difference on AlexNet, Inception, CLIP (p ≥ 0.13) nor DINOv2 (0.721 vs 0.714, 5/10). E12 vs E6: better on EffNet-B, SwAV (10/10) and SSIM (9/10), worse on AlexNet(2), AlexNet(5) (0/10) and CLIP (1/10, p = 0.014), equal on Inception.

| Alljoined, 3 seeds | AlexNet(5) ↑ | Inception ↑ | CLIP ↑ | EffNet-B ↓ | SwAV ↓ | DINOv2 2-way |
|---|---|---|---|---|---|---|
| E5 snap, CLIP encoder | 0.745 | 0.685 | 0.692 | 0.876 | 0.514 | 0.712 |
| E8 MLP fine-tuned | **0.767** | 0.653 | **0.707** | 0.920 | 0.571 | 0.676 |
| E12 snap, DINOv2 encoder | 0.731 | **0.687** | 0.702 | **0.874** | **0.514** | **0.713** |

**Conclusion.** A twice better encoder (retrieval) gives only slightly better images. Through snapping, the DINOv2 encoders beat the CLIP ones on the distance metrics (EffNet-B, SwAV) and SSIM in every subject, and match them elsewhere; on Alljoined they are equal to E5. They do not beat E6 on AlexNet and CLIP. Finding the right image among 200 more often does not move the average of its 20 neighbours much: the test concepts are never in the training set, so the neighbours stay related concepts, whichever space finds them. NeuroCLIP's better encoder would likely meet the same limit with this generator.

Setup and scores: [README](README.md).
