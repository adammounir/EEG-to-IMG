# E1. Target space: z-scored or raw CLIP embeddings

**Question.** Does training in the generator's space give better images?

**Why.** The encoder is trained on z-scored CLIP vectors, where all 1024 dimensions count equally. The generator reads raw vectors, where a shared component (norm 13.7 of ~22) and a few high-variance dimensions dominate. After conversion, averaged top-1 on subject 0 falls from 17.0 % to 6.5 %.

**Method.** Subject 0 trained again with raw targets (`--no-zscore`). Both models generate the 200 test images from averaged EEG. Scored with DINOv2.

**Results.**

| Generated from | CLIP top-1 (raw space) | DINOv2 2-way | DINOv2 top-1 |
|---|---|---|---|
| True CLIP embedding (ceiling) | – | 1.000 | 97.5 % |
| Z-scored targets | 6.5 % | 0.589 | 5.0 % |
| Raw targets | 13.5 % | 0.574 | 2.0 % |

![Subject 0, raw targets: seen | generated](figures/E1-grid.jpg)

**Conclusion.** Raw targets double retrieval in the generator's space but do not improve the images. The raw model ignores the shared component (cosine with the mean embedding 0.07 vs 0.62 for real embeddings), and the generator turns these off-distribution vectors into painterly, abstract images. We keep z-scored targets and judge images only with DINOv2.

Setup and scores: [README](README.md).
