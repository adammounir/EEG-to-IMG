# E2. Baseline on 10 subjects

**Question.** How much of the seen image reaches the generated one, per subject?

**Method.** One model per subject, seed 0. Retrieval on the 200 test images. 200 images generated per subject from averaged EEG, scored with DINOv2.

**Results.**

| | Top-1 | Top-5 |
|---|---|---|
| Retrieval, single trial | 3.76 ± 0.96 % | 13.50 ± 2.88 % |
| Retrieval, averaged | 16.05 ± 4.97 % | 42.05 ± 5.35 % |
| Chance | 0.5 % | 2.5 % |

| Subject | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Averaged top-1 (%) | 17.0 | 27.5 | 14.0 | 17.0 | 18.5 | 9.0 | 13.5 | 12.5 | 13.5 | 18.0 |
| Image DINOv2 2-way | 0.589 | 0.620 | 0.646 | 0.658 | 0.673 | 0.633 | 0.615 | 0.612 | 0.676 | 0.642 |

Ceiling (true CLIP embeddings): 2-way 1.000, top-1 97.5 %. Every subject's 95 % interval excludes 0.5 (subject 0: [0.544, 0.631]).

![Subject 8 (best images): seen | generated from averaged EEG](figures/E2-grid.jpg)

**Conclusion.** The EEG reaches the generated image in every subject, but weakly (mean 2-way 0.636 against 1.000 for the true embedding). The broad category often survives (food, animals, vehicles); the exact object rarely does. Retrieval and image scores rank subjects differently (subject 1: best retrieval, average images).

Setup and scores: [README](README.md).
