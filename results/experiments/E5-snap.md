# E5. Moving predictions onto real image embeddings (nearest neighbours)

**Question.** Do images improve if each prediction is replaced by real image embeddings close to it?

**Why.** Predicted vectors are far from real CLIP vectors (E1). The generator works best on inputs like those it was trained on.

**Method.** `generate.py --snap K`: the mean raw CLIP embedding of the K training images nearest to the prediction (in the encoder's space). K = 5 and 20, 10 subjects, averaged EEG, DINOv2 scores against the plain predictions. No training.

**Results** (10 subjects, 200 test images each, averaged EEG; DINOv2 on the generated images; Wilcoxon over subjects).

| Generated from | DINOv2 2-way | Top-1 | Top-5 |
|---|---|---|---|
| Plain prediction (E2) | 0.636 ± 0.028 | 3.7 % | 10.5 % |
| Snap, K = 5 | 0.697 ± 0.024 | 6.3 % | 18.0 % |
| Snap, K = 20 | **0.714 ± 0.023** | **7.0 %** | **18.6 %** |
| True CLIP embedding (ceiling) | 1.000 | 97.5 % | 99.5 % |

Gain in 2-way: +0.061 ± 0.031 (K = 5) and +0.078 ± 0.024 (K = 20); every subject improves; p = 0.002 for both. Per subject (plain → K = 20): 0.589 → 0.700, 0.620 → 0.743, 0.646 → 0.701, 0.658 → 0.716, 0.673 → 0.747, 0.633 → 0.683, 0.615 → 0.687, 0.612 → 0.708, 0.676 → 0.739, 0.642 → 0.716.

In CLIP space (subject 0) snapping raised top-1 but lowered 2-way (0.796 → 0.743): CLIP-space scores again failed to predict image quality.

![Subject 4: seen | plain | snapped](figures/E5-snap-sub4.jpg)

**Replication on Alljoined** (`night-9`; all electrodes, seeds 0–2, 192 test images, K = 20 fixed in advance; the bank is Alljoined's 574 training images, no EEG involved).

| Generated from | DINOv2 2-way (per seed) | Mean ± SD | Top-1 | Top-5 |
|---|---|---|---|---|
| Plain prediction | 0.622, 0.653, 0.624 | 0.633 ± 0.017 | 2.6 % | 8.9 % |
| Snap, K = 20 | 0.719, 0.698, 0.717 | **0.712 ± 0.012** | **4.9 %** | **15.3 %** |

Chance: 0.5, 0.5 %, 2.6 %. Every seed improves, by +0.079 on average, the same gain as on THINGS-EEG2 (+0.078). Three seeds are too few for a test over seeds; seed 0's interval [0.678, 0.758] lies above the plain prediction's [0.577, 0.663].

![Alljoined, seed 0: seen | plain | snapped](figures/E5-snap-alljoined.jpg)

**Conclusion.** Replacing the prediction by the mean of real image embeddings near it improves the images in every subject, with no training. The generator needs inputs that look like real image embeddings. The EEG prediction is a good pointer to a neighbourhood of images, but a poor input on its own. The test concepts are never in the training set, so snapped images show related training concepts (the antelope becomes a sheep, the basil a pile of vegetables): the gain is semantic closeness, not the exact object. K = 5 and 20 were both set in advance; K was not tuned on the test images. The gain replicates on Alljoined, another headset with 30 times fewer training images: there it is the only change that improves the images (E4, E6). Snapping is done in the encoder's z-scored space; the same snapping in raw CLIP space (cosine around the mean, used in E6b) does not help (THINGS validation images: 0.658 → 0.623).
