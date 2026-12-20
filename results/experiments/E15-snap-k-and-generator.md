# E15. Number of neighbours in snapping, and the generator on its own

**Questions.** (A) How does the number of neighbours K change the images in snapping (E5)? (B) How close is an image generated from the true CLIP embedding to the seen image, when judged by DINOv2?

**Why.** (A) E5 fixed K = 5 and K = 20 in advance. A value in between shows whether the gain grows steadily with K or is already reached at small K. (B) The ceiling (true embedding → generator) has a 2-way of 1.000, but the generated image is not a copy of the seen one. The size of this gap tells how much of the loss comes from the generator alone, before any EEG.

**Method.**
- (A) `generate.py --run runs/things-eeg2_clip-vit-h/cnn-clip-seed0-sub<s> --average --snap 10`, subjects 0–9: the same encoders, averaged test EEG, starting noise (seed 0) and generator (SDXL-Turbo + IP-Adapter, 1 step, 512 px, empty prompt) as E5; neighbours found in the encoder's z-scored CLIP space. Scored with `score.py` (DINOv2-large, 2-way, top-1, top-5 among the 200 test images). Plain, K = 5 and K = 20 are the E5 folders, already scored with the same `score.py`; they are reused, not regenerated. As a check that the code still gives the E5 images, subject 4 with K = 20 is generated again in a separate folder and compared pixel by pixel. Mean ± SD over the 10 subjects; paired Wilcoxon over subjects (K = 10 vs K = 20, K = 10 vs K = 5). K = 10 is the only new value; no K is chosen on the test images.
- (B) The 200 images generated from the true CLIP ViT-H/14 embeddings of the test images (`data/generated/things-eeg2_clip-vit-h-true-test`, made on 2026-12-16 with the same generator settings) are reused. The seen and generated images are embedded with DINOv2-large exactly as in `score.py` (CLS pooler output, `dino_embeddings`). For each test image: cosine between its seen image and its generated image (own), and mean cosine between its seen image and the 199 other generated images (other). Mean ± SD over the 200 images, with the 2-way, top-1 and top-5 of the same embeddings. Code: `docs/report/make_figures.py generator_cosines`; per-image values in `E15-generator-cosines.json`.
- Figures. (A) Subject 4, 6 test images at evenly spaced positions of the 200 (ordered by image id, alphabetical by concept): `numpy.linspace(0, 199, 6)` rounded = 0, 40, 80, 119, 159, 199; rows seen | plain | K = 5 | K = 10 | K = 20. (B) The 5 test images whose own cosine is at the 10th, 30th, 50th, 70th and 90th percentiles (rank round(p · 199 / 100) in increasing order of cosine).

Job: `data/e15.sh` (container `e15`).

**Results** (`e15`, 9 min 47 s).

*Check.* Subject 4 with K = 20, generated again with the current code, is identical to the E5 images (200/200 images, every pixel equal). The new K = 10 images are therefore comparable with the E5 folders.

*(A) Effect of K* (10 subjects, 200 test images each, averaged EEG; DINOv2 on the generated images; mean ± SD over subjects; chance 0.5, 0.5 %, 2.5 %).

| Generated from | DINOv2 2-way | Top-1 (%) | Top-5 (%) | Subjects above K = 20 (2-way) |
|---|---|---|---|---|
| Plain prediction (E2) | 0.636 ± 0.028 | 3.75 ± 1.74 | 10.50 ± 2.69 | 0/10 |
| Snap, K = 5 (E5) | 0.697 ± 0.024 | 6.35 ± 1.94 | 17.95 ± 2.09 | 2/10 |
| Snap, K = 10 (new) | 0.710 ± 0.028 | 6.75 ± 2.51 | 18.40 ± 3.83 | 2/10 |
| Snap, K = 20 (E5) | **0.714 ± 0.023** | **7.05 ± 2.25** | **18.60 ± 3.51** | – |

Per subject, 2-way with K = 10: 0.725, 0.742, 0.698, 0.694, 0.745, 0.681, 0.664, 0.692, 0.734, 0.724.

Paired comparisons over the 10 subjects (Wilcoxon signed-rank; better / worse; zero differences dropped):

| Comparison | 2-way | Top-1 | Top-5 |
|---|---|---|---|
| K = 10 vs K = 20 | −0.004; 2 / 8; p = 0.28 | −0.30 pt; 5 / 5; p = 0.65 | −0.20 pt; 4 / 5 (1 tie); p = 0.99 |
| K = 10 vs K = 5 | +0.013; 6 / 4; p = 0.13 | +0.40 pt; 4 / 6; p = 0.75 | +0.45 pt; 4 / 5 (1 tie); p = 0.76 |
| K = 5 vs K = 20 (for reference) | −0.017; 2 / 8; p = 0.010 | −0.70 pt; 4 / 6; p = 0.31 | −0.65 pt; 5 / 5; p = 0.61 |
| K = 10 vs plain | +0.074; 10 / 0; p = 0.002 | +3.00 pt; 9 / 1; p = 0.004 | +7.90 pt; 10 / 0; p = 0.002 |

![Subject 4: seen | plain | K = 5 | K = 10 | K = 20](figures/snap_k.pdf)

Figure `results/experiments/figures/snap_k.pdf`: subject 4, test images 0, 40, 80, 119, 159, 199 (aircraft carrier, chime, fruit, mussel, scooter, wok), chosen by position only.

*(B) The generator on its own* (200 test images, images generated from their true CLIP ViT-H/14 embeddings, DINOv2-large as in `score.py`).

| Measure | Value |
|---|---|
| Cosine, seen image vs its own generated image | 0.713 ± 0.171 (median 0.746, range 0.074–0.951) |
| Cosine, seen image vs the 199 other generated images (mean per seen image) | 0.015 ± 0.007 (largest 0.038) |
| 2-way identification | 0.9996 [0.9989, 1.0000] |
| Top-1 among 200 | 97.5 % [95.0, 99.5] |
| Top-5 among 200 | 99.5 % [98.5, 100] |

Mean ± SD over the 200 test images; 95 % bootstrap intervals over images. The 2-way, top-1 and top-5 equal the earlier `scores.json` of the same folder. For every test image the own cosine is above the mean cosine with the other generated images. 20 of the 200 images have an own cosine below 0.5; the lowest are bug (0.074), hammer (0.181), possum (0.182) and okra (0.182).

| Percentile of the own cosine | Test image (id, concept) | Cosine |
|---|---|---|
| 10th | 20, brace | 0.504 |
| 30th | 132, pheasant | 0.675 |
| 50th | 106, lampshade | 0.747 |
| 70th | 111, marijuana | 0.827 |
| 90th | 49, cookie | 0.885 |

![Seen | generated from the true embedding, at the 10th–90th percentiles of the cosine](figures/generator_check.pdf)

Figure `results/experiments/figures/generator_check.pdf`.

**Conclusion.** (A) Most of the gain of snapping comes with few neighbours: K = 5 already gives +0.061 of the +0.078 2-way gain of K = 20. K = 10 lies between K = 5 and K = 20 on every score, and neither difference is significant over 10 subjects. Only K = 5 vs K = 20 differs in 2-way (−0.017, 8/10 subjects, p = 0.010, not corrected for the three comparisons). The gain thus grows slowly with K and flattens between 10 and 20; the images change little from K = 10 to K = 20 (figure). K = 20, fixed in advance in E5, stays the reference, and the E5 result does not depend on a tuned K. (B) The generator alone does not copy the seen image: the DINOv2 cosine between a seen image and the image generated from its true embedding is 0.71 on average, far from 1, and varies widely between images (0.07 to 0.95). It is still about 48 times the mean cosine with the other images' generations (0.015), so each generated image is clearly the closest to its own seen image (2-way 0.9996, top-1 97.5 %). By eye (figure), the generated image keeps the object and often its colours and pose, not the exact pixels. This is the ceiling of every EEG method in this project, which reach 2-way 0.636 (E2) to 0.724 (E6).

Code: `docs/report/make_figures.py` (`generator_cosines`, `snap_k`, `generator_check`).

Setup and scores: [README](README.md).
