# E7. Decoding into DINOv2, then translating to CLIP

**Question.** Is CLIP a poor target for EEG? If the EEG is decoded into a space where it is more decodable, then translated into the generator's space, do the images improve?

**Why.** The generator only reads CLIP ViT-H/14 embeddings, so the encoder has always predicted CLIP. But on Alljoined the EEG is more decodable toward DINOv2 than toward CLIP (top-5 per trial 7.07 ± 0.29 % vs 5.47 ± 0.08 %, E4). The two roles, "the space the EEG decodes best into" and "the space the generator reads", can be separated with a mapper between image spaces. Such a mapper needs no brain data: it is learned on images alone, since both encoders see the same images. The same bridge would let any image encoder (e.g. a MaskInversion token from CLIP ViT-B/16) drive the IP-Adapter.

**Method.**
1. Targets: DINOv2-large features of the 16,740 THINGS images, layer 16 of 24, mean over tokens (as NeuralBench's default target). `bridge.py targets`.
2. Mapper DINOv2 → CLIP ViT-H/14, fitted on the training images and chosen on the validation images (ridge or MLP, lower validation error), never on test images. `bridge.py fit`. Ceiling of the route: true DINOv2 features of the test images → mapper → images.
3. Encoders: the same `ShallowCNN`, one per subject, trained on DINOv2 targets (`train.py --targets`).
4. Generation: averaged EEG prediction → DINOv2 (z-scoring undone) → mapper → CLIP → SDXL-Turbo + IP-Adapter, as in E2. `bridge.py apply`, then `generate.py --embeddings`.
5. Judge: the encoder now decodes toward DINOv2, so DINOv2 cannot judge the images (it would favour this route). Images of both routes are scored with Inception-v3 features (`score.py --judge inception`), as in MindEye and ATM. 2-way identification, 95 % bootstrap interval, paired over the 10 subjects.

**Comparison.** For each subject: CLIP route (E2 images) vs DINOv2 route, same 200 test images, same starting noise. Also retrieval in each encoder's own space (which space is the EEG more decodable in, on THINGS-EEG2).

**Results** (`night-8`).

*Mapper.* The MLP beats ridge on validation images (normalised MSE 0.650 vs 0.723) and is chosen. True DINOv2 features of the test images, mapped to CLIP, keep almost all identity in CLIP space (2-way 0.995).

*Decoding in each space* (test retrieval, mean ± SD over 10 subjects, chance top-1 0.5 %):

| Target space | Top-1, trial | Top-5, trial | Top-1, averaged | Top-5, averaged |
|---|---|---|---|---|
| CLIP ViT-H/14 (E2) | 3.76 ± 0.96 | 13.50 ± 2.88 | 16.05 ± 4.97 | 42.05 ± 5.35 |
| DINOv2-L, layer 16 | **6.71 ± 1.97** | **21.39 ± 4.92** | **34.20 ± 8.18** | **65.60 ± 8.39** |

The EEG is about twice as decodable into DINOv2 as into CLIP, on every subject. Each row ranks within its own space, so the two rows are not strictly comparable; but the gap is large.

*Images* (2-way, 200 test images per subject):

| | Inception judge | DINOv2 judge (biased toward the DINOv2 route) | CLIP space (vectors) |
|---|---|---|---|
| Ceiling: true CLIP embeddings | 0.992 | 1.000 | – |
| Ceiling: true DINOv2 → mapper | 0.949 | 0.995 | 0.995 |
| CLIP route (E2), mean ± SD | **0.583 ± 0.011** | 0.636 ± 0.028 | **0.811 ± 0.034** |
| DINOv2 route, mean ± SD | 0.577 ± 0.017 | 0.651 ± 0.019 | 0.724 ± 0.025 |
| DINOv2 better, subjects (Wilcoxon p) | 3 / 10 (0.28) | 6 / 10 (0.28) | 0 / 10 (0.002) |

See the bottom row of the figure in [E6](E6-refiner.md): the DINOv2 route gives plausible scenes, rarely the right object.

**Conclusion.** The space where the EEG decodes best is not the best route to the generator. The DINOv2 encoders are much better at retrieval, but their predictions lose that advantage in the mapper: once in CLIP space they are *less* discriminative than the CLIP encoders' (0.724 vs 0.811, all subjects), and the images are not better (Inception 0.577 vs 0.583). The mapper is the bottleneck. It is trained on true DINOv2 features and receives noisy EEG predictions, which lie elsewhere; the MLP only explains 35 % of the CLIP variance even on true features. The DINOv2 judge slightly favours this route, as expected, and still finds no significant gain. Two ways forward, not tested: train the mapper on EEG predictions (as E6 does), or condition the generator on DINOv2 directly.

Setup and scores: [README](README.md).
