# E13. One encoder for all subjects, and an architecture shaped by the explainability maps

**Questions.**
1. Does one encoder trained on all 10 THINGS-EEG2 subjects, with their signals aligned, give better embeddings and images than one encoder per subject?
2. Does an encoder that weights electrodes and time by their importance in the maps (without removing any) give better embeddings and images?
3. Does the combination of both give the best images?

**Why.** Each per-subject encoder (E2) learns from one person only, 1/10 of the data. The same image gives a different EEG in different people (head shape, electrode contact, cortex folding), so pooling may need an alignment first. E4 showed that the maps find informative electrodes, but that removing electrodes hurts averaged decoding (−6 points top-5): the other electrodes carry information that averaging recovers. A soft weighting keeps every electrode.

**Design.** A 2 × 2 table, plus a control:

| | Plain CNN | MapCNN, real map | MapCNN, inverted map |
|---|---|---|---|
| One encoder per subject (10) | E2 (exists) | new | new (control) |
| One shared encoder + alignment | new | new | – |

Q1 = shared vs per-subject (plain CNN). Q2 = MapCNN vs plain CNN, and real vs inverted map. Q3 = shared MapCNN vs the other cells. These comparisons are fixed before any result. Anything else is exploratory.

**Changes during the run (before any MapCNN result).** The first plan had a shuffled-map control in the shared row, an equal-start MapCNN and held-out subjects. Changes:
- The shared plain CNN was below E2 on validation. The user's rule was "if it is not better than E2, go to MapCNN at once, first on a few subjects, then one aligned model". So the queue was stopped after A0 and A1 + A2. A1 + A2 + A3, the equal start and the held-out subjects were not run.
- The maps of subjects 0–4 were finished at that point. The map is their average.
- With seed 0, the shuffled map left parieto-occipital at 0.92 and 100–200 ms at 1.0, almost the real map. It was replaced by an *inverted* map: the same values, given in reverse order of importance (the most important region gets the smallest weight). The control moved to the per-subject row, where all 10 subjects were run.

**Method.**
- *Alignment* (`train.py`, steps chosen on validation, never on test): A0 none; A1 `--demean`, removes each subject's mean response over its training trials (electrode × time: the response to "an image appeared", the same for every image); A2 `--align`, Euclidean alignment (E9); A3 `--subject-layer`, a learned 63 × 63 electrode mixing per subject, identity + δ, δ starting at 0 and pulled back to 0 by weight decay. Candidates trained: A0, A1 + A2, A1 + A2 + A3. The one with the best validation top-5 (single trial, all subjects pooled) becomes the shared row.
- *Shared encoder*: ShallowCNN, CLIP loss, z-scored CLIP ViT-H/14 targets, seed 0, as E2, trained on the 534,728 training trials of the 10 subjects. One pooled epoch has 10× the steps of a per-subject epoch, so at most 30 epochs with patience 5 (E2: 60, patience 10). Trials stay in RAM and go to the GPU by batch. Test scores are computed per subject on its own trials, among the 200 test images, as for E2.
- *Maps on validation images* (`occlusion.py --split val --n 200`): 200 validation images drawn at random (seed 0), the E2 encoder of each subject, swap fill. Encoder (CLIP) and generation (DINOv2) maps. The test images are never used to shape a model.
- *MapCNN* (`models.MapCNN`): ShallowCNN whose input is multiplied by a positive learned weight per electrode and per time sample. Start weights from the generation maps (`occlusion.map_weights`): normalised drop of each region and 100 ms window, averaged over subjects 0–4 (see above), negative drops set to 0, then weight = 0.2 + 0.8 × drop / largest drop. Each electrode gets its region's value, each sample its window's. Floor 0.2: no electrode or moment starts at 0. Weights have no weight decay; the convolution weights do, so a small start weight is costly to undo (soft prior). Control: the inverted map (see above).
- *Images*: averaged test predictions of each subject, plain (no snapping), SDXL-Turbo + IP-Adapter, same starting noise. DINOv2 2-way and the papers' 8 metrics (E11). Paired Wilcoxon over the 10 subjects.

**Results.**

*Start map* (subjects 0–4, generation maps on validation images). Electrodes: parieto-occipital 1.00, parietal 0.92, occipital 0.89, temporal 0.62, centro-parietal 0.38, the frontal and central regions 0.22–0.26. Time: 100–200 ms 1.00, 200–300 ms 0.98, 300–400 ms 0.93, 0–100 ms 0.41, 400–600 ms 0.46–0.55, after 600 ms 0.20–0.33.

*Alignment on validation* (single-trial top-5, all subjects pooled): A0 1.64 %, A1 + A2 1.87 %. E2 mean is 2.62 %. A1 + A2 became the shared row.

*Test, per subject* (mean over the 10 subjects; trial = single-trial top-5 among 200 images; avg = top-1 with the ~80 repeats averaged; 2-way = DINOv2 2-way of the generated images, chance 0.5):

| Encoder | Trial top-5 (%) | Avg top-1 (%) | Image 2-way |
|---|---|---|---|
| E2: plain CNN per subject | 13.5 | 16.1 | 0.636 |
| Plain CNN shared, A0 | 12.2 | 9.9 | – |
| MapCNN shared, A1 + A2, real map | 14.1 | 11.6 | 0.592 |
| MapCNN per subject, real map | **15.0** | 14.5 | **0.641** |
| MapCNN per subject, inverted map (control) | 11.5 | 7.2 | 0.624 |

Paired comparisons (difference of means, subjects better / 10, Wilcoxon p, two-sided):

| Comparison | Trial top-5 | Avg top-1 | Image 2-way |
|---|---|---|---|
| Q1: shared plain CNN (A0) vs E2 | −1.3, 1/10, p = 0.014 | −6.2, 1/10, p = 0.006 | not generated |
| Q2: per-subject MapCNN real vs E2 | **+1.5, 10/10, p = 0.002** | −1.6, 4/10, p = 0.34 | +0.005, 5/10, p = 0.65 |
| Q2: real map vs inverted map | **+3.5, 10/10, p = 0.002** | **+7.3, 10/10, p = 0.002** | **+0.017, 9/10, p = 0.018** |
| Q3: shared MapCNN vs E2 | +0.6, 6/10, p = 0.38 | −4.5, 1/10, p = 0.010 | −0.045, 2/10, p = 0.010 |
| Q3: shared MapCNN vs per-subject MapCNN | −1.0, 3/10, p = 0.16 | −2.9, 3/10, p = 0.043 | −0.050, 0/10, p = 0.002 |
| exploratory: shared MapCNN (A1 + A2) vs shared plain CNN (A0) | +1.8, 10/10, p = 0.002 | +1.7, 9/10, p = 0.008 | – |

The last row mixes two changes (MapCNN and alignment), so it does not say which one helped.

*Learned weights.* The electrode and time weights stay close to their start. After training, the real-map models still weight 100–200 ms highest (0.95–0.99) and 900–1000 ms lowest (0.28–0.30). The inverted-map models still weight 900–1000 ms highest (0.79–0.86) and never raise 100–200 ms above 0.47. The map acts as a strong prior: the encoder does not undo a bad start during training (best epochs 16–32).

Training time: 9 s per epoch per subject; 84 s per pooled epoch (535k trials).

**Conclusion.**
1. *One encoder for all subjects* (Q1): no. Without alignment, the shared CNN is worse than E2 in 9 of 10 subjects, and much worse on averaged decoding (−6 points top-1). With A1 + A2 and the MapCNN it gets back to E2 on single trials, but stays below on averaged decoding (−4.5 points) and on images (−0.045). With a 717k-parameter CNN, the subjects' differences cost more than the 10× data brings. A3 (learned per-subject mixing) and held-out subjects were not tested.
2. *Map-shaped architecture* (Q2): it helps single trials and not averaged decoding. MapCNN beats E2 on single-trial top-5 in 10/10 subjects (+1.5 points). It does not beat E2 on averaged top-1 (−1.6, n.s.) or on images (+0.005, n.s.). It is E4's pattern again, in a softer form: down-weighting electrodes and late time removes noise on one trial, and averaging over 80 trials already removes that noise. The map content matters: the inverted map is far worse on all three scores (10/10, 10/10, 9/10).
3. *Both together* (Q3): no. The shared MapCNN is worse than per-subject MapCNN and E2 on images, in 8–10 of 10 subjects.
4. *What the image score sees.* Averaged top-1 drops by half from the real map to the inverted one (14.5 → 7.2 %), and the image 2-way drops by 0.017 only (0.641 → 0.624). The generated images change much less than the decoding. The image score does follow the decoding in the same direction (9/10). But a gain of one or two points of retrieval cannot be seen in the images with 200 test images (each 2-way has a 95 % interval of about ± 0.04). So the plain-generation 2-way score is too coarse to rank encoders that differ by a few retrieval points.

Best encoder for the report: E2 for averaged decoding and images (simplest, not beaten); MapCNN per subject for single trials.

Setup and scores: [README](README.md).
