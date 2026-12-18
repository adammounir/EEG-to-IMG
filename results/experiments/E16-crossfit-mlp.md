# E16. The correction network on five times more pairs, and how far it can go

**Question.** Adam's `crossfit` branch shows, in CLIP space only, that the correction network (E6's MLP) improves when it is trained on the cross-fitted predictions of the training images as well (about 5 times more pairs). (1) Does this MLP also give better images, on THINGS-EEG2 and on Alljoined-1, so that it can replace E6's MLP everywhere in the report? (2) Is the MLP at its limit: would more pairs, another size or another loss still improve it?

**Why.** The report presents the correction network as its main method. If the better MLP replaces E6's, every result built on it must be measured again with it: the THINGS-EEG2 test images, the Alljoined rows (zero-shot and fine-tuned, E8), the papers' eight metrics (E11), and the generator-side corrections (E10), which start from the MLP's output. The training study tells whether the reported MLP is the best this approach gives, or only one point of a curve that still rises.

**Method.** One job, `data/e16.sh`; code `mlp_study.py` (new), `crossfit.py` (Adam), `refine.py` (`Refiner` and `train_mlp` take width, depth, dropout and temperature; defaults unchanged), `adapt.py --tag`.

1. *Fold encoders* (`crossfit.py fold` + `train.py`, unchanged): per THINGS-EEG2 subject, the training images are split into 5 folds (by image, seed 0, the same folds as Adam's and E8's); an encoder trained without fold k predicts fold k. 50 encoders, retrained here because Adam's are on the DCE cluster. Two workers share the GPU.
2. *Pairs* (`mlp_study.py pairs`): E6's validation pairs (the 10 E2 encoders predict their subject's validation images, averaged per image, raw CLIP space), with E6's 330 held-out images read from E6's file, plus one cross-fitted pair per training image and subject (13,232 × 10).
3. *Training study* (`mlp_study.py grid`). Every MLP is trained on the same pool and stopped on the same held-out pairs. **main** = E6's recipe (residual MLP, width 2048, depth 2, dropout 0.1, MSE + contrastive term with weight 1 and temperature 0.05, AdamW 3e-4) on every pair. Fixed in advance as the report's correction network, whatever the study shows. One change at a time:
   - pairs: E6's pairs only (`val-only`, E6 retrained); a random 1/16, 1/8, 1/4, 1/2 of all pairs;
   - width 512, 1024, 4096; depth 1, 4; dropout 0, 0.3;
   - contrastive weight 0 (pure regression), 0.5, 2; temperature 0.02, 0.1;
   - seeds 1 and 2 of main (spread due to the training alone).

   Scores: CLIP-space 2-way, top-1 and cosine on the held-out pairs (mean over 10 subjects, 330 images each), and the images: subject 0's 330 held-out images generated from each MLP's output and scored with DINOv2 (2-way, 95 % bootstrap interval). The held-out pairs also stop training, as in E6, so these scores are slightly optimistic, the same way for every configuration. Reading fixed in advance: the MLP is "at its limit" on an axis if no setting of that axis beats main by more than the spread of the three seeds in CLIP space and by more than the interval on the images.
4. *Test, THINGS-EEG2*: main on the 10 E2 encoders' test predictions; images (`e16-mlp-sub<s>`), DINOv2 scores, compared with the plain prediction and with E6 (`e6-mlp-sub<s>`), paired over subjects.
5. *Alljoined-1*: main applied zero-shot (`e16-alljoined-zeroshot-seed<s>`); then E8 again with main as the starting point (`adapt.py fit --things-mlp runs/e16/nets/main.pt --tag e16`, E8's fold encoders): ridge, mlp, things-mlp and ft-mlp on the 194 validation images, the best chosen automatically as in E8, then its test images (seeds 0–2, `e16-alljoined-e8-<method>-seed<s>`).
6. *Eight metrics*: `score.py --benchmark` on the new folders (E11).
7. *E10 again from main*: the test-time loop and the learned emulator, with main instead of E6's MLP (`invert.py --refiner runs/e16/nets/main.pt`), choice on validation images, then test. The loop's step 0 also gives the cosine between a generated image's CLIP embedding and the vector it was drawn from (0.385 with E6).

**Results** (`e16`, 1 h 04, with Adam's 50 fold encoders from the DCE; `e16b`, 5 min). E10 (step 7) was dropped for time: the report keeps E10 on E6's MLP, with a footnote.

*Pairs.* 33,080 validation pairs (3,300 held out, E6's images) + 132,320 cross-fitted pairs: 162,100 training pairs.

*Training study* (CLIP: held-out 2-way, mean over 10 subjects; images: DINOv2 2-way, subject 0, 330 held-out images, 95 % CI about ±0.03).

| Configuration | Pairs | CLIP 2-way | CLIP top-1 | Image 2-way |
|---|---|---|---|---|
| none | – | 0.775 | 3.8 % | 0.658 |
| 1/16 of all pairs | 10,131 | 0.864 | 7.1 % | 0.659 |
| 1/8 | 20,262 | 0.871 | 8.0 % | 0.665 |
| validation pairs only (E6 retrained) | 29,780 | 0.869 | 8.4 % | 0.691 |
| 1/4 | 40,525 | 0.875 | 8.8 % | 0.658 |
| 1/2 | 81,050 | 0.881 | 9.8 % | 0.682 |
| **main** (all pairs), seeds 0 / 1 / 2 | 162,100 | 0.884 / 0.886 / 0.887 | 10.6 / 10.5 / 10.1 % | 0.677 / 0.698 / 0.697 |
| width 512 / 1024 / 4096 | 162,100 | 0.884 / 0.884 / 0.883 | | 0.696 / 0.689 / 0.662 |
| depth 1 / 4 | 162,100 | 0.882 / 0.884 | | 0.679 / 0.702 |
| dropout 0 / 0.3 | 162,100 | 0.884 / 0.884 | | 0.677 / 0.683 |
| contrastive weight 0 / 0.5 / 2 | 162,100 | 0.653 / 0.878 / 0.891 | | 0.666 / 0.677 / 0.696 |
| temperature 0.02 / 0.1 | 162,100 | 0.890 / 0.873 | | 0.666 / 0.700 |

*Test, THINGS-EEG2* (DINOv2, 10 subjects): plain 0.636, E6 0.724, **main 0.738 ± 0.022** (top-1 7.8 %, top-5 22.4 %); main > E6 in 8/10 subjects (Wilcoxon p = 0.037), > plain in 10/10 (p = 0.002). CLIP space: 2-way 0.934, top-1 20.0 % (E6 0.928, 17.3 %); cosine with own embedding 0.247 (plain 0.396). Eight metrics: high-level share 33 % (E6 32 %, plain 21 %). Cosine between CLIP(G(v)) and v on the 330 validation images: 0.427 (E6 0.385, recomputed the same way: identical to E10).

*Alljoined-1* (3 seeds, 192 test images): main zero-shot 0.612 ± 0.016 (E6 0.621). E8 with main as start, chosen on validation images (none 0.647, ridge 0.625, things-mlp 0.623, mlp 0.649, **ft-mlp 0.669**): test 0.678 ± 0.016 (E8 0.676). E16b, asked by the user after these results, Adam's recipe on Alljoined (`adapt.py --val-pairs`: the 574 cross-fitted training pairs + the seed-0 encoder's 194 validation pairs, 768 pairs, 10 % held out to stop), from scratch: **0.711 ± 0.013** (0.726, 0.701, 0.706; top-1 4.7 %, top-5 15.8 %), above plain in every seed; the same pairs from main (ft-mlp): 0.664. No validation image is left to choose between them; one network for the 3 seeds.

**Added for the report (2026-12-18, 23:15).** `python docs/report/make_figures.py vectors` (CPU, nothing trained) scores the THINGS-EEG2 *test* vectors of the networks above, per subject, in raw CLIP space. Output: `E16-vectors.json`, drawn by `make_figures.py pairs` (Figure 3 of the report).

*Number of pairs, test vectors* (mean over 10 subjects; gain over the previous size, subjects improved, Wilcoxon p).

| Pairs | 2-way | Top-1 | Gain in 2-way |
|---|---|---|---|
| 0 (plain vectors) | 0.811 | 7.2 % | |
| 10,131 | 0.905 | 13.9 % | |
| 20,262 | 0.912 | 14.2 % | +0.007, 9/10, p = 0.004 |
| 40,525 | 0.918 | 16.8 % | +0.006, 9/10, p = 0.006 |
| 81,050 | 0.926 | 18.0 % | +0.008, 10/10, p = 0.002 |
| 162,100, seeds 0 / 1 / 2 | 0.934 / 0.930 / 0.932 | 20.0 / 19.3 / 18.7 % | +0.008, 10/10, p = 0.002 |
| 29,780, validation pairs only | 0.926 | 17.9 % | |

*What the MLP changes* (test vectors, mean over 10 subjects).

| | Plain | Snapping | MLP (main) | True embedding |
|---|---|---|---|---|
| 2-way in CLIP space | 0.811 | 0.743 | 0.934 | 1 |
| Cosine with its own true embedding, normalised space (where the MLP is trained) | 0.081 | 0.197 | 0.149 | 1 |
| Cosine with its own true embedding, raw CLIP space | 0.396 | 0.639 | 0.247 | 1 |
| Cosine with the mean training embedding | 0.519 | 0.888 | 0.162 | 0.620 |
| Cosine with the nearest training embedding | 0.501 | 0.807 | 0.363 | 0.718 |
| Cosine between the vectors of two images | 0.508 | 0.798 | 0.225 | 0.391 |

The MLP moves each vector closer to its target in the normalised space (10/10 subjects, p = 0.002). In raw CLIP space the same cosine falls, because the MLP removes much of what all embeddings share; the vectors of different images then move apart. In its own z-scored space, the encoder has a top-1 of 16.1 %; the MLP's vectors reach 20.0 % in raw CLIP space (9/10 subjects, p = 0.016).

*Controls.* Subtracting a share of the mean training embedding from the plain vectors gives a top-1 of 11.0 % at best (share 0.75, chosen on the test images): the MLP does more than centring. The norm of the MLP's vectors (12.1, against 22.2 for real embeddings) does not matter: the IP-Adapter's input layer gives the same tokens after rescaling (cosine 0.9998).

*Eight metrics of the from-scratch Alljoined MLP of E16b* (3 seeds): PixCorr 0.067, SSIM 0.265, AlexNet(2) 0.689, AlexNet(5) 0.777, Inception 0.691, CLIP 0.714, EffNet-B 0.918, SwAV 0.556. Better than plain in the three seeds for all but PixCorr (1/3).

*Reading.* The conclusion below ("close to its limit") rests on the held-out validation images (+0.003 for the last doubling). On the test vectors, averaged over 80 repeats instead of 4, every doubling still gains 0.006 to 0.008. The report therefore says that more pairs help, that the images gain less than the vectors (0.724 → 0.738), and that the curve may flatten beyond.

**Conclusion.** Five times more pairs give slightly better images on THINGS-EEG2 (0.724 → 0.738, 8/10 subjects). The study shows the network close to its limit: in CLIP space, each doubling of the pairs gains less (+0.003 for the last); width, depth and dropout change nothing; only the contrastive term matters much. On the images, every setting is within the interval and the seed spread (0.677–0.698); the CLIP-space ranking does not predict the image ranking. On Alljoined, the network must be trained on the errors of the Alljoined encoder: from scratch on 768 Alljoined pairs it reaches snapping's level (0.711 vs 0.712), whereas starting from the THINGS-EEG2 network does worse. E8's from-scratch MLP (574 cross-fitted pairs only) was no better than none on validation images; the difference here is the 194 validation pairs, predicted by the full encoder, whose errors match the test encoders'. Not tested separately.
