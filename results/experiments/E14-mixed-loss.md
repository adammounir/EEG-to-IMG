# E14. Fixing the embeddings inside the encoder: CLIP loss + cosine to the target

**Questions.**
1. Does an encoder trained with a mixed loss (contrastive + match of the target vector) give images as good as the plain encoder followed by a post-hoc fix (E5 snapping, E6 learned correction)?
2. Do the two gains add up: mixed-loss encoder followed by snapping or by the learned correction?

**Why.** The encoder is trained with a contrastive CLIP loss. Its outputs tell the images apart but do not look like real CLIP image embeddings, so the generator wastes part of them. So far we have fixed this after the fact. Snapping (E5, no training) replaces each prediction by the mean of 20 real embeddings near it: DINOv2 2-way 0.636 → 0.714. The learned correction (E6, an MLP trained on the encoder's out-of-sample errors) gives 0.724. The alternative is to fix it inside the encoder, as ATM (arXiv 2403.07721) does for generation, with a loss λ · CLIP + (1 − λ) · regression to the target embedding. E6 already showed both ends after the encoder: pure regression (ridge, mlp-mse) gives realistic vectors but pulls them toward the mean and loses discrimination; contrastive gives discrimination without realism. A mixed loss inside the encoder has not been tested here (PROJECT.md log, 2026-12-16: "a loss that also matches the full vector").

**Loss.** `losses.MixedLoss` (`train.py --loss mix --clip-weight λ`):

L = λ · ClipLoss(z, y) + (1 − λ) · CosineMSE(z, y),

where CosineMSE = ‖z/‖z‖ − y/‖y‖‖² = 2 − 2 cos(z, y), the existing `mse` loss. λ = 1 is the E2 encoder (`--loss clip`), λ = 0 is pure regression of the direction (`--loss mse`).

*Why a cosine and not a plain MSE.* The CLIP loss uses only the direction of the prediction, and `generate.to_clip_space` sets the norm of every prediction before it reaches the generator. Only the direction reaches the image. A cosine to the target is an MSE between unit vectors: it matches what the generator receives, and it is on the same scale as the CLIP term (both O(1)). A plain MSE would also fit the norm, which is thrown away.

*Why in the z-scored space, not in raw CLIP space* (see E1).
- The z-scored targets are the setting of every baseline (E2, E5, E6). With the z-scored space, the loss is the only change.
- `to_clip_space` undoes the z-scoring: a prediction whose direction equals the target's z-scored direction becomes the target's raw embedding (up to the norm, which is fixed in the same way for every condition). So matching the direction in z-space is matching the vector the generator reads. The shared component of CLIP vectors (cosine 0.62 with the mean, E1) is added back by this conversion.
- In raw CLIP space, the cosine is dominated by that shared component and a few large dimensions. A raw cosine term is mostly satisfied by predicting the mean image: the pull toward the mean that E6's regressions showed. E1 also showed that raw-space training does not improve the images.
- Limitation: z-scoring weights all 1024 dimensions equally. The raw cosine, which the generator is closer to, is dominated by a few high-variance dimensions. A good z-space cosine does not guarantee a good raw cosine, so the raw cosine is measured (below).

*Grid of λ.* The CLIP loss multiplies the similarities by a learned 1/τ. In E2 subject 0, τ falls from 0.077 (epoch 1) to about 0.022 at the best epoch (30), so 1/τ ≈ 45. Roughly, the gradient of the CLIP term is then 1/τ times larger than that of the cosine term at equal weight (whose gradient is at most 2 per unit vector). The two pulls are about equal near λ ≈ 2/(2 + 45) ≈ 0.04 (an order of magnitude, not a measurement). Grid, log-spaced around that point: λ ∈ {0.5, 0.1, 0.02}, plus the two ends λ = 1 (E2) and λ = 0 (`mse`).

**Method.**
- *Data, encoder, generator, score:* as E2 (see [README](README.md)): THINGS-EEG2, ShallowCNN, one model per subject, z-scored CLIP ViT-H/14 targets, seed 0, epoch chosen on validation (single-trial top-5), SDXL-Turbo + IP-Adapter, averaged test EEG, 1 step, same starting noise, DINOv2-large 2-way.
- *Stage A, choice of λ (subject 0, validation images only).* Train λ = 0.5, 0.1, 0.02 and λ = 0 on subject 0. λ = 1 is the E2 encoder (copied, so that refine.py does not overwrite E6's files in E2's folder). For each of the 5 encoders, `refine.py` (one run per call) exports the averaged predictions on 330 held-out validation images in raw CLIP space (`refined-none-val.pt`). The held-out images depend only on the seed and the number of runs, so they are the same 330 for every encoder (score.py warns otherwise). They are not E6's 330. Generate them, score with DINOv2. **Rule, fixed in advance:** the mixed λ (0.5, 0.1 or 0.02) with the highest 2-way goes to stage B, even if λ = 1 or λ = 0 scores higher: the question needs a mixed encoder on 10 subjects. The choice is made by the script; no test image is generated before it. The validation images are also used to choose the epoch, as in every run.
- *Stage B, test (10 subjects).* Train the chosen λ on subjects 1–9 (subject 0 comes from stage A). Conditions on the 200 test images:

| | Plain | + snap, K = 20 (E5) | + learned MLP (E6) |
|---|---|---|---|
| E2 encoder (λ = 1) | E2, exists | E5, exists | E6, exists |
| Mixed encoder (chosen λ) | **M**, new | **M + snap**, new | **M + MLP**, new |

  M + MLP uses a new MLP fitted with E6's recipe (`refine.py --methods mlp`) on the mixed encoders' own validation errors (10 subjects pooled): the correction learns the errors of the encoder it corrects. Snapping is in the encoder's z-scored space, as E5.
- *Seeds and subjects.* Seed 0 only, 10 subjects. The test is over subjects. E3 showed that a second seed moves subject 0's 2-way by 0.045, so one subject cannot decide; 10 subjects can.
- *Metrics.*
  - Images (main): DINOv2 2-way of the generated images (chance 0.5), top-1, top-5, 95 % bootstrap interval over images. Also the papers' 8 metrics (E11, `score.py --benchmark`).
  - Vectors given to the generator (raw CLIP space, test, from `refine-report.json`): discrimination = 2-way, top-1, top-5 among the 200 test images; realism = cosine with the own image's embedding (`cos_own`), with the mean training-image embedding (`cos_mean`, the E1 diagnostic) and with the nearest training-image embedding (`cos_nn`, distance to real embeddings). The row `true` gives the values of the real test embeddings. The E2 rows come from a refit on copies of the E2 runs (`runs/e14/refine-clip`), because E6's report has no realism columns. Its MLP row is an E6 rerun, not the MLP that made the E6 images. For z-scored encoders, `cos_mean` should be close to the real value by construction (the conversion adds the mean back); `cos_own` and `cos_nn` are the informative ones.
  - Encoder space (from `metrics.json`): single-trial top-5 and averaged top-1, test, as E2 and E13.
- *Statistics.* Per subject, the 2-way of each condition; paired two-sided Wilcoxon signed-rank test over the 10 subjects (smallest possible p = 0.002); difference of means and subjects better / 10.

**Comparisons fixed in advance** (DINOv2 2-way, test, 10 subjects; Holm correction over these 4):

| | Comparison | Question |
|---|---|---|
| P1 | M vs E2 | Does the mixed loss improve the images at all? |
| P2 | M vs E6 | Is the fix inside the encoder as good as the learned fix after it? "As good as" = the 95 % t-interval of the paired mean difference lies above −0.02 (about a quarter of E6's gain over E2, +0.088). A non-significant p is not enough. |
| P3 | M + MLP vs E6 | Do the encoder fix and the learned correction add up? |
| P4 | M + snap vs E5 | Do the encoder fix and snapping add up? |

"Add up" also needs M + MLP > M and M + snap > M (secondary). Secondary, uncorrected: M vs E5, M + snap vs M, M + MLP vs M, the 8 benchmark metrics, CLIP-space and encoder-space scores. Anything else is exploratory.

*Expected (not a result).* The cosine term should raise `cos_own` and `cos_nn` of the plain predictions and lower retrieval in the encoder's space; how the images move is the open question. If M ≈ M + snap, the encoder already outputs realistic vectors and snapping has nothing left to fix.

**Commands** (one job; restart the notebook kernel first, it holds ~6 GB of VRAM; nothing else on the GPU). Script: `data/e14.sh` (stage A, automatic choice of λ, stage B).

```sh
docker compose run -d --name e14 job sh data/e14.sh
docker logs -f e14                                   # progress; ends with "== done"
docker inspect e14 --format '{{.State.StartedAt}} {{.State.FinishedAt}}'   # for the Runs table (UTC)
```

What the script runs, in order (D = `data/things-eeg2_clip-vit-h.pt`, R = `runs/e14`, G = `data/generated`, L = chosen λ):

```sh
python train.py --data $D --save-preds --out $R --loss mix mse --clip-weight 0.5 0.1 0.02 --subject 0
# copy E2 subject 0 (model.pt, metrics.json, test_preds.pt) to $R/cnn-clip-seed0-sub0
for m in clip mix0.5 mix0.1 mix0.02 mse; do
  python refine.py --things-runs $R/cnn-$m-seed0-sub0 --methods ridge --out $R/refine-val-$m
  python generate.py --data $D --run $R/cnn-$m-seed0-sub0 --split val --embeddings $R/cnn-$m-seed0-sub0/refined-none-val.pt --out $G/e14-val-$m
done
python score.py --data $D $G/e14-val-clip $G/e14-val-mix0.5 $G/e14-val-mix0.1 $G/e14-val-mix0.02 $G/e14-val-mse
# L = argmax of two_way over e14-val-mix{0.5,0.1,0.02}/scores.json, printed as "E14 chosen clip weight"
python train.py --data $D --save-preds --out $R --loss mix --clip-weight $L --subject 1 2 3 4 5 6 7 8 9
# copy E2 subjects 1-9 to $R/cnn-clip-seed0-sub<s>
python refine.py --things-runs $R/cnn-mix$L-seed0-sub{0..9} --methods mlp --out $R/refine-mix$L
python refine.py --things-runs $R/cnn-clip-seed0-sub{0..9} --methods mlp --out $R/refine-clip
for s in 0 … 9:   # plain, snapped, corrected
  python generate.py --data $D --run $R/cnn-mix$L-seed0-sub$s --average --out $G/e14-mix$L-sub$s
  python generate.py --data $D --run $R/cnn-mix$L-seed0-sub$s --average --snap 20 --out $G/e14-mix$L-snap20-sub$s
  python generate.py --data $D --run $R/cnn-mix$L-seed0-sub$s --embeddings $R/cnn-mix$L-seed0-sub$s/refined-mlp.pt --out $G/e14-mix$L-mlp-sub$s
python score.py --data $D <the 30 new folders>
python score.py --benchmark --data $D <the 30 new folders>
```

The E2, E5 and E6 images and scores already exist (`$G/things-eeg2_clip-vit-h-cnn-clip-seed0-sub<s>-avg-test`, `…-avg-snap20-test`, `$G/e6-mlp-sub<s>`) and are not regenerated. Stage B's refine.py writes new `refined-none-val.pt` into `cnn-mix$L-seed0-sub0` and `cnn-clip-seed0-sub0` (a different held-out set, the first run's); stage A's images and scores are already saved by then.

**Compute estimate** (from the Runs table of PROJECT.md; not measured for this job).

| Step | Basis | Estimate |
|---|---|---|
| A1. 4 encoders, subject 0 | E2 subject 0: 5 min 41 s (40 epochs × 8 s); up to 60 epochs | 23–35 min |
| A2. 5 × refine.py (ridge, one run) + 1,650 validation images + score | refine on 13 runs: ~2 min; ~4 images/s | 10–14 min |
| B1. 9 encoders | E2 subjects 3–9: 41 min for 7 (~6 min each) | 53–75 min |
| B2. 2 × refine.py (MLP, 10 runs) | E6: 2 min 20 s with 4 methods | 4–6 min |
| B3–B4. 6,000 test images + DINOv2 scores | `night-6`: 4,000 images + score in 18 min | 27–30 min |
| B5. 8 metrics on 30 folders | `bench2`: 86 folders in 16 min | 5–6 min |
| **Total** | | **~2 h 05 – 2 h 45** |

Memory: as E2 (the 12.6 GB data file in RAM; peak well under the 50 GB cap, not measured for this job). One GPU job at a time.

**Results.** (empty until the job has run)

**Conclusion.** (empty)

Setup and scores: [README](README.md).
