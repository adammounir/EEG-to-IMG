# Branch `crossfit`: does the learned correction (E6) improve with more training pairs?

**Question.** E6's refiners correct the encoder's predicted CLIP embeddings. They are trained on validation
predictions only (about 3.3k images per subject): the encoder has seen its training images, so its predictions of
them are too good to learn from. Cross-fitting gives an out-of-sample prediction of every training image (about
16.5k per subject, 5 times more pairs). Does the correction improve with them?

**Method.** `crossfit.py fold`: per subject, the training images are split into 5 folds (by image, the same folds for
every subject); an encoder is trained with one fold moved to the test split, so it predicts images it never saw:
50 encoders (10 subjects × 5 folds). `crossfit.py fit`: each refiner is trained twice, on (a) the validation pairs
only, as E6 (`val-*`), and (b) the validation and the cross-fitted training pairs (`crossfit-*`). Both use the same
held-out images (10 % of the validation images, never trained on) and the same test inputs: the real test
predictions of each of the 50 fold encoders. So (b) − (a) is the effect of more pairs alone. `none`: the encoder's
prediction, uncorrected. Refiners (`refine.py`): `mlp` (residual MLP, MSE + contrastive loss, E6's choice), `ridge`
(linear), `prior-w<w>` (conditional diffusion prior sampled with guidance w).

**Scores.** In CLIP space, not on generated images: 2-way identification of the refined embedding among the true
image embeddings (chance 0.5), top-1 and top-5 (chance 0.5 % and 2.5 % on the 200 test images). `test`: mean over
the 50 (subject, fold) encoders; `heldout-val`: mean over the 10 subjects. Per-row values in
[`crossfit-refine/report.json`](crossfit-refine/report.json); each fold encoder's `metrics.json` in `crossfit/`.

## Results

| Refiner | Pairs | Test 2-way | Test top-1 (%) | Test top-5 (%) | Held-out val 2-way |
|---|---|---|---|---|---|
| none | – | 0.803 | 6.11 | 20.81 | 0.775 |
| mlp | validation only (as E6) | 0.909 | 15.00 | 38.99 | 0.861 |
| **mlp** | **+ cross-fitted** | **0.923** | **18.58** | **45.66** | **0.875** |
| ridge | validation only | 0.650 | 2.48 | 8.16 | 0.618 |
| ridge | + cross-fitted | 0.659 | 2.88 | 8.58 | 0.624 |
| prior, w = 6 | validation only | 0.750 | 5.40 | 17.32 | 0.715 |
| prior, w = 6 | + cross-fitted | 0.742 | 5.69 | 18.96 | 0.710 |

(Prior with w = 1 and 3: lower still, in `report.json`.)

## Conclusion

- **More pairs help the MLP correction:** test top-1 15.0 → 18.6 %, 2-way 0.909 → 0.923. The 2-way is higher in
  49 of the 50 fold encoders and in all 10 subjects (mean over folds; sign test p = 0.002).
- The other refiners stay below the uncorrected prediction, with or without the extra pairs.
- The gain is measured in CLIP space only: images were not generated from these embeddings.
