# Transfer from THINGS-EEG1: does a larger pre-training dataset help more?

**Question.** Pre-training on THINGS-EEG2 helps Alljoined ([`results/combine-datasets/`](../combine-datasets/README.md)).
THINGS-EEG1 is much larger in subjects: 48 instead of 10. If the data were the limit, pre-training on it, or on
both in a row, should help more. Does it also help THINGS-EEG2 itself?

**Data.** THINGS-EEG1 (Grootswagers et al. 2022, subjects 1-48; subjects 49-50 have 127 channels and are left
out), with the same NeuralBench preprocessing as THINGS-EEG2: 63 electrodes, 120 time points. Every image of a
THINGS-EEG2 test concept is removed from its training and validation sets, so no pre-trained model has seen these
concepts: 756,861 training and 187,026 validation trials are left. Its own test set (200 images) is kept whole.

**Setup.** ShallowCNN, CLIP loss, CLIP ViT-H/14 targets. All models here use the 58 electrodes common to
the three datasets; the THINGS-EEG2 pre-training of `combine-datasets` used 59 (one more, not in THINGS-EEG1).
Jobs: [`jobs/dce/prep-things1.sh`, `jobs/dce/transfer-eeg1.sh`](../../jobs/dce/README.md). One `metrics.json` per run
in this folder.

## Results

Alljoined, 192 test images (chance: top-1 0.52 %, rank 0.5); "averaged": the predictions of an image's repeats are
averaged first. The first two rows come from [`results/combine-datasets/`](../combine-datasets/README.md).

| Alljoined model | Channels | Seeds | Top-1 single trial (%) | Top-1 averaged (%) [min–max] | Top-5 averaged (%) | Rank averaged | Best epoch |
|---|---|---|---|---|---|---|---|
| From scratch | 59 | 3 | 1.23 | 1.89 [1.76–2.08] | 9.03 | 0.676 | 15, 19, 12 |
| Pre-trained on THINGS-EEG2 | 59 | 3 | 1.32 | 2.65 [2.54–2.86] | 10.48 | 0.702 | 15, 23, 19 |
| Pre-trained on THINGS-EEG1 | 58 | 3 | 1.33 | 2.69 [2.60–2.80] | 10.63 | 0.699 | 14, 12, 17 |
| Pre-trained on THINGS-EEG1, then THINGS-EEG2 | 58 | 3 | 1.36 | 2.86 [2.80–2.99] | 11.20 | 0.706 | 9, 10, 12 |

THINGS-EEG2 and THINGS-EEG1, 200 test images each (chance: top-1 0.5 %), one seed:

| Model | Channels | Top-1 single trial (%) | Top-1 averaged (%) | Top-5 averaged (%) | Rank averaged | Best epoch |
|---|---|---|---|---|---|---|
| THINGS-EEG2 from scratch (`combine-datasets`) | 59 | 3.06 | 7.20 | 27.35 | 0.873 | 33 |
| THINGS-EEG2, pre-trained on THINGS-EEG1 | 58 | 3.03 | 7.45 | 25.65 | 0.859 | 31 |
| THINGS-EEG1 from scratch, on its own test set | 58 | 1.69 | 3.13 | 13.61 | 0.758 | 17 |

## Conclusion

- **Every pre-training helps Alljoined, and by the same amount.** The 9 pre-trained seeds are all above the 3 seeds
  from scratch. THINGS-EEG1 alone gives the same gain as THINGS-EEG2 (2.69 vs 2.65 %).
- **EEG1 then EEG2 is the best mean (2.86 %), but not a clear gain:** its range overlaps the THINGS-EEG2
  pre-training's (2.80–2.99 vs 2.54–2.86), with 3 seeds.
- **Pre-training on THINGS-EEG1 does not help THINGS-EEG2** (7.45 vs 7.20 % averaged top-1, 25.65 vs 27.35 % top-5,
  one seed each).
- So more pre-training data does not lift this model: the limit seems to be the method (a 0.7 M-parameter CNN
  trained with a CLIP loss), not the amount of EEG.
- Caveats: 58 vs 59 channels between the THINGS-EEG1 and THINGS-EEG2 rows; one seed on THINGS-EEG2. The reverse
  transfer (THINGS-EEG2 -> THINGS-EEG1) was not run.
