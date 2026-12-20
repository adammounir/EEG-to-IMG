# Combining datasets: does THINGS-EEG2 help the small dataset (Alljoined)?

**Question.** Alljoined has 574 training images (8 subjects pooled); THINGS-EEG2 has 13,232 per subject. Does the
large dataset help a model of the small one, by training on both together, or by pre-training on THINGS-EEG2 and
fine-tuning on Alljoined?

**Code.** `combine_data.py` (two prepared files in one training set, tested on the first), `train.py --init` (start
from the weights of another run), `train.py --stream` (data larger than the GPU), `data.load` memory-maps the file.
Jobs: [`jobs/dce/combo.sh`, `jobs/dce/transfer.sh`](../../jobs/dce/README.md).

**Setup.** ShallowCNN, CLIP loss, CLIP ViT-H/14 targets, as in the other experiments. Every model uses the 59
electrodes common to both datasets. Retrieval among Alljoined's 192 test images (chance: top-1 0.52 %, top-5 2.6 %,
rank 0.5). "Averaged": the predictions of an image's repeats are averaged first. One JSON per run in this folder
(`metrics.json` of `train.py`, paths of the cluster's temporary folder replaced by `$TMPDIR`).

## Results

| Alljoined model | Seeds | Top-1 single trial (%) | Top-1 averaged (%) [min–max] | Top-5 averaged (%) | Rank averaged | Best epoch |
|---|---|---|---|---|---|---|
| A. From scratch | 3 | 1.23 | 1.89 [1.76–2.08] | 9.03 | 0.676 | 15, 19, 12 |
| B. Alljoined + THINGS-EEG2 together | 1 | 0.60 | 0.59 | 2.60 | 0.507 | 3 |
| C. B with Euclidean alignment | 1 | 0.70 | 0.59 | 3.39 | 0.512 | 5 |
| Pre-trained on THINGS-EEG2, fine-tuned | 3 | 1.32 | 2.65 [2.54–2.86] | 10.48 | 0.702 | 15, 23, 19 |

The THINGS-EEG2 model used for pre-training (`transfer/things-eeg2-59ch`, seed 0), on THINGS-EEG2's 200 test
images: top-1 3.06 % single trial, 7.20 % averaged, top-5 averaged 27.35 %.

## Conclusion

- **Fine-tuning helps the small dataset.** Pre-trained on THINGS-EEG2, Alljoined's averaged top-1 goes from
  1.89 % to 2.65 %, and each of the 3 fine-tuned seeds is above each of the 3 seeds trained from scratch.
- **Training on both at once does not.** B and C are at chance, on validation as on test (best epochs 3 and 5).
  THINGS-EEG2 has far more trials than Alljoined, so the model may simply fit THINGS-EEG2; the cause was not
  investigated, and a bug is not excluded.
- Follow-up in [`results/transfer-eeg1/`](../transfer-eeg1/README.md): pre-training on a larger dataset (THINGS-EEG1, 48 subjects).
