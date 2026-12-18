# Story: learning to correct the vector

**Message.** One vector links the EEG encoder to the image generator.
The encoder makes errors in this vector, and these errors can be learned.
An MLP corrects the vector without changing either model, and it improves when it sees more errors.

## The argument, section by section

1. **Introduction.** At best, the images keep the category of what was seen. The encoder knows more than its vector shows: the seen image is first for 16.1 % of the test images in the encoder's own space, and for 7.2 % in the CLIP space that the generator reads. So we correct the vector.
2. **Method.** The MLP learns from pairs (plain vector, true embedding) on images that the encoder was not trained on: its validation images, then cross-fitting, which gives five times more pairs without new recordings.
3. **The MLP improves the images (4.2).** Six of the eight metrics in all 10 subjects, low-level and high-level; PixCorr does not change, SSIM decreases. DINOv2: 0.636 → 0.738. In the normalised space where it is trained, the MLP moves each vector closer to its target (cosine 0.08 → 0.15). It also removes much of what all embeddings share, so in raw CLIP space the vectors of different images move apart.
4. **Simpler corrections (4.3).** Better than snapping (0.714) in all 10 subjects for DINOv2. Ridge regression and diffusion prior do not help.
5. **More pairs (4.4).** Every doubling improves the vectors. The images gain less: 0.724 → 0.738.
6. **Another headset (4.5).** 768 pairs are enough on Alljoined-1 (0.633 → 0.711), but the MLP of THINGS-EEG2 does not transfer.
7. **Discussion.** Most of the gap remains. Next step: design the encoder and the correction together.

## Where each number comes from

| In the report | Source |
|---|---|
| Table 1, eight metrics | `data/generated/<folder>/benchmark.json` (`score.py --benchmark`) |
| Table 1, DINOv2 | `data/generated/<folder>/scores.json` (`score.py`) |
| Folders, THINGS-EEG2 | plain `things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-test`, snapping `things-eeg2_clip-vit-h-cnn-clip-seed0-sub*-avg-snap20-test`, MLP 30k `e6-mlp-sub*`, MLP 162k `e16-mlp-sub*`, true `things-eeg2_clip-vit-h-true-test` |
| Folders, Alljoined-1 | plain `e6-alljoined-none-seed*`, snapping `e5-alljoined-snap20-seed*`, MLP `e16v-alljoined-mlp-seed*`, true `alljoined1_clip-vit-h-true-all-test` |
| Table 1, ATM | arXiv 2403.07721v7, Table 7, subject 8 |
| Test vectors (4.2, 4.3, 4.4, Figure 3 left, Discussion) | `docs/experiments/E16-vectors.json` (`make_figures.py vectors`) |
| Held-out scores by number of pairs and network size (4.4) | `runs/e16/report.json`, split `heldout-val` |
| Ridge, prior and plain vectors in CLIP space (4.3), held-out plain vectors 0.775 (4.4) | `results/crossfit/crossfit-refine/report.json`; prior: best of three guidance weights |
| Ridge and prior on images (4.3) | `data/generated/refine-val-sub0-*` (E6) |
| Alljoined-1 variants (4.5) | `e16-alljoined-zeroshot-seed*` 0.612, `e16v-alljoined-ft-mlp-seed*` 0.664, `e16-alljoined-e8-ft-mlp-seed*` 0.678 |
| DINOv2 encoder (Discussion) | E7: `runs/things-eeg2_dinov2-l16`, `data/generated/e7-dino-route-sub*` |
| p-values | two-sided Wilcoxon signed-rank tests over the 10 subjects; Holm over the eight metrics |

## Questions a reviewer may ask

- *Does snapping use the seen image?* No. It averages the 20 training images nearest to the prediction, so it can only return a blend of the training images.
- *Why does SSIM decrease?* Not explained. The report states it and claims no gain on the pixels.
- *Why does the raw cosine with the target fall (0.40 → 0.25) if the loss pulls towards the target?* The loss is computed in the normalised space, where the cosine rises (0.08 → 0.15, 10 of 10 subjects). In raw space the cosine is dominated by the part common to all embeddings, which the MLP reduces (cosine with the mean embedding 0.52 → 0.16).
- *Is the gain only a change of norm or of mean?* No. The generator's input layer normalises the vector, so its norm has no effect (cosine 0.9998 between the tokens with and without rescaling). Subtracting a share of the mean embedding gives a top-1 of 11.0 % at best, against 20.0 % with the MLP.
- *Is the MLP at its limit?* Not on the test vectors (+0.008 for the last doubling). On the held-out validation images, the last doubling gives +0.003. A larger network does not help.
- *Do more pairs improve the images?* Measured at two sizes only: 8 of 10 subjects, p = 0.037. On the 330 held-out images of subject 1, the sizes cannot be told apart (interval about ±0.03).
- *Was the test set used to choose the method?* Not on THINGS-EEG2: the recipe was fixed on validation images. On Alljoined-1, the network trained from scratch was tried last, after the test scores of the others; the variant chosen on validation images gives 0.678.
- *Why 21 M parameters?* Not needed: width 512 (2.1 M) gives the same held-out score (0.884).
- *Subject numbers?* Our files use indices in text order: 0 = subject 1, 1 = subject 10, 2 to 9 = the subject's own number. The report uses the dataset's numbers.

## Left out of the report

- Encoder and generation maps (E3), electrode selection (E4), MLP then snapping (E6b), alignment of subjects (E9), generator-side correction (E10), number of neighbours and generator check (E15), pre-training on other recordings: measured, but beside the message. See `docs/experiments/`.
- E17 (another encoder with the MLP): images for 5 subjects out of 10 only, not scored.
