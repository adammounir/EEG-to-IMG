# E3. Explainability maps: what in the EEG drives the prediction and the image

**Question.** Which electrodes and which moments carry the information used (a) by the encoder and (b) by the generated image? Do they differ?

**Why.** Maps of the encoder alone are common. Nobody has measured what drives the generated image.

**Method.** Occlusion (`occlusion.py`). One mask at a time: one of 9 scalp regions (grouped from 10-10 names) or one 100 ms window. In every test trial, the masked part is replaced by the same part of a trial of another image. The signal keeps its statistics but loses what is specific to the image. Predictions are averaged per image. Two scores per image: CLIP 2-way of the prediction (encoder map) and DINOv2 2-way of the generated image (generation map). The map is the drop from the unmasked EEG. To compare the two maps on one scale, we use the normalised drop: drop / (unmasked 2-way − 0.5), the share of the above-chance information that the mask removes. Robustness: a second model seed (subject 0), zero filling instead of swapping, single-electrode masks (encoder).

**Results** (10 subjects; normalised drop, mean ± sd; Wilcoxon signed-rank tests over subjects, not corrected for the 19 masks).

![Encoder and generation maps](figures/E3-maps.png)

| Mask | Encoder (CLIP) | Generation (DINOv2) | Generation − encoder | p (difference) | p (generation drop > 0) |
|---|---|---|---|---|---|
| parieto-occipital | 0.80 ± 0.09 | 0.86 ± 0.10 | +0.06 ± 0.08 | 0.064 | **0.001** |
| occipital | 0.85 ± 0.09 | 0.79 ± 0.17 | −0.05 ± 0.13 | 0.275 | **0.001** |
| parietal | 0.77 ± 0.09 | 0.78 ± 0.22 | +0.01 ± 0.16 | 1.000 | **0.001** |
| temporal | 0.37 ± 0.11 | 0.39 ± 0.28 | +0.02 ± 0.23 | 0.695 | **0.005** |
| centro-parietal | 0.20 ± 0.09 | 0.12 ± 0.20 | −0.09 ± 0.17 | 0.105 | 0.042 |
| central | 0.09 ± 0.05 | 0.03 ± 0.13 | −0.05 ± 0.11 | 0.375 | 0.216 |
| fronto-central | 0.04 ± 0.03 | −0.09 ± 0.22 | −0.13 ± 0.21 | 0.131 | 0.784 |
| frontal | 0.04 ± 0.03 | −0.04 ± 0.13 | −0.08 ± 0.11 | 0.084 | 0.812 |
| prefrontal | 0.02 ± 0.01 | −0.02 ± 0.08 | −0.04 ± 0.08 | 0.193 | 0.784 |
| 0–100 ms | 0.02 ± 0.01 | −0.01 ± 0.12 | −0.03 ± 0.12 | 0.625 | 0.652 |
| 100–200 ms | 0.28 ± 0.13 | 0.19 ± 0.30 | −0.10 ± 0.26 | 0.625 | 0.032 |
| 200–300 ms | 0.31 ± 0.13 | 0.16 ± 0.29 | −0.14 ± 0.24 | 0.105 | 0.042 |
| 300–400 ms | 0.20 ± 0.09 | 0.18 ± 0.30 | −0.02 ± 0.25 | 1.000 | 0.032 |
| 400–500 ms | 0.12 ± 0.06 | 0.08 ± 0.25 | −0.04 ± 0.23 | 0.846 | 0.097 |
| 500–600 ms | 0.09 ± 0.05 | −0.00 ± 0.09 | −0.09 ± 0.08 | 0.010 | 0.652 |
| 600–1000 ms | ≤ 0.07 | ≤ 0.01 | – | – | – |

Per subject, the generation drop interval excludes 0 in 10/10 subjects for parieto-occipital, 9/10 for parietal and occipital, 7/10 for temporal. Unmasked DINOv2 2-way: 0.589–0.677.

![Encoder map per electrode](figures/E3-scalp.png)

Single electrodes (encoder, 10 subjects): Oz dominates, then the right parieto-occipital electrodes (PO8, P8). Swapping one electrode does not only remove information: it also injects another image's signal, so a heavily weighted electrode such as Oz is penalised twice. Read the scalp map as a ranking, not as shares of information.

Robustness (subject 0): a second model seed gives the same three posterior regions on top. Zero filling gives the same order as swapping. The unmasked image score changes with the seed (0.589 vs 0.634).

**Conclusion.** The generated image depends on the same EEG as the retrieval: parieto-occipital, occipital, parietal and temporal electrodes, 100–400 ms after onset. This matches the visual cortex and the ventral stream. The two maps do not differ significantly after correction for 19 masks. The only uncorrected difference is 500–600 ms (p = 0.010): late signal helps retrieval slightly but not the images. The generation map is about three times noisier than the encoder map (sd of the normalised drops): one-step generation turns small embedding changes into different images. So the maps alone do not show that the generator "listens" to other parts of the signal. What limits the images is how much information reaches the vector, not which part of the signal it comes from.
