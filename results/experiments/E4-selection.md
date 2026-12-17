# E4. From maps to preprocessing: electrode and window selection

**Question.** Does a selection learned from the maps on THINGS-EEG2 improve decoding, on THINGS-EEG2 and on Alljoined (another headset, few images)?

**Method.** Selection rules fixed before the generation maps were computed (`PROJECT.md`, Plan): keep the regions holding 80 % of the positive normalised drop, and the windows above 10 % of the largest window drop (≥ 0.5 s). Electrodes restricted to the 59 names both headsets share. Conditions: (a) generation maps: 17 posterior electrodes, 0.1–0.6 s; (b) encoder maps: the same 17 + 6 temporal, 0.1–0.8 s; (c) NeuroCLIP's 17 electrodes, 0–1 s; (d) 17 random electrodes, 0.1–0.6 s, 3 draws; (e) all electrodes, 0–1 s; (f) all electrodes, 0.1–0.6 s. Alljoined: 3 seeds, CLIP and DINOv2 targets. THINGS-EEG2: subjects 0–2 to choose, then subjects 3–9 held out for (a), (c), (f) and one random draw (d).

**Results** (test top-5, %):

| Condition | Alljoined CLIP, trial | Alljoined CLIP, avg | Alljoined DINOv2, trial | Alljoined DINOv2, avg | THINGS 0–2, trial | THINGS 0–2, avg |
|---|---|---|---|---|---|---|
| (a) generation map | 4.61 ± 0.07 | 6.88 ± 0.62 | 5.21 ± 0.28 | 8.07 ± 0.69 | 14.62 ± 4.61 | 36.2 |
| (b) encoder map | 5.19 ± 0.06 | 8.07 ± 0.11 | 5.90 ± 0.12 | 9.55 ± 0.53 | 14.11 ± 4.43 | 37.7 |
| (c) NeuroCLIP 17 | 5.05 ± 0.08 | 7.14 ± 0.33 | 6.09 ± 0.23 | 10.20 ± 0.85 | 13.42 ± 4.60 | 39.7 |
| (d) random 17 | 4.38 ± 0.20 | 6.16 ± 0.55 | 5.02 ± 0.21 | 7.68 ± 0.49 | 11.18 ± 2.41 | 28.7 |
| (f) all electrodes, 0.1–0.6 s | 4.89 ± 0.19 | 7.49 ± 0.49 | 5.96 ± 0.11 | 9.24 ± 0.91 | **15.33 ± 4.27** | 38.8 |
| (e) all electrodes | **5.47 ± 0.08** | **9.55 ± 0.20** | **7.07 ± 0.29** | **12.96 ± 0.68** | 13.66 ± 4.08 | **41.7** |

**Held-out THINGS-EEG2 subjects 3–9** (test top-5, %, mean ± SD over 7 subjects; difference with (e), subjects better than (e), Wilcoxon p):

| Condition | Trial | vs (e) | Averaged | vs (e) |
|---|---|---|---|---|
| (a) generation map | 14.06 ± 2.88 | +0.63, 6/7, p = 0.047 | 36.14 ± 5.52 | −6.07, 1/7, p = 0.031 |
| (c) NeuroCLIP 17 | 13.89 ± 2.89 | +0.46, 6/7, p = 0.047 | 40.00 ± 7.08 | −2.21, 2/7, p = 0.17 |
| (f) window only | **14.51 ± 3.55** | +1.08, 5/7, p = 0.078 | 36.57 ± 8.38 | −5.64, 0/7, p = 0.016 |
| (d) random 17 | 10.04 ± 2.16 | −3.39, 0/7, p = 0.016 | 28.64 ± 5.60 | −13.57, 0/7, p = 0.016 |
| (e) all electrodes | 13.43 ± 2.62 | – | **42.21 ± 5.77** | – |

The pattern of subjects 0–2 replicates on new subjects. On single trials, the map selection (a) is slightly better than all electrodes (+0.6 points, 6 of 7 subjects); the gain comes mostly from the window, since (f) alone gives +1.1. On averaged trials, every selection is worse. Tests are uncorrected (4 conditions × 2 levels).

Images on Alljoined (DINOv2 2-way, seed 0, averaged): (a) 0.594, (b) 0.634, (c) 0.622, (d) 0.591–0.601, (e) 0.622 [0.577, 0.663]; ceiling 0.999. No difference is measurable.

![Alljoined, all electrodes: seen | generated](figures/E4-grid.jpg)

**Conclusion.** The maps find informative electrodes: map-based sets always beat random sets of the same size. But removing electrodes does not help on Alljoined, on any score. On THINGS-EEG2, (a) helps single trials (+0.6 points on 7 held-out subjects, p = 0.047) and hurts averaged decoding (−6 points). Most of the single-trial gain comes from the 0.1–0.6 s window, not from dropping electrodes (f: +1.1 points). Removed electrodes carry little information alone, but averaging recovers it. The 0.1–0.6 s window helps single trials on THINGS-EEG2 and hurts on Alljoined (f: 4.89 vs 5.47 %). THINGS-EEG2 shows a new image every 200 ms, so late EEG mixes the next images. A hard selection is the wrong way to use the maps.

Setup and scores: [README](README.md).
