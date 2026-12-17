# E10. Matching the generated image, not only the input vector

**Question.** Can the input given to the generator be corrected so that the CLIP embedding of the *generated image* gets closer to the target, and do the images improve? Does a learned version generalise to Alljoined?

**Why.** E6's MLP makes predictions very discriminative in CLIP space (2-way 0.928 on THINGS-EEG2 test), but the images reach only 0.724 with DINOv2. The vectors are unlike real image embeddings (cosine with their own image 0.245), and the generator does not reproduce such inputs: CLIP(G(v)) ≠ v. Part of the gap may be closed on the generator side. MaskInversion inverts a model iteratively toward a known target; here the true image is unknown at test time, but the refined EEG embedding can serve as the target.

**Method.** `invert.py`. CLIP is the IP-Adapter image encoder, as for the targets; same starting noise for every image.
- (a) Test-time loop: target t = MLP output (never the true image). v₀ = t; v_{k+1} = v_k + η (t − CLIP(G(v_k))), norm kept at |t|; η ∈ {0.25, 0.5, 1}, k ≤ 4. At each step we record how close the generated image's embedding gets to t and to the true embedding.
- (b) Learned correction g: an emulator S of v → CLIP(G(v)) (residual MLP) is fitted on real generations of 1,500 training pairs (EEG prediction, MLP output, true embedding: 4,500 images). Then g (residual MLP, starting at identity) learns m → g(m) with the loss on S(g(m)) vs the true embedding y (MSE + contrastive), plus a trust term λ‖g(m) − m‖² (λ ∈ {0.1, 1}) to stay where S is reliable. Round 2: g's outputs are generated and added to S's data, S and g are fitted again. g needs no target at test time.
- Training pairs: validation predictions of the 10 THINGS-EEG2 encoders, without the 330 held-out validation images of subject 0.
- Choice without test images: every variant is generated on those 330 images and scored with DINOv2; the best (or E6 alone) is kept.
- Test: THINGS-EEG2, 10 subjects, against E6. Alljoined, seeds 0–2, starting from E8's output (fine-tuned MLP), against E8: g is applied unchanged (generalisation), the loop needs no training.


**Results** (`e10`, 52 min).

*(a) Test-time loop* (330 validation images of subject 0; CLIP embedding of the generated image vs the target t and vs the true embedding; DINOv2 2-way of the images):

| η | Step | cos(CLIP(G(v)), t) | cos(CLIP(G(v)), true) | CLIP 2-way vs true | DINOv2 2-way |
|---|---|---|---|---|---|
| – | 0 (E6 alone) | **0.385** | **0.321** | **0.748** | **0.682** |
| 0.25 | 1 / 2 / 4 | 0.350 / 0.258 / 0.082 | 0.290 / 0.238 / 0.170 | 0.729 / 0.654 / 0.523 | 0.672 / 0.574 / 0.520 |
| 0.5 | 1 / 2 / 4 | 0.261 / 0.103 / 0.039 | 0.236 / 0.173 / 0.148 | 0.645 / 0.521 / 0.476 | 0.607 / 0.516 / 0.507 |
| 1 | 1 / 2 / 4 | 0.130 / 0.045 / 0.039 | 0.180 / 0.151 / 0.146 | 0.576 / 0.485 / 0.479 | 0.533 / 0.482 / 0.515 |

The loop moves away from the target at every step, faster with a larger step, and the images fall to chance. Adding the error t − CLIP(G(v)) to the input assumes that the generator responds to a change of its input by the same change of its output. It does not: the generated image's embedding is only at cosine 0.385 from the MLP output it was made from, and the added error pushes the input further from real image embeddings, where the generator ignores it even more.

*(b) Learned correction g through an emulator of the generator.* The emulator predicts CLIP(G(v)) much better than assuming G reproduces its input (held-out generations: cosine 0.737 round 1, 0.757 round 2, vs 0.546 / 0.495 for v itself). Through the emulator, g looks very good (emulated 2-way 0.83 → 0.94). On real images it changes nothing:

| Validation (330 images) | DINOv2 2-way |
|---|---|
| none | 0.658 |
| E6 MLP | 0.682 |
| g round 1, λ = 0.1 / 1 | 0.676 / 0.670 |
| g round 2, λ = 0.1 / 1 | 0.682 / **0.683** (chosen) |

| Test | E6 (THINGS) / E8 (Alljoined) | E10 g |
|---|---|---|
| THINGS-EEG2, 10 subjects | **0.724 ± 0.020** | 0.715 ± 0.033 (better in 3/10, p = 0.13) |
| Top-1 / top-5 | 7.8 % / 21.3 % | 7.2 % / 20.6 % |
| Alljoined, 3 seeds (g unchanged) | **0.676 ± 0.012** | 0.657 ± 0.031 |

**Conclusion.** Neither correction on the generator side helps. The loop diverges: the generator is not locally like the identity, so a gradient-free inversion cannot work; a real inversion would need gradients through SDXL, out of reach on a 16 GB GPU. The learned correction improves the emulated images but not the real ones: g exploits what the emulator gets wrong (a known failure of optimising through a learned model), and the second round, which shows S its own outputs, only removes the harm. The gap between CLIP-space (0.93) and image (0.72) discrimination is therefore not closed by changing the generator's input this way. Measured along the way: for E6's vectors, the generated image keeps only part of the input (cosine 0.385 with it), which is where the lost discrimination goes.

Setup and scores: [README](README.md).
