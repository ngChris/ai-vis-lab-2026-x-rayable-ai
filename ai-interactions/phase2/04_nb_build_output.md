# Condensed AI response: the Phase II notebook

The Phase II notebook is ready: `shared/02_phase2_hypotheses.ipynb`. It runs end to end on the local sample with no errors. The local numbers are meaningless (12–100 images), so ignore them; I only used the run to catch crashes and bad figures.

## Layout

The title cell has a table linking each notebook section to its doc section.

| Section | Contents |
|---|---|
| Part A (from Phase I) | Setup, config, NIH + CheXpert held-out data, model, baseline metrics with patient-level confidence intervals, shared helpers |
| ▶ PHASE II STARTS HERE | Marked with a clear banner |
| B0 · doc §1 + Toolbox A | One pass per image saves h, logits, CAM and block outputs. A check confirms they reproduce the Phase I scores exactly (max deviation 7e-8). Also the reference bank (≈ 20k training-split PA images) and the contrast sweep of the 0.194 scanner |
| B1 · H1 tests 1–4 | Weight cosine, PCA, shared vs. specific part of each logit (both definitions of the shared direction), length of h |
| B2 · H5.1 tests 1–4 | Residual correlation (all / healthy only / label correlation, exact permutation test), origin profile, edge/density channel labels, evidence shares |
| B3 · H5.2 tests 1–4 | Activation patching against random channel sets, top patches, CAM over anatomy with vs. without support devices, drain-tagging sheets |
| B4 · H4 tests 1–5 | Fracture CAM by region (FP/TP/TN, AP/PA), Integrated Gradients, CAM vs. IG agreement, deletion curve, randomised-weights check |
| B5 · H2 tests 1–4 | Age probe, overlap with the shared direction, removing the age direction, nearest training images (old vs. young) |
| B6 · H3 tests 1–4 | Layer-by-layer separation, map of the training images, sweep paths, out-of-distribution distance |
| B7 | One draft "sentence for the slide" per hypothesis, also saved as `phase2_summary.csv` |

Every section repeats the doc's "if true / if false" table, so results can be read against it directly. The predicted groups are fixed in the config (`GROUP_PRED`) before the run, as the doc requires.

## Fixes from the local test runs

- **Heart in the anatomy masks:** the segmenter's lung masks include the area behind the heart (20–67 % of the heart mask). With the original priority order the heart vanished, so heart/mediastinum now comes before the lungs.
- **Patching shares:** when a perturbation barely moves a logit, its share is hidden (shown as "–") instead of being plotted as nonsense like ±20.
- **Dead channels:** channels that barely vary in the bank get a floor under their spread, so the edge/density scores no longer explode.

## To run on Kaggle

1. Add the datasets `nih-chest-xrays/data` and `ashery/chexpert`.
2. Internet: On, Accelerator: GPU T4.
3. Run all. Expect roughly 45–75 min, most of it reading images.
4. Download `figures.zip`, `phase2_summary.csv` and the `phase2_internals_*.npz` files (h, logits and CAM for every image, so follow-ups can run without the model).

## Things to check in the results

- **Segmenter check figure (B3):** look at it before trusting any anatomy shares. It was trained on another hospital and has no rib masks.
- **IG randomised-weights check (B4):** locally the IG maps of the trained and the randomised model correlated at 0.74. If Kaggle shows the same, IG with a blurred baseline mostly shows image detail, and H4 should rely on CAM plus the deletion curve.
- **Drain tagging (H5.2 test 4):** this is manual. The notebook produces contact sheets and a CSV template.
