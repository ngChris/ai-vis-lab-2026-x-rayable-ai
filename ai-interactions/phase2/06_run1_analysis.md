# AI Interaction 006 — Run 1: reading the results

**What do the run-1 results say about each hypothesis?**

**Date:** 5 Dec 2026 · **AI role (Lab 03):** #5 interpret, #3 critique (of its own notebook)

# 1. Prompt

The finished notebook (run 1) is in Downloads. Everything ran. Look through it and tell us what you think.

Follow-up: Give us one short statement per hypothesis and per test: what it tests and what it shows.

# 2. AI Response

1. Verdicts per hypothesis:
   - **H1 strongly supported:** 83 % of the logit variance lies on one direction; the shared part alone separates false alarms from true negatives (AUROC 0.77–1.00, both definitions of "shared").
   - **H3 supported, but a special case of H1:** healthy 0.194 mm images have 78 % sick nearest training images (other scanners 38 %); contrast ×2 brings them from 10.1 to 1.8 "yes". Out-of-distribution distance flags them, but predicts "everything fires" poorly (AUROC 0.64). The direction of the shift matters, not the distance.
   - **H5.1 partly supported:** the predicted grouping is significant but weak (p = 0.039); the data suggest three blocks instead of two (cardiac / lung tissue and fluid / focal).
   - **H5.2:** the behaviour is confirmed, the mechanism is not (only 8–10 % of the change runs through the "edge" channels).
   - **H2:** age can be read from h (R² 0.50), but tests 2–3 are invalid (entry 007).
2. **A surprise in H1 test 4:** the sign was the opposite of the doc's prediction. A *shorter* h goes with more "yes" (r −0.59 NIH, −0.71 CheXpert). The AI proposed a new reading: the model says "sick" when it fails to find normal features, not because it finds disease. It can be tested from the saved internals.
3. The AI listed errors in its own notebook: H2 used the wrong age direction; IG fails its sanity check (ρ 0.76 with a randomised model, ≈ 0 with CAM), so drop IG; the deletion curve is confounded, because blurring a cell raises Fracture by itself; the "crossing" statistic in H1 test 3 was not centred and is not robust; the low-pass filter for the channel labels was too weak.
4. **H4:** the first summary said "answer: version (b), looks sick". In the per-test table the AI corrected this: the CAM evidence is peaked, which by the doc's own table points away from (b).
5. Next experiments: fix H2, test "missing normal evidence", confirm the three groups on NIH, use a stronger low-pass, hand-tag the drains.

[Complete AI Response](./06_run1_analysis_output.md)

![H3 test 3: contrast paths of the 0.194 mm images and of other scanners in a PCA map of the training images (left), and how many outputs say yes (right)](./06_run1_h3_contrast_paths.png)

# 3. What we did

**Decision:** Partly accepted; we asked for a second run (entry 008).

We accepted the verdicts for H1 and H3, and the step to treat H3 as a case of H1. That answered an open question in our doc. The contrast paths above later became our H3 backup slide.

We treated the three-group result for H5.1 as exploratory, because it was found after looking at the data. Run 2 tests it again on NIH.

We accepted every error the AI reported and built run 2 to fix them. These errors were only found when the AI read its own results, not when it wrote the code: the local test had only checked that the cells run.

The H4 verdict changed within one answer. A first headline can be stronger than the evidence, so we read the per-test lines, not only the summary.

The "missing normal evidence" idea became H1 test 5 in run 2, our most important new finding (entry 010).
