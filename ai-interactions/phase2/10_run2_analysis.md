# AI Interaction 010 — Run 2: reading the results

**What do the run-2 results show, and what should go on the slides?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #5 interpret

# 1. Prompt

The new notebook (run 2) is downloaded. Can you look through it and rework what we have to put on the slides?

# 2. AI Response

1. **H1 test 5 gives a clear answer.** Each logit splits exactly into a positive part (channels with positive weights, "sick" evidence) and a negative part (negative weights, "normal" evidence). The split is exact because h is never negative. False alarms differ from true negatives mainly by **less normal evidence**: median 83 % of the gap, at least 74 % for every output.
2. Flattening an image switches normal evidence off (−5.3 → −2.1), while sick evidence barely moves (+1.7 → +1.9). The 0.194 mm scanner is the extreme case: its sick evidence is even 0.5 lower than that of other scanners, but its normal evidence is 3.1 lower. So H3 folds into H1.
3. **H2:** as patients get older, h moves the way sick training images differ from healthy ones (cosine 0.95; shuffled ages reach at most 0.87). 97 % of the age push is the same for all outputs. False-alarm gap 75+ vs. < 40 on CheXpert: 5.0 before, 0.8 without the shared part, 5.2 without the specific part. The AI advised not to quote the cosine with the shared weight direction (0.64), because chance already gives 0.61.
4. **A flaw in its own notebook:** the null baseline of the new H3 test 5 is broken. The random groups still contain 0.194 images in unequal numbers, so the random difference points the same way as the real one. Those cosines cannot be judged; the AI kept them off the slides.
5. H4 and H5, first read from the notebook summary only: H5.2 not supported (17 % of the Pneumothorax change runs through edge channels, inside the random range of −0.04 to 0.56); H4 false alarms put 79 % of their CAM evidence outside the bones, like true positives (76 %); occlusion agrees with CAM on only 26–36 % of images. The drain tags were not available for this run.

[Complete AI Response](./10_run2_analysis_output.md)

![H1 test 5: where the false-alarm gap comes from, per output (left), and how flattening changes the positive and negative parts (right)](./10_run2_h1_t5_missing_normal_evidence.png)

# 3. What we did

**Decision:** Accepted for H1–H3. H4 and H5 were not reviewed further with the AI.

H1 test 5 became the main H1 result: false alarms come from missing "normal" evidence, not from extra "sick" evidence. It also answered the run-1 surprise (a shorter h goes with more "yes"). This idea came from the AI, when it read an unexpected sign in run 1 (entry 006).

We folded H3 into the H1 slide as the extreme case, and kept the H3 figures as backup slides.

We accepted that the H3 test 5 comparison cannot be judged. We did not rerun it; it stayed off the slides.

The H2 slide draft at this point still presented the "5.0 → 0.8" removal as the main evidence. We questioned that in the next step (entry 011).
