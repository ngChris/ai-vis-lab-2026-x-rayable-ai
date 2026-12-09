# AI Interaction 013 — H2 test 2b results: null test and channel breakdown

**What does the null test say about the "97 % shared" age push, and which channels carry the age rise?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #5 interpret

# 1. Prompt

We ran the new cell and downloaded the notebook. What does it show?

# 2. AI Response

1. **Shared share of the push on the 11 logits (CheXpert):** weights only 31 %; two random healthy images 73 % (median); age 97 %. Age beats 96 % of the random pairs, which is only borderline. On NIH, age (85 %) is not special at all.
2. So "97 % shared" is mostly how this model works (H1), not proof about age. The AI said its earlier weights-only reading was too strong, and that our suspicion held.
3. **New finding:** 89 % of the age rise comes from channels with negative weights ("normal" evidence) that get weaker with age. Per output that is +0.34 of the +0.35 rise per 10 years; "sick" evidence adds only +0.003.
4. The rise is concentrated: half of it sits in 23 of the 1024 channels, and 22 of the top 30 channels are the same in NIH and CheXpert.
5. This is the same mechanism as in H1 (flat images, the 0.194 mm scanner): the model says "sick" when normal evidence goes missing.
6. Suggested next step: show what these 23 channels react to (top-activating patches), for old vs. young patients.

[Complete AI Response](./13_fu_h2_test2b_analysis_output.md)

![H2 test 2b, CheXpert: the age push (black line, 97 %) against three nulls (left); the 30 channels that add most to the shared age rise, blue = less "normal" evidence (right)](./13_h2_t2b_null_and_channels.png)

# 3. What we did

**Decision:** Accepted; it changed our reading of H2.

We no longer treat "97 % shared" as evidence about age; our notes record it as a general property of the model (H1). The new result gives H2 a better message, "with age, the model loses normal evidence", and links H2 to H1.

This is the clearest case in Phase II of the AI being overconfident. From the head weights alone it first said the 97 % came from age, not from the head. The null test showed that two random healthy images are already 73 % shared. What caught it: our question ("perhaps it is the head again"), the AI's own caveat that the weights-only check was not fair, and an explicit null test on real images.

The suggested top-patch follow-up for the 23 channels was not run in this session.
