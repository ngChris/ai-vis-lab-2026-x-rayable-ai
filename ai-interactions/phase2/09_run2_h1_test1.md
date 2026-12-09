# AI Interaction 009 — H1 test 1: why the opacity outputs, and how it differs from Phase I

**Why is H1 test 1 framed around the opacity outputs, and how is it different from the correlation matrix we made in Phase I?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #3 critique, #5 interpret

# 1. Prompt

Why is H1 test 1 about the opacity outputs? We thought we just check, with cosine similarity, which outputs of the last layer are alike. And why are there two matrices?

After the first answer:

No, that is not right. Please look in the document this notebook was built from: what was the reason to tie test 1 to the opacity outputs? And we made a correlation matrix in Phase I. How is H1 test 1 different?

# 2. AI Response

1. **First answer:** the AI called the doc's expectation ("a large block of high similarity across the opacity outputs") sloppy wording, and changed it in the run-2 notebook to "most pairs clearly positive". It had not looked at the doc.
2. **Second answer, after reading the doc:** the doc does give a reason. In Phase I, Lung Opacity, Edema and Effusion followed the overall level most closely (r ≈ 0.95), Pneumothorax and Fracture least. If that co-movement is built into the head, the weight rows of those three should point the same way. So "sloppy" was wrong. The AI restored the doc's wording and made test 1 print the matching comparison.
3. Run 1 matches the prediction: inside the three opacity outputs the cosine is 0.31 (raw) / 0.51 (scaled); Pneumothorax with the rest 0.02 / 0.35; Fracture with the rest 0.12 / 0.38.
4. How test 1 relates to the Phase I matrix: corr(z_i, z_j) = w_iᵀ Σ w_j / √(…), where Σ describes how the 1024 channels of h vary.
   - Σ = identity → left matrix (raw weights);
   - Σ = each channel's spread only → right matrix (weights × spread);
   - full Σ (spreads and channels moving together) → the real correlation of the outputs, the Phase I idea.
   - Example: Pneumothorax–Lung Opacity −0.08 → 0.27 → 0.84.
5. So the head's wiring explains part of the co-firing (mean 0.42), but the jump to 0.84–0.98 comes from channels moving together on real images. That is why tests 2 and 4 look at h.
6. The AI had also said earlier that test 1 uses no images. That was wrong for the right matrix: it uses each channel's spread over the 20k reference images. It corrected this.

[Complete AI Response](./09_run2_h1_test1_output.md)

![H1 test 1, right matrix: cosine of the head's weight rows, each weight multiplied by its channel's spread over the 20k training images](./09_h1_t1_weights_x_spread.png)

![For comparison: the real correlation of the 11 outputs on CheXpert held-out images](./09_h1_t1_real_output_correlation.png)

# 3. What we did

**Decision:** The AI's first change was rejected; the corrected version was accepted.

The AI had changed a test's expected outcome in the notebook without reading the document the test came from. We caught it because we knew the doc's reasoning. The doc's wording went back into the notebook before run 2.

We set a rule for the rest of Phase II: before answering a question about the analysis, the AI has to check the notebook code and the doc. We also started a README with every question and a one-line answer, so that terms like h, channel, bank and "scaled" stay consistent.

The Σ comparison gave us the takeaway for test 1: the 11 outputs are only partly wired alike (mean 0.42), but on real images they move together far more (0.59–0.98). So most of the co-firing comes from h, not from the wiring of the head.
