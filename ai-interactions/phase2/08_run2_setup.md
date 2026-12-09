# AI Interaction 008 — Run 2: fixes and drain tagging

**What has to change for run 2, and how do we get usable drain tags for H5.2?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #2 design and implement

# 1. Prompt

Please fix run 2. Our colleague also asked us (originally in German):

"For the H5.2 results currently in the notebook, the drains are not tagged yet, right? I could quickly fill in `phase2_drain_tagging_template.csv`; could you run the test again? Or is it OK to use tests 2 and 3 as a lower-grade substitute until the meeting? Those were the CAM images and the comparison of whether the anatomical focus region differs when drains are in the image."

What does our colleague mean?

# 2. AI Response

1. Background: H5.2 has a competing explanation. The model might detect chest drains, which are placed *because* of a pneumothorax, instead of the pneumothorax itself (a known shortcut). Test 4 checks this, but a person has to tag 60 images.
2. The colleague's description was only partly right:
   - test 3 does compare CAM regions, but with CheXpert's "support devices" label as a proxy. That label covers every device, and only 15 of 117 images had none, so it is weak;
   - test 2 shows the patches that most activate the "edge" channels, not CAM images;
   - the "CAM images" were the run-1 tagging sheets, and those were broken: a plotting bug showed only the heatmap, without the X-ray underneath. Nobody could tag from them.
3. The AI built a small notebook, `02b_drain_tagging_sheets.ipynb`. It shows the 60 images as plain X-rays, **without CAM and without the model's score**, so the tagger is not influenced by the model.
4. Run-2 changes, listed in a table at the top of the notebook:
   - H1 test 3: the "crossing" number is centred; new AUROC true positives vs. false alarms;
   - **new H1 test 5:** do false alarms come from more "sick" evidence or from less "normal" evidence?
   - new H5.1 test 1b: the three blocks from run 1 are tested on NIH;
   - H5.1 test 3: low-pass blur σ 4 → 10;
   - H4: Integrated Gradients replaced by occlusion with two fills; the deletion curve no longer uses blur;
   - H2: the age pattern instead of the readout weights (entry 007);
   - new H3 test 5: is the 0.194 mm shift the same as flattening?
5. Local test on the sample: one crash fixed (an age group that was empty in the small sample).

[Complete AI Response](./08_run2_setup_output.md)

# 3. What we did

**Decision:** Accepted.

We ran run 2 on Kaggle. The drain tags were not ready in time, so H5.2 test 4 still had no tags in run 2 (entry 010), and tests 2–3 stayed the weaker stand-in.

Hiding the CAM and the score from the tagger was the AI's idea. We agreed: human labels that test the model should not be shaped by the model.

The broken tagging sheets were a bug in a delivered figure. The AI's local test had passed, because the code ran; the problem only showed when a person tried to use the sheets.
