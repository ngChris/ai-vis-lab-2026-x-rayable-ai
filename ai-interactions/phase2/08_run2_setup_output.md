# Condensed AI response: run 2 and the drain tags

## What your colleague means

**The message in English:** "For the H5.2 results currently in the notebook, the drains aren't tagged yet, right? I could quickly fill in `phase2_drain_tagging_template.csv`; could you run the test again? Or are you OK with using tests 2 and 3 as a weaker substitute until the meeting, to save time?"

**Background:** H5.2 has a competing explanation. The model might detect chest drains, which are inserted *because* there is a pneumothorax, rather than the pneumothorax itself. That is a known shortcut in pneumothorax models. Test 4 checks this, but it needs a person to mark for each of 60 images whether a drain is visible. In run 1 test 4 only printed "no drain_tags.csv found".

**The description of tests 2 and 3 is only partly right:**
- **Test 3** is close: where the Pneumothorax CAM sits, with vs. without a drain. But it uses CheXpert's "Support Devices" label, not drains. That label covers every device (ECG leads, lines, pacemakers, tubes), and only 15 of 117 images had no device. That's why it's the "lower-grade" version. The result was the same either way: 10 % vs. 9 % of the evidence at the lung edge, 21 % at the apex in both.
- **Test 2** isn't CAM images. It shows the image patches that most strongly activate the Pneumothorax "edge" channels. It says little about drains, especially since test 1 showed those channels carry only 8 % of the Pneumothorax signal.
- The "CAM images" mentioned are probably the **test 4 tagging sheets**. Those are broken in run 1: they show only the heatmap, with no X-ray underneath (a plotting bug). Nobody can tag from them.

**My recommendation:** tagging is worth it, because it answers the question tests 2–3 can't: does the model detect a pneumothorax mainly when a drain is in the image? Run 2 now reports exactly that (detection rate with vs. without a drain), plus the CAM comparison.

**Order of steps on Kaggle:**
1. Run the new small notebook `shared/02b_drain_tagging_sheets.ipynb`. It gives a PDF of the 60 images as plain X-rays, with no CAM and no score so the model can't bias the tagger, and an empty `drain_tags.csv`.
2. Tag yes / no per image (blank = unsure). Upload the file as a Kaggle dataset.
3. Run the main notebook with that dataset as an input. Test 4 finds it automatically.

If the tags aren't ready in time, run 2 still works: test 4 says "no tags" and makes new, correct sheets.

## Run 2 is ready

It has only run locally on the 100-image sample, not on Kaggle yet. Every cell ran there, after I fixed one crash in H2 test 3 (an age group that was empty in the small sample).

**Fixes to run-1 errors:**
- **H2 (age):** now uses the direction h actually moves with age, not the probe's weights. The age effect on each output is split into a shared and an output-specific part.
- **H1 test 3:** the "crossing" number is now calculated fairly: the other part is held at its typical value in true negatives. Run 1's number was inflated. New: whether the shared part can tell true positives from false alarms.
- **H4 (Fracture):** Integrated Gradients is gone, since it failed the sanity check. It's replaced by occlusion (cover each of the 49 cells and measure the drop in score), with two different fills. The deletion curve no longer uses blur.
- **H5.1 channel labels:** the low-pass blur is stronger (σ 10 instead of 4); the run-1 labels are shown for comparison.
- **H5.2 test 4:** tagging sheets fixed; tags read leniently (`;` separators, ja/nein); reports detection with vs. without a drain.

**New checks (cheap):**
- **H1 test 5:** do false alarms come from more "sick" evidence or from missing "normal" evidence? This follows up run 1's surprise that a shorter h goes with more "yes".
- **H5.1 test 1b:** the three groups seen on CheXpert in run 1 are tested on NIH, a hospital the model never saw.
- **H3 test 5:** is the 0.194 mm shift the same as flattening the image, and does it point towards "findings"?
