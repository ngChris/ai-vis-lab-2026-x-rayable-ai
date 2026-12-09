# AI Interaction 003 — Splitting H5 into H5.1 and H5.2, and the AI's re-review

**Can we also test the "opacity group" by splitting H5 into H5.1 (an edge channel group and an opacity channel group) and H5.2 (Pneumothorax relies on edge channels)?**

**Date:** 2 Dec 2026 · **AI role (Lab 03):** #3 critique, #4 steer the investigation

# 1. Prompt

The PDF of our Phase I presentation is in Downloads; it shows what we focused on in the end. Our colleague had this idea (originally in German):

"I'd like to see whether the hypotheses or tests for H1 or H5 can be extended to also test the 'opacity group'. Maybe H5 could become H5.1, 'The model has a fine-edge channel and an opacity channel that contribute to different disease clusters', tested by checking whether the non-fine-edge channels correlate with each other for the diseases of the opacity cluster; and H5.2, 'Pneumothorax relies on fine-edge channels'."

What do you think?

After the first answer we noticed the effort setting was on medium and asked:

Please review it again at high effort and give us the answer again.

Then: Write it into the doc and clean up where needed. Mark what you changed, ideally as a Word file with a comment at every change, so we can comment and jump between the points.

# 2. AI Response

1. **First answer (medium effort):** good idea; remove the shared H1 direction before looking for clusters; label channels by measurement. It proposed "zero out the edge channels" as the causal test, and claimed that both Phase I analyses found blur raises Fracture false alarms.
2. **Second answer (high effort, after checking our Phase I slides, the Phase I notebook and the model code):** same verdict, but three points of the first answer were wrong:
   - only one of the two Phase I analyses showed the blur direction for Fracture;
   - zeroing channels adds nothing: the head is linear, so it gives the same number as the logit-share test. The real causal test is **activation patching** (perturb the image, restore one channel group, see how much of the change disappears);
   - the opacity group is not clean: Consolidation and Effusion behave like Pneumothorax under sharpening, so they are boundary cases.
3. It reframed "fine edge vs. opacity" as **high vs. low spatial frequency**, and proposed to fix each output's predicted group in a table before running anything.
4. New tests: correlation of the logits after removing the shared part; a channel "origin profile" read from the code (`torch.cat` order, no data needed); channel labels from blur and high-pass filters; logit share per channel group.
5. Pitfalls to plan around: real co-occurrence (so also test on healthy images), circular reasoning (define groups with blur, test with sharpening and contrast), and scaling weights by each channel's spread.
6. Scope: H1 → H5.1 → H5.2 as the backbone of our talk; shrink H3 (NIH scanner) to a side note, because the agreed Phase II data is CheXpert.
7. The AI wrote the changes directly into the doc (not as suggestions) and made a Word file with 29 comments, one at each change.

[Complete AI Response](./03_hyp_h5_split_output.md)

# 3. What we did

**Decision:** Accepted. The idea came from us, the refinement from the AI.

H5 became H5.1 and H5.2 in the doc and in the notebook. The predicted group of each output was written into the notebook config (`GROUP_PRED`) before the Kaggle run, as the doc requires.

The first answer sounded confident but had three errors: a wrong claim about our own Phase I evidence, a "causal" test that adds nothing, and a grouping that was too clean. We only caught them because we asked for a second, slower review. From then on we kept the effort setting on high.

The Word file with comments let us review the AI's direct edits to the doc point by point.

Outcome: H5.1 was only partly supported (the data showed three groups, not two), and the H5.2 mechanism was not supported (entries 006 and 010).
