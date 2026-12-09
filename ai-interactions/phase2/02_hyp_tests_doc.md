# AI Interaction 002 — Hypotheses × techniques: tests and falsification criteria

**What exactly does each hypothesis claim, how do we test it, and what result would prove it wrong?**

**Date:** 27 Nov 2026 · **AI role (Lab 03):** #2 design collaborator, #4 steer the investigation

# 1. Prompt

Please draft a document in which we explore the hypotheses from point 3 of your primer and connect them to the tools from point 4. These techniques are new to us, so we want to go through them step by step: strengths, weaknesses, expressiveness, and how each one fits our use case.

Later, after reading the draft, we left `#` comments in the doc and asked:

Please read our `#` comments in the doc and answer them. Also make a PDF or Markdown copy we can send to our colleague.

Our comments asked:
- (Grad-CAM) Explain "hook after the ReLU" in more detail. Is the logit here the last layer before the classifier?
- (Anatomy segmenter) So this gives numbers for where the model's evidence lies, combined with the segmentation?
- (Which hypotheses to keep) We keep all of them.
- (Reference bank: full CheXpert train set or a ~20k sample?) "Yes."
- (IG reference image: blurred copy or mean image?) Explain what you mean.

# 2. AI Response

1. The AI drafted the working doc "Phase II: Hypotheses × Techniques":
   - model internals;
   - H1–H5, each with claim, Phase I evidence, a table of tests with "if true / if false" columns, caveats, expressiveness and a template sentence for the slide;
   - Toolboxes A–E (representation, attribution, examples, units, validation), every technique judged by strength, weakness, expressiveness and fit;
   - a hypothesis × technique matrix and a discussion log.
2. Grad-CAM: the logit is the classifier's output, not the layer before it. Hooked after the ReLU, Grad-CAM equals CAM, and its cells add up to the logit. Hooked before the ReLU (the library default), they don't. The AI also warned that the library's in-place ReLU can silently mix the two.
3. Anatomy aggregation: for each structure, the share of positive evidence inside it. Say "evidence", not "attention". No rib masks; masks overlap, so count each pixel once.
4. IG reference image: a black or flat image is risky, because Phase I showed that flat images already look "sick" to this model. Recommendation: a blurred copy as the main baseline, the mean image as a check.
5. Scope warning: five hypotheses don't fit a 10-minute talk at full depth. Priority H1 → H3 → H4 → H2 → H5.
6. The AI flagged that "yes" is ambiguous for an either/or question. It read it as the ~20k patient-level sample and asked us to confirm.

[Complete AI Response](./02_hyp_tests_doc_output.md)

# 3. What we did

**Decision:** Accepted, with our own scope decision.

The doc became our working doc. The notebook later used its section names and test numbers. The "if true / if false" columns were the most useful part: they fixed what counts as support before we ran anything.

We kept all five hypotheses and set H4 and H5 from "Maybe" to "Pick", against the AI's scope warning. The warning was partly right: for the slides we later had to cut scope (H3 folded into H1, and the slide draft we built with the AI covers only H1–H3; entry 010).

We accepted the technical defaults: CAM computed after the ReLU, a ~20k patient-level reference bank, and a blurred copy as the IG baseline. The IG choice did not hold up: IG failed its sanity check in run 1 and was dropped (entry 006).

The AI flagged our ambiguous "yes" instead of silently guessing. That was useful.
