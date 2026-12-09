# AI Interaction 004 — Building the Phase II notebook

**How do we turn the doc's tests into one notebook that runs on Kaggle?**

**Date:** 3 Dec 2026 · **AI role (Lab 03):** #2 design and implement

# 1. Prompt

Can you build the notebook that tests this document? Take the first part (data loading, model loading, the metrics we look at) from the Phase I notebook and add the Phase II cells. Mark the section where Phase II starts, and refer to the document's sections for easier navigation.

The plan: we upload it to Kaggle, run it, and then we discuss the results and further experiments.

# 2. AI Response

1. The AI built `02_phase2_hypotheses.ipynb`: Part A from Phase I, a "PHASE II STARTS HERE" banner, then sections B0–B7 named after the doc's hypotheses and test numbers. Each section repeats the doc's "if true / if false" table.
2. B0 does one pass per image and saves h, the logits, the CAM and the block outputs. A check confirms they reproduce the Phase I scores exactly. It also builds the 20k reference bank and the contrast sweep.
3. It ran the whole notebook locally on the ~100-image sample to catch crashes, and fixed what it found:
   - the heart disappeared from the anatomy masks, because the segmenter's lung masks include the area behind the heart; the priority order was changed;
   - patching shares exploded when a perturbation barely moved a logit; those are now hidden;
   - almost-dead channels made the edge / density scores explode; their spread now has a floor.
4. It warned in advance: locally, the IG maps of the trained and of a randomised model already correlated at 0.74, so IG might fail its sanity check; the segmenter needs a visual check; drain tagging is manual work.
5. It said the local numbers are meaningless, because the sample is tiny.

[Complete AI Response](./04_nb_build_output.md)

# 3. What we did

**Decision:** Accepted; we ran it on Kaggle.

We used the notebook as delivered. The links to the doc made it easy to read every result against its prediction.

The local test run caught real bugs before we spent Kaggle time. But it only shows that cells run. It could not catch problems that only appear at full data scale (entry 005), or design errors inside the tests (entries 006 and 007).

The early IG warning was right: IG failed its sanity check on Kaggle (entry 006).
