# AI Interaction 001 — Phase II primer: from Phase I findings to hypotheses

**Which Phase I findings can we test inside the model, and with which techniques?**

**Date:** 27 Nov 2026 · **AI role (Lab 03):** #4 steer the investigation

# 1. Prompt

We have arrived in Phase II, and our pair is now the AI-aided pair. Please read our project documents and the Phase I notebook (it may be the base for Phase II). We have worked through the lecture and lab material ourselves; now we want to discuss with you which techniques are relevant for Phase II.

Tell us which topics, techniques and tools from the course are now relevant for Phase II and which methods we will use. How does this relate to other deep-learning topics, such as time series, tabular data, sequence models and contrastive / self-supervised learning?

We want to know how and when to use each method, and what it buys us (accuracy, robustness, failure-mode detection, …).

# 2. AI Response

1. The AI mapped the course techniques to our project: Lab 04 (projections, similarity heatmaps, top-activating examples, layer comparison, explanation disagreement), Lectures 04–05 (Grad-CAM with sanity checks, k-NN examples, Network Dissection), Lab 03 (AI4VIS) and the final-presentation guide.
2. The AI found three model facts in the library code that decide which techniques are cheap or exact for us:
   - all 11 outputs read one 1024-number vector h through one linear layer;
   - so the class activation map (CAM) of the last block is an exact split of each logit;
   - the library ships an anatomy segmenter, and the CheXpert training set can serve as a reference bank for nearest neighbours.
3. The AI turned each Phase I finding into one Phase II hypothesis with techniques:
   - outputs rise together → one shared "looks sick" direction (weight cosine, PCA, shared vs. specific part of each logit);
   - age read as sickness → linear probe for age, concept direction, k-NN;
   - the low-contrast 0.194 mm scanner → layer-by-layer comparison, perturbation paths, out-of-distribution distance;
   - Fracture false alarms → CAM plus a second attribution method, summed per anatomy region;
   - Pneumothorax reacts opposite to the opacity outputs → its own edge channels, shown by top-activating patches.
4. The AI said explanations rarely raise accuracy directly. They point to fixes (targeted augmentation, per-site thresholds, out-of-distribution flags).
5. The AI suggested a core of representation analysis plus attribution, with k-NN examples as the bridge.

[Complete AI Response](./01_hyp_primer_output.md)

# 3. What we did

**Decision:** Accepted as the starting point.

The mapping "Phase I finding → Phase II hypothesis" became the backbone of our Phase II (H1–H5). It kept every Phase II question tied to a Phase I observation, which the final-presentation guide asks for.

The three model facts were checked against `torchxrayvision/models.py` in the same session. They shaped the notebook later: exact CAM, and an exact split of the linear head.

The comparison with time series, tabular data and SSL was background for us. We did not use it in the analysis.

As a next step we asked the AI for a working document, so we could go through each hypothesis and technique in detail (entry 002).
