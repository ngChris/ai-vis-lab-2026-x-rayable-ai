# Phase II primer: XRV DenseNet `-chex` on NIH Google

## 0. What changed for you

- Your pair is now the AI-aided pair. You must keep an AI interaction record: important prompts, what you accepted, changed or rejected, and why. Lab 03 calls this use "GenAI as collaborator to steer the investigation".
- Deadline is Wed 09.12, 23:59. You submit a 10-minute recorded talk, the deck, code for both pairs and AI records for both phases.
- Course rule: agree on a common direction with the other pair, then work separately and keep your pipelines different.

## 1. Which slides matter now

| Priority | Source | What you take from it |
|---|---|---|
| Core | Lab 04, Phase II Practical | Representation projections. Distance/similarity heatmaps, because projection distorts distances; cluster in high-dim space, not on the 2D map. Neurons through their top-activating examples. Activations averaged per class/group. Layer-by-layer comparison. Local → global strategies. Explanation disagreement. |
| Core | Lecture 04 (p.44–54) + Lecture 05 | Grad-CAM / vanilla gradients plus their caveats (sanity checks). k-NN examples in latent vs. input space, prototypes and criticisms, Network Dissection. In the mushroom study, k-NN explanations were the only ones with a significant effect on users. |
| Core | Final Presentation Content PDF | Phase II questions must come from Phase I. State what internal information you used and how you extracted it. ≥ 2 techniques per pair. Disagreement between explanation techniques is welcome. Show the findings on the visualizations. |
| Core (new for you) | Lab 03, AI4VIS | The five ways to use GenAI: transform data, design collaborator, critique, steer, interpret. AI-derived data is never ground truth: check a sample. |
| Supporting | Lecture 04 (PDP/ICE, LIME, SHAP) | LIME and SHAP are candidates for a second attribution method. |
| Supporting | Lecture 03 | UMAP/t-SNE caveats, now applied to embeddings. Trajectories map onto perturbation paths. |

## 2. Three model facts that shape Phase II (checked in `models.py:341–364`)

1. The head is linear on one shared vector: `logit_j = w_j · h + b_j`, with `h = GAP(ReLU(features))`, 1024 numbers. Your finding "all outputs rise together" therefore has a concrete internal form you can test: a shared direction in h, or similar weight rows w_j.
2. Because of the GAP followed by a linear layer, CAM on the last block is an exact additive decomposition of the logit. It is faithful by construction, but only 7×7 in resolution. Grad-CAM at earlier blocks or gradient methods give finer maps but are not exact. That gives you a principled reason to compare them.
3. XRV ships extra models you can reuse: a PSPNet anatomy segmenter with 14 structures (no rib masks), and an autoencoder. CheXpert-small train is on Kaggle, so you have a reference bank of what the model was trained on.

## 3. Phase I findings → Phase II hypotheses

| Phase I finding | Phase II hypothesis | Techniques |
|---|---|---|
| Outputs rise together (r ≈ 0.95), "looks sick" | One dominant "sickness" direction in h drives every logit. False alarms are moves along it | Cosine heatmap of the w_j rows. PCA of h. Split each logit into a shared part w̄·h and a specific part (w_j − w̄)·h |
| Age read as sickness, even on healthy images | Age is linearly decodable from h, and the age direction lines up with the sickness direction | Linear probe for age, cosine between probe and w̄ (TCAV-style). k-NN: are the neighbours of healthy old images sick? |
| 0.194 mm scanner, low contrast → ~10/11 false "yes" | Low contrast moves images out of distribution in early layers, and they land in the "sick" region of h | Layer-by-layer probe or distance. Perturbation trajectories in a projection. Mahalanobis distance as an OOD score |
| Fracture 79 % false alarms; AP vs. PA differ | Fracture evidence sits on clavicles, spine, devices or markers rather than on fractures | Grad-CAM + a second attribution method (IG or occlusion), attribution mass per anatomy region, false positives vs. true negatives |
| Pneumothorax reacts opposite to the opacity group | Pneumothorax relies on different, high-frequency channels | Top channels by contribution, shown with their top-activating images |

## 4. What it actually gives you

Explanations almost never improve accuracy directly. They tell you what to fix, and some become monitors.

| Gain | How you get it here | Concrete use |
|---|---|---|
| Failure-mode detection | OOD distance in h; an "everything fires" detector | Flag 0.194-like inputs before trusting the outputs |
| Robustness | Find which concept, region or frequency drives the errors | Targeted augmentation, per-site histogram normalisation |
| Accuracy / calibration | Thresholds that shift with age or site | Per-site or per-age thresholds (only propose these; the model stays fixed) |
| Trust / debugging | Method disagreement and sanity checks | Know which explanations you may present as evidence |

## 5. How this transfers to other DL settings

- Tabular: SHAP, PDP and ICE are native; images need regions as "features", which is why anatomy aggregation matters.
- Time series: the same toolbox in 1D (1D Grad-CAM, IG, window occlusion). The baseline problem returns.
- Sequence models: attention is not explanation; layer-wise probing is the same idea as our layer-by-layer analysis.
- Contrastive / SSL: a linear probe and k-NN on frozen features are the standard SSL evaluation, i.e. our representation toolbox.

## 6. Suggested core for your pair (≥ 2 techniques, combined)

1. Technique A, representation space: h and the head weights. Shared vs. specific decomposition, plus age and scanner probes and perturbation trajectories.
2. Technique B, attribution: CAM (exact) vs. Integrated Gradients, aggregated per anatomy region for false positives vs. true negatives. Show agreement and disagreement.
3. Bridge, k-NN examples: "this healthy NIH image's nearest CheXpert neighbours are 8/10 sick".
