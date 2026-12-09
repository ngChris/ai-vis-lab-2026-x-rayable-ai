# Condensed AI response: the working doc and the answers to our comments

## The doc (structure)

"This is our working doc: each Phase I finding becomes a testable Phase II hypothesis, and each hypothesis gets the techniques that can answer it."

How we judge every technique:

| Criterion | Question we ask |
|---|---|
| Strength | What does it do better than the alternatives? |
| Weakness | Where does it mislead, break or cost too much? |
| Expressiveness | What kind of sentence can it support: where (a region), which (an image group), what (a concept), or why (a cause)? Local or global? |
| Fit | Does it work on our model, data and Kaggle T4, and does it answer one of our hypotheses? |

Course rule to keep in mind: "here are some saliency maps" is the wrong result; "the model relies on X for error group Y, consistently" is the right one.

Example of one hypothesis section (H1):

- **Claim.** Most of what moves the 11 logits is one direction in h. False alarms happen when an image moves along that shared direction, not because of finding-specific evidence.
- **Phase I evidence.** Each score follows the average of the other 10 (r ≈ 0.95 for Lung Opacity, Edema, Effusion).

| # | Test | Technique | If H1 is true | If H1 is false |
|---|---|---|---|---|
| 1 | Cosine similarity of the 11 weight rows, clustered heatmap | Weight analysis | A large block of high similarity across the opacity outputs | Rows mostly unrelated |
| 2 | PCA of h; correlate PC1 with the overall level | Projection | PC1 carries a large share; high r | The level is spread over many components |
| 3 | Shared part (w̄·h) vs. specific part ((w_j − w̄)·h), coloured by TP/FP/FN/TN | Head decomposition | False alarms sit apart from true negatives along the shared axis | … along the specific axis |
| 4 | Length of h vs. the overall level, and along the contrast sweep | Activation statistics | A longer h goes with more "yes" | No relation |

- **Caveats.** Some co-firing is correct (Edema, Effusion and Cardiomegaly do occur together). w̄ is one choice; the first singular vector is another; a finding must hold for both.

The same structure was written for H2 (age), H3 (0.194 mm scanner), H4 (Fracture evidence) and H5 (Pneumothorax channels), followed by Toolboxes A–E and a matrix:

"My proposal: two techniques that answer four of the five hypotheses. Representation analysis (head decomposition, probes, k-NN) covers H1–H3. Attribution with anatomy aggregation (CAM vs. IG) covers H4."

Rules written into the doc: "a pattern we see in 2D must also hold in 1024 dimensions before it goes on a slide", and "a technique with a failed check is shown at most as a 'failed design', with the reason".

## Answers to the comments

**Grad-CAM, before or after the ReLU.** Close, but one correction: the logit is not the layer before the classifier. It is the classifier's output, one raw score per finding, before sigmoid and `op_norm`.

- Hooked after the ReLU: the logit is linear in the activations, so the Grad-CAM weights are exactly the head weights, and Grad-CAM equals CAM.
- Hooked before the ReLU (what libraries hook by default): channels that fire in only a few cells get down-weighted, and negative activations enter the map even though the model never sees them. The cells no longer add up to the logit.
- Why we care: after the ReLU the map is an exact split of the logit, so "62 % of the Fracture logit sits in cells over the shoulder" is a valid sentence.
- Gotcha: the ReLU is in-place in TorchXRayVision. A hook on `norm5` can store post-ReLU values while the gradient is pre-ReLU, a silent mix. Compute CAM directly: `A = F.relu(model.features(x))`, then multiply by the head weights.

**Anatomy segmenter.** Yes. Resize the map and the 14 masks to one grid; for each structure compute the share of positive evidence inside it; compare groups (false alarms vs. true positives, AP vs. PA) with statistics instead of eyeballing heatmaps. Caveats: say "evidence", not "attention"; no rib masks; masks overlap; a CAM cell is about 32 px wide.

**Keep all.** Noted. H4 and H5 set to Pick. "Scope warning: five hypotheses do not fit a 10-minute talk at full depth. My priority order is H1 → H3 → H4 → H2 → H5."

**Reference bank, "#yes".** "Yes" is ambiguous for an either/or. I read it as yes to the patient-level sample of about 20,000 images, which is my recommendation. Change it if you meant the full set. 20,000 is plenty for a 1024 × 1024 covariance, k-NN over it is instant, and sampling by patient keeps a patient's other images out of the neighbour lists.

**IG reference image.** IG always explains the difference from a reference image. Options:
- Black or flat image: risky for us. H3 shows flat, low-contrast images look "sick" to this model, so IG would explain the difference from a sick-looking image.
- Blurred copy of the same image: keeps anatomy and brightness, removes fine detail; suits Fracture lines and the pleural edge. Blind spot: coarse evidence survives the blur.
- Mean image: shows what differs from a typical healthy chest, but anatomy doesn't line up.

Recommendation: blurred copy as main baseline, mean image as a second; first check that each baseline scores below the threshold.
