# Condensed AI response: H1 test 1

## First answer (before reading the doc)

"You're right: test 1 only measures how similar the rows are. Writing 'a block across the opacity outputs' as the expectation was sloppy, because it mixes in H5.1's question about groups. For H1 the clean criterion is: most pairs clearly positive, so the rows share a common part. I've fixed that wording in the run-2 notebook."

On the two matrices: left = raw weights; right = each weight × how much its channel varies over the 20k training images. "A weight only matters as much as its channel actually varies between images." The right one is the meaningful one.

## Second answer (after reading the doc)

You were right: "sloppy" was the wrong word. The doc gives a clear reason, and I've put its wording back in the run-2 notebook.

### Why test 1 is about the opacity outputs

H1's "Phase I evidence" line in the doc says: "Each score follows the average of the other 10 (r ≈ 0.95 for Lung Opacity, Edema, Effusion)." The H5.1 section adds that Pneumothorax is the least correlated output (0.45–0.71 with the others) and Fracture the second least.

The prediction for test 1: if the Phase I co-movement is built into the head, the weight rows of the outputs that moved together most should point the same way, and Pneumothorax and Fracture should sit outside that block.

Run 1 matches:

| | all pairs | inside Lung Opacity / Edema / Effusion | Pneumothorax with the rest | Fracture with the rest |
|---|---|---|---|---|
| raw | 0.18 | **0.31** | 0.02 | 0.12 |
| scaled | 0.42 | **0.51** | 0.35 | 0.38 |

In the scaled panel the block is even wider: Lung Opacity, Atelectasis, Pneumonia, Consolidation, Effusion and Lung Lesion, with cosines of 0.49–0.79.

My mistake was in the notebook: run 1 printed a number for the H5.1 "low" group instead of this comparison. The run-2 notebook now prints the table above.

### How test 1 differs from the Phase I correlation matrix

Phase I correlated the scores over images. Test 1 uses only the weights. The two are linked exactly by Σ, which says how the 1024 channels of h vary across images:

corr(z_i, z_j) = w_iᵀ Σ w_j / √(w_iᵀ Σ w_i · w_jᵀ Σ w_j)

| Σ | gives | Pneumothorax–Lung Opacity | Lung Opacity–Atelectasis |
|---|---|---|---|
| identity (every channel equal) | test 1, left panel | −0.08 | 0.59 |
| only each channel's spread | test 1, right panel | 0.27 | 0.79 |
| full: spreads and channels moving together | correlation of the logits = the Phase I idea | 0.84 | 0.98 |

**Why this matters:** the Phase I matrix can't say why outputs move together. There are three possible reasons:
1. The head reads h the same way.
2. Images push many channels up at once (h ≥ 0).
3. The findings really do occur together.

Test 1 isolates reason 1. Run 1 shows the head explains part of it (all positive, mean 0.42). The big jump to 0.84–0.98 comes from channels moving together, which is reason 2. That's why tests 2 and 4 look at h on real images.

## Correction: does test 1 use images?

My earlier "no images" answer was wrong for the right matrix.
- Left matrix: no images. Only the head's weights, which are fixed after training.
- Right matrix: images are used once. For each of the 1024 channels, we measure how much it varies over the 20,000 bank images (one number per channel, SD_k). Then every weight is multiplied by its channel's spread, and the cosine is taken again.

Right cell (i, j) = how strongly outputs i and j would rise and fall together if every channel varied on its own, each by its real amount SD_k. It does not show channels moving together; that only enters the real output correlation.
