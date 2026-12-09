# Condensed AI response: colleague's H5 idea

## First answer (medium effort)

Short version: it's a good idea, and it fits your presentation better than our current H5. Two changes would make it testable.

1. **Take out the shared "looks sick" direction before looking for clusters.** Every output follows the overall level (r ≈ 0.95), so any raw correlation between opacity diseases will look high. That would "confirm" H5.1 even if it were false.
2. **Define "fine-edge channel" and "opacity channel" by measurement, not by name.** Label each channel by how its activation changes under our existing perturbations (blur vs. contrast).

Tests: (1) correlation of the 11 logits after removing the shared direction; (2) second singular vector of the head weights; (3) label channels by perturbation; (4) share of each output's logit from each channel group; **(5) zero out the edge channels in h: Pneumothorax drops, opacity outputs barely change. Test 5 is the causal one.**

"A built-in falsification check: Fracture. Both pairs found that blur raises Fracture false alarms."

## Second answer (high effort, after checking slides 14, 18, 23, 25, 31, the Phase I notebook and the model code)

My verdict is the same: it's a good idea and it should become the core of our Phase II. But the re-check changed several details, and three points from my first answer were wrong or weak.

### What I got wrong or too loosely the first time

1. **"Both pairs found that blur raises Fracture false alarms."** Only one Phase I analysis showed the direction (slide 25: blur and lower resolution strongly increase Fracture false alarms). The other only noted that Fracture is not robust to blur, with no direction.
2. **My causal test (zero the edge channels in h) was useless.** The head is linear, so zeroing a channel group just subtracts its contribution. That gives exactly the same number as the logit-share test. The real causal test is activation patching.
3. **I treated "opacity group" vs. "local group" as clean.** It isn't. Consolidation and Effusion behave like Pneumothorax under sharpening (+76 and +45 false-alarm points). They are boundary cases.

### What the Phase I evidence says

| Output | Less contrast / blur | Sharpen | Group |
|---|---|---|---|
| Edema, Atelectasis, Lung Opacity, Cardiomegaly, Enlarged CM | False alarms rise (+30 to +69 points) | – | Low-frequency ("haze") |
| Pneumothorax | Misses rise (+64 at ×0.4) | False alarms rise (+45) | High-frequency (edges) |
| Consolidation, Effusion | Fewer false alarms under blur | False alarms rise (+76, +45) | Boundary case |
| Fracture | False alarms rise under blur | ? | Predicted low-frequency |
| Lung Lesion, Pneumonia | Unclear | ? | Open |

- Slide 14 mixes both directions: "less robust to blur" puts Pneumothorax next to Edema, but they move in opposite directions. The sign separates the groups.
- "Fine edge vs. opacity" is really high vs. low spatial frequency. Blur makes lungs look hazier; the opacity outputs read haze as disease; Pneumothorax needs the sharp pleural line.

### Suggested wording

- **H5.1:** Beyond the shared "looks sick" direction (H1), the outputs split into a low-frequency group and a high-frequency group that draw on different channels of h. We name each output's group before running anything.
- **H5.2:** Pneumothorax gets most of its logit from the high-frequency channels. That is why it misses under flattening and blur, and fires under sharpening. The chest-drain alternative stays in.

### Tests

| # | Test | Supports H5.1 if | Cost |
|---|---|---|---|
| 1 | Correlation of the 11 logits after removing the shared direction | Block structure that matches the table | Low |
| 2 | Origin profile of each output's weights (no data) | Pneumothorax weights sit in different origin layers | Very low |
| 3 | Label every channel by its signed change under low-pass vs. high-pass filtering, on training-bank images | Two groups of channels appear | Medium |
| 4 | Share of each output's logit from each channel group (exact, linear head) | Opacity outputs mostly density, Pneumothorax mostly edge | Low |
| 5 | Activation patching: sharpen or flatten a held-out image, restore the edge channels of h to their clean values, measure how much of the Pneumothorax change disappears | Most of it disappears | Medium |

Test 2 is a free structural fact from the code: DenseNet joins channels with `torch.cat([x, new_features])`, so channels 0–511 pass through from block 3 and 512–1023 come from the 16 block-4 layers. Caution: "earlier" is not automatically "fine edge".

### Three pitfalls

- **Real co-occurrence:** Edema, Effusion and Atelectasis genuinely occur together. Run test 1 on healthy images too, and compare with the label co-occurrence.
- **Circular reasoning in test 5:** define the groups with blur on the reference images, then test with sharpening and contrast on held-out images.
- **Scale in weight-only analyses:** multiply each weight by its channel's spread; otherwise almost-dead channels dominate.

### Scope

H1 → H5.1 → H5.2 is our own contribution to the agreed "disease clusters" topic and should be the backbone of our talk. H4 plugs in through Fracture's group. H2 stays small. H3 shrinks to a side note, because the agreed data is CheXpert.

## After writing it into the doc

These are direct edits, not suggestions; the doc's version history has the previous state. The Word file has 29 comments, each attached to a changed paragraph. Needs your answer: the predicted-group table (the boundary cases need agreeing before anything runs).
