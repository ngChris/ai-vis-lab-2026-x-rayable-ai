# Condensed AI response: run 2

Run 2 finished with no errors. I went through H1–H3 and updated the slide plan. The biggest change: H1 now has a clear answer, and it explains H3 at the same time.

## Slide 1 · H1 (H3 folded in)

**Title:** "False alarms come from missing 'normal' evidence, not from extra 'sick' evidence, and all 11 outputs rise together."

**Pictures:** main: `H1_main_t5_missing_normal_evidence.png` (left: for every output, the gap between false alarms and true negatives is mostly blue, meaning less "normal" evidence; right: flattening an image shrinks the "normal" evidence, while the "sick" evidence stays flat). Small: the 83 % chart.

**Bullets:**
- The 11 outputs move as one: 83 % of their variation lies on one direction.
- Each output = evidence from channels with positive weights ("sick") minus evidence from channels with negative weights ("normal"). False alarms differ from true negatives mainly by less normal evidence: 83 % of the gap, and at least 74 % for every output.
- Flattening an image switches the normal evidence off (−5.3 → −2.1); the sick evidence barely moves (+1.7 → +1.9).
- Extreme case, the 0.194 mm NIH scanner: 10 of 11 "yes" on healthy patients. It has *less* sick evidence than other scanners (−0.5) but far less normal evidence (+3.1).

**Speaker notes:** why the split is exact: h is never negative (ReLU), so positive weights can only add and negative weights can only subtract. Why we tested it: run 1 found that a shorter h gives more "yes".

Merging H3 into H1 is now justified. The scanner shift works exactly like flattening: about +3 less normal evidence in both cases.

## Slide 2 · H2 · Age is read as sickness

**Title:** "In older healthy patients, age pushes the shared 'looks sick' part, and that explains almost all their extra false alarms."

**Bullets:**
- Age is stored in h: R² 0.50 (average error 9 years vs. 13.5 when guessing).
- As patients get older, h shifts the way sick training images differ from healthy ones (cosine 0.95; shuffled ages reach at most 0.87).
- Healthy CheXpert patients: 0.6 false alarms per image under 40 → 5.6 at 75+. Removing the shared part of the age effect shrinks the gap from 5.0 to 0.8. Removing the output-specific part changes nothing (5.2). It holds with the second definition of "shared" too (1.6).

**Speaker-note caveats:** on NIH the effect is small (gap 0.8, only 22 patients aged 75+). "Healthy" labels are text-mined, and old patients often have unlabelled changes. The removal happens in the final layer (logits), not in the image. Don't quote "cosine with the shared direction" (0.64); it's barely above chance (0.61).

## H3 as its own slide?

Not needed. Keep the contrast-paths and distance-per-layer figures as a backup slide.

## One flaw I found (my mistake)

H3 test 5's "null 95 %" baseline is broken. I shuffled the images into two random groups, but each random group still contains 0.194 images in slightly unequal numbers. So the random difference points the same way as the real one, and since a cosine ignores size, the baseline comes out as high as the real value. The cosines in that panel (0.87 with flattening, 0.75 with findings) can't be judged. Slides are not affected. Fix, if you want it: build the baseline from other-scanner images only (needs a short rerun).

## H4, H5.1, H5.2: first read from the notebook's summary

I haven't checked these figures yet:
- **H5.1:** the low-frequency group holds together weakly after removing the shared part (r 0.07 inside vs. −0.23 outside, p = 0.039). The opacity outputs take 50 % of their evidence from "density" channels; 39 % would be the share by chance.
- **H5.2: not supported.** Only 17 % of Pneumothorax's change under sharpening runs through "edge" channels, within what random channel sets give (−0.04 to 0.56). The CAM looks the same with and without devices. The drain tags weren't available for this run.
- **H4:** Fracture false alarms put 79 % of their CAM evidence outside the bones, the same as true positives (76 %). Occlusion agrees with CAM on only 26–36 % of images. CAM's top cells do matter: replacing them changes the score by −0.35, vs. +0.08 for random cells.
