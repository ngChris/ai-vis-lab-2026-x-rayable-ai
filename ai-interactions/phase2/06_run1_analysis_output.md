# Condensed AI response: run 1

I've read all the outputs and looked at the key figures. Overall the run worked. The clearest results are H1, H3 and Fracture (H4), H5.1 is partly supported, and H5.2 is not confirmed. Three parts of my notebook were flawed, which I list further down.

## Results per hypothesis

| Hypothesis | Verdict | Key numbers |
|---|---|---|
| H1 "looks sick" | Strongly supported | 83 % of the logit variance lies on one direction. The shared part alone separates false alarms from true negatives with AUROC 0.77–1.00 for every output, under both definitions of the shared direction. |
| H3 0.194 scanner | Strongly supported; really a special case of H1 | Healthy images from this scanner get 10.1 of 11 "yes" (other scanners: 1.3). Their nearest training images carry a finding in 78 % of cases (other scanners: 38 %). Doubling the contrast brings them down to 1.8 "yes" and moves them into the healthy cloud. |
| H4 Fracture | Answer: the "looks sick" version (b) | False alarms look just like true positives in every region. Fracture draws 73 % of its evidence from density channels. Sharpening cuts Fracture "yes" from 66 % to 24 %; blur raises it. |
| H5.1 two groups | Partly supported, but the data suggest three groups | Permutation p = 0.039 (healthy only: 0.024), but weak: correlation 0.07 inside the group vs. −0.23 to the rest. |
| H5.2 Pneumothorax edges | Behaviour confirmed, mechanism not | Pneumothorax is the only output that drops under flattening (45 % → 3 % "yes") and rises under sharpening (45 % → 79 %). But only about 8–10 % of that change runs through our "edge channels", less than a random channel set. |
| H2 age | Age is stored in h; tests 2–3 are invalid (my error) | Probe R² 0.50 CheXpert, 0.32 NIH. False alarms per healthy CheXpert image rise from 0.6 (< 40) to 5.6 (75+). Old healthy patients' nearest training images carry a finding in 63 % of cases, young ones in 30 %. |

## Details worth discussing

- **Three groups instead of two (H5.1):** cardiac (Cardiomegaly, Enlarged Cardiomediastinum, r = 0.79); lung tissue and fluid (Atelectasis, Consolidation, Effusion, Lung Opacity, Pneumonia); focal/sharp (Pneumothorax, Lung Lesion, Fracture). The same blocks appear on healthy images. Because we found them after looking at the data, they need confirmation on independent data.
- **The scanner result is about contrast.** The 0.194 images sit where flattened normal images land. Out-of-distribution distance alone predicts "everything fires" poorly (AUROC 0.64; 64 % of the other NIH images are also beyond the 95 % line). What matters is the direction of the shift, so this is H1 again. Shrink H3 into H1.
- **A surprise in H1 test 4.** Shorter h goes with more "yes" (r = −0.59 NIH, −0.71 CheXpert), and the flat 0.194 images have the shortest h. One possible reading: the model says "sick" when it fails to find normal features (sharp borders, clear lung markings), not because it finds disease. That would tie H1, H3 and Fracture together. It can be tested from the saved model internals.
- **Edge channels (H5.2 test 2):** their top patches show air–soft-tissue borders (heart outline, diaphragm, chest wall, apex), two respond to side markers and devices. Thin tubes don't dominate.
- **The drain test can't work with the label proxy:** 102 of 117 Pneumothorax true positives are labelled "support devices = yes". Hand tagging is needed.

## Where my notebook was wrong

1. **H2 tests 2–3 used the wrong age direction.** I removed the probe's readout direction. That direction mostly cancels noise, and the head ignores it, so "+0.000" and "removal changes nothing" are artifacts, not evidence against H2. The H2 slide sentence is wrong as written.
2. **IG fails its own sanity check.** The trained and the randomised model give IG maps that correlate at ρ = 0.76, and IG agrees with CAM at ρ ≈ 0. So we drop it. The deletion curve is also confounded: blurring a cell raises Fracture, so it needs a neutral fill.
3. **The "false alarms that cross with the shared part alone" number (74 % / 83 %) isn't robust.** The two definitions disagree (Fracture 0.64 vs. 1.00), because I didn't centre the parts. Use the AUROC of the shared part on the slide.

A fourth weakness, in design: the low-pass used for channel labelling barely changes h (edge axis ±2 vs. density axis ±8). So the edge-channel test was weak, and H5.2's mechanism isn't refuted yet.

## Correction in the per-test table (H4)

Concentration is peaked: the top 3 of 49 cells hold 57 % (false alarms) and 47 % (true positives). By the doc's table that points away from version (b); we should discuss this. The "looks sick" reading rests on the density channels, the sharpen/blur behaviour and the shared-part AUROC (0.91), not on the CAM maps.

## Suggested next experiments

1. Fix H2: use the direction h moves with age, and split each output's age trend into shared and specific parts.
2. "Missing normal evidence" test: split the shared score into positive- and negative-weight channels.
3. Confirm the three groups on NIH.
4. Redo the channel labels with a stronger low-pass.
5. Hand-tag the 60 drain images (this one is yours).
