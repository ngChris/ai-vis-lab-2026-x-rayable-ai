# Condensed AI response: H2 test 2b results

The new cell (H2 test 2b) ran without errors. In short: you were partly right, and the run also found something better than the 97 %.

## 1 · Is the 97 % "shared" just the head? (left plot)

| What we compare | Shared share (CheXpert) |
|---|---|
| Weights only, random | 31 % |
| **Two random healthy images compared** | **73 %** (typical) |
| Age | 97 % |

- The head alone doesn't make everything shared (31 %). But almost any real difference between two images comes out mostly shared (73 %). That's how this model works, and it's what H1 already showed.
- Age, 97 %: more shared than 96 % of random image pairs. That's only just at the edge. On NIH, age (85 %) isn't special at all.
- For the slide: don't use "97 % shared" as proof about age.
- **Correction:** last time I read the weights-only number too strongly. With real images, your suspicion holds up.

Full numbers:

| | CheXpert held-out | NIH |
|---|---|---|
| Age shared share | 97 % | 85 % |
| Shuffled ages: median / 95 % | 73 % / 96 % | 68 % / 92 % |
| Random healthy pairs: median / 95 % | 73 % / 96 % | 67 % / 93 % |
| Weights only, scaled by spread: median | 31 % | 31 % |
| Channels for half / 80 % of the upward push | 23 / 67 (of 1024) | 24 / 60 |
| Upward push from less "normal" evidence | 89 % | 86 % |

## 2 · Where the age rise comes from (right plot): the new finding

- **Missing "normal" evidence:** 89 % of the age rise comes from channels the model counts as "normal" evidence (negative weights), which get weaker with age. Per output: +0.34 of the +0.35 per 10 years. Sick evidence doesn't grow at all (+0.003).
- **Concentrated:** half of the rise sits in 23 of the 1024 channels.
- **Same channels in both hospitals:** 22 of the top 30 are identical in NIH and CheXpert.
- **Same mechanism as H1:** flat images and the 0.194 mm scanner also make the model say "sick" because normal evidence goes missing, not because sick evidence appears.

## Lines for your slide

- In older healthy patients, the model loses "normal" evidence. It doesn't find extra "sick" evidence.
- 89 % of the age rise comes from "normal" channels that weaken with age. Half of it sits in 23 of 1024 channels, the same ones in both hospitals.
- Same mechanism as flat images and the 0.194 mm scanner (H1): the model says "sick" when normal evidence goes missing.
- Most changes in this model push all 11 outputs together (73 % for two random healthy images). So the shared push isn't special to age.

**Next step for the "why":** these 23 channels can be shown with their image patches (where on the X-ray each fires), comparing old and young patients. That's the "top patches" technique the doc already plans for H5.2. It would show what in the image fades with age.
