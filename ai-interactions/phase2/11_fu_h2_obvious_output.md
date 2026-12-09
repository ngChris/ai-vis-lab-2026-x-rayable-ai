# Condensed AI response: is H2 obvious, and why not the PCA for H1?

## H1: why test 5 and not the PCA

You're right that H1 is about "one axis". H1 makes two claims:
1. One direction moves all 11 outputs.
2. False alarms happen along that direction.

- **The PCA answers claim 1:** 83 % of the outputs' variation lies on one direction. But Phase I already showed this co-firing (slide 18, r ≈ 0.95), so on its own it repeats Phase I.
- **The PCA of h (22 %)** measures how images differ in h overall, not what moves the outputs, so it's easy to misread.
- **Test 5** is the new answer from inside the model: what that shared axis is made of (missing "normal" evidence).

What changed in the deck: the 83 % chart is now small on the H1 slide; the full PCA (h vs. logits) has its own backup slide.

## H2: isn't it obvious? Does it say why?

**The correlation itself is not new;** it's Phase I (slide 17). H2 was meant to ask *how*. What it adds:
- Inside the model, getting older moves h almost the same way as getting sick (cosine 0.95; shuffled ages reach at most 0.87). That's the actual "read as sickness" evidence.
- That push is 97 % the same for all outputs. Age raises everything; it doesn't make the model see particular findings.

**Honest limit:** the "5.0 → 0.8" removal is bookkeeping, not separate proof. It follows directly from the 97 %. In fact, any "sick-looking" direction is about 97 % shared.

**What it does not say:**
- **Which image features carry age:** bones, aorta, lung volume, posture. Not tested.
- **View isn't controlled:** old patients are more often X-rayed lying down (AP), and Phase I linked AP to more false alarms.
- **Error vs. real findings:** we can't separate a model error from real but unlabelled changes in old patients.

I reworded the H2 slide:
- "Inside the model, older looks like sicker"
- "That push is the same for all 11 outputs"
- "Open: which image features carry age; view (AP / PA) not controlled"

The bookkeeping caveat is in the speaker notes.

If you want H2 to answer the *why*, the cheapest next step is a short rerun: repeat H2 on PA images only (controls for view), and compare where the CAM evidence sits for old vs. young healthy patients.

## Follow-up: what "shared part removed" means

Each output's age slope = shared part (the same for all 11 outputs, +0.35 per 10 years on CheXpert) + specific part (−0.15 for Pneumothorax to +0.09 for Atelectasis). "Removing" a part means: new logit = old logit − (age − average age) × that part, then count the false alarms again. This happens only on the logits; the image and the network aren't changed. Since 97 % of the slope is shared, removing the shared part necessarily removes most of the linear age trend: it shows which part of the head carries the effect, not why.
