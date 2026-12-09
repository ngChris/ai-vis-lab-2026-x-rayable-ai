# AI Interaction 011 — H2: is "logits rise with age" obvious?

**The logits rise with age, but isn't that obvious from Phase I? Does H2 explain why? And why does the H1 slide not use the PCA?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #3 critique (on our request)

# 1. Prompt

For H1: why did you choose these visuals and not the PCA? Wasn't H1 about the information sitting on one axis?

For H2: yes, the logits correlate with age, but isn't that obvious? Was that really what we wanted to test? It doesn't say why, or does it?

# 2. AI Response

1. **H1:** H1 makes two claims: one direction moves all 11 outputs, and false alarms happen along it. The PCA answers the first claim (83 %), but Phase I already showed the co-firing (r ≈ 0.95), so on its own it repeats Phase I. The PCA of h (22 %) measures how images differ overall, not what moves the outputs, and is easy to misread. Test 5 is the new answer from inside the model.
2. **H2, what is new:** the correlation itself is Phase I. The new part is inside the model: getting older moves h almost the same way as getting sick (cosine 0.95, chance at most 0.87), and that push is 97 % the same for all outputs.
3. **H2, honest limit:** the "5.0 → 0.8" removal is bookkeeping. It follows directly from the 97 % and is not separate proof. Any "sick-looking" direction is about 97 % shared.
4. **What H2 does not answer:** which image features carry age (bones, aorta, lung volume, posture); view (AP / PA) is not controlled, and old patients are more often X-rayed lying down; and a model error cannot be told apart from real but unlabelled changes in old patients.
5. Slide changes: 83 % chart small on the H1 slide, full PCA on a backup slide. H2 reworded: "Inside the model, older looks like sicker", "the push is the same for all 11 outputs", "Open: which image features carry age; view not controlled". Suggested next step: repeat H2 on PA images only and compare CAM for old vs. young patients.

[Complete AI Response](./11_fu_h2_obvious_output.md)

# 3. What we did

**Decision:** Accepted; slides reworded.

Our question exposed that the AI's own H2 slide from entry 010 oversold the removal test ("that explains almost all their extra false alarms"). The AI agreed that it is bookkeeping. It stated this limit only after we pushed.

We kept the removal chart as a backup slide with that caveat, and added the open points to the H2 slide. The PCA moved to a backup slide, and the 83 % chart stayed as a small inset on H1.

We did not run the suggested PA-only and CAM follow-up.

Our next question, "is the 97 % maybe just the head again?", led to a new test (entry 012).
