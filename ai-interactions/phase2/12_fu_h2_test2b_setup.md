# AI Interaction 012 — H2 test 2b setup: is the "97 % shared" age push just the head?

**Is the 97 % shared age push a property of age, or would almost any change look shared because of the head?**

**Date:** 6 Dec 2026 · **AI role (Lab 03):** #3 critique, #2 design and implement

# 1. Prompt

Can we run the same shared / specific test for the 1024 channels as well? Perhaps it is the head again.

After the first answer: Yes, add it; we can run it again. Or give us the new cell as text, the Kaggle notebook is still active.

# 2. AI Response

1. **A weights-only check, computed locally from the model weights:** one channel on its own pushes the 11 outputs mostly differently (median 6 % shared; only 4 % of channels push all 11 outputs the same way). Random directions in h give about 14 % shared.
2. The AI concluded: "the head doesn't make everything look shared; the 97 % comes from the way age moves many channels together."
3. In the same answer it added a caveat: this check is not the fair one yet. It ignores how real images move h (our doc's own rule against weights-only analyses), and H1 showed that the outputs move 83 % together on real images. The fair test needs the images.
4. It wrote a new cell, **H2 test 2b**, with three null comparisons for the shared share: shuffled ages; **random pairs of healthy images** (the fair comparison); and weights only, scaled by each channel's spread. Plus a channel breakdown: what each channel adds to the shared age rise, coloured by whether it is "normal" evidence that drops or "sick" evidence that rises.
5. It wrote down how to read the result before we had it: age far right of the random-pairs curve → not just the head; random pairs also near 90 % → everything is shared in this model, and the 97 % tells us little about age.
6. It test-ran the cell on fake data with the real head weights, fixed two bugs found there (counts printed as "3.0", a sign error in its fake test data) and a legend overlap, and added the cell to the notebook and as `shared/H2_test2b_cell.py`.

[Complete AI Response](./12_fu_h2_test2b_setup_output.md)

# 3. What we did

**Decision:** Accepted; we ran the cell in the still-active Kaggle session.

The AI first gave a clear answer from the weights alone and only then the caveat. The clear answer went into our README notes as "the head alone does not force shared". The caveat turned out to be the important part: the null test showed that the weights-only reading was too strong (entry 013).

Pasting the cell into the running session meant no full rerun was needed.

Writing down how to read each outcome before seeing the number was good practice: it fixed what would count as "just the head".
