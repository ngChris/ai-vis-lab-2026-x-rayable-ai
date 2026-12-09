# AI Interaction 007 — Run 1: what went wrong in H2

**What exactly went wrong in H2 tests 2–3 of run 1?**

**Date:** 5 Dec 2026 (figure shown again on 6 Dec) · **AI role (Lab 03):** #3 critique (of its own design)

# 1. Prompt

What was wrong with H2? What exactly was the error?

Follow-up a day later: How did the H2 figure look before the bug was fixed? Can you show us?

# 2. AI Response

1. The notebook used the age probe's **readout weights** (the "filter") as "the age direction". But the direction that reads age best is not the direction in which h actually changes with age (the "pattern"; Haufe et al. 2014).
2. Analogy: to estimate age from many correlated body measurements, the best formula subtracts measurements from each other to cancel overall body size. So the formula looks nothing like "how a person changes with age".
3. In our model, the signal the probe has to cancel is exactly the shared "sick" direction of H1, plus the hospital axis. So the readout direction is built to be almost perpendicular to what the head reads. A cosine of 0.01 and "removing it changes nothing" were therefore built in. A sign of this: after the removal, a new probe read age even better (R² 0.50 → 0.59).
4. The correct quantity is the pattern a = cov(h, age) / var(age). The age slope of each logit is then W·a, which splits into a shared part w̄·a and a specific part.
5. Still valid from run 1: test 1 (age can be read from h), the table of false alarms by age (0.6 → 5.6 per healthy CheXpert image), and test 4 (old healthy patients resemble training images with findings).

[Complete AI Response](./07_run1_h2_error_output.md)

![Run 1, H2 test 3: the three lines lie exactly on top of each other, because removing the readout direction changed nothing](./07_run1_h2_lines_on_top.png)

# 3. What we did

**Decision:** Accepted; fixed in run 2.

The run-1 figure looked like a clean negative result: "age is stored, but not used". It was an artifact of the method. The notebook's draft slide sentence for H2 said the same. Without the AI's re-check of its own results, it could have gone on a slide as "H2 rejected".

There was a sign we could have spotted ourselves: the figure shows one line, but the legend lists three.

Run 2 uses the pattern and splits each output's age slope into shared and specific parts (entries 008 and 010).
