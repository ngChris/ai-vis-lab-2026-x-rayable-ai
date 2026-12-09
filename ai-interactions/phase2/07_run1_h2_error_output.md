# Condensed AI response: the H2 error

## What went wrong in H2

**What we wanted to know:** as patients get older, h changes. Does that change push the logits towards "yes"?

**What I did:**
1. I trained a probe that reads age from h: age ≈ d · h. The weights d are the best way to *read* age out of the 1024 channels.
2. I treated d as "the age direction". In test 2 I moved h along d and checked whether the logits changed. In test 3 I removed d from h and checked whether the false alarms stopped rising with age.

**The error:** the direction that reads age best is not the direction in which h changes with age. In the literature these are called the filter and the pattern (Haufe et al. 2014, NeuroImage).

**Why they differ, with an analogy:** say you want to estimate age from many correlated body measurements. A big body-size signal varies between people and has nothing to do with age. The best estimating formula subtracts measurements from each other to cancel that size signal and keep only the part that tells age. So the formula looks nothing like "how a person changes when they age".

In our model the big signal that has to be cancelled is exactly the shared "sick" direction from H1, plus the hospital axis. The probe therefore learned a direction that is built to be nearly perpendicular to what the head reads. Because of that:
- cos(d, w̄) = 0.01 and "+10 years changes the level by +0.000" were almost guaranteed, whether or not the model uses age;
- removing d couldn't change the false alarms either;
- you can see this in the output: after removing d, a new probe read age *better* (R² 0.50 → 0.59). The age information was still there, spread over many directions.

**What's correct:** the pattern, i.e. how much each channel changes per year on healthy images:

  a_k = cov(h_k, age) / var(age),  logit change per 10 years = 10 · W · a

Splitting 10 · w̄ · a (shared part) from the rest then tells whether the age trend runs through the "sick" direction.

**What stays valid in H2:** test 1 (age can be read from h); the table of false alarms by age (0.6 → 5.6 per healthy CheXpert image); test 4 (old healthy patients resemble training images with findings). Only the claims "the age direction is unrelated to the sick direction" and "removing it changes nothing" have to go.

## How the run-1 figures looked (shown a day later)

- **Test 2:** the "age direction" moved each output by only about 0.0004 per 10 years, essentially zero. Its cosine with the shared direction was +0.01.
- **Test 3:** the graph with one line but three colours in the legend. All three lines (before / age direction removed / 5 directions removed) lie exactly on top of each other, because removing the direction changed nothing.

That was the bug: a readout learns to cancel everything else in h, so its direction is almost unrelated to what the final layer uses. "0" and "no change" came out automatically. Run 2 uses the age pattern, meaning how h actually changes per year of age.
