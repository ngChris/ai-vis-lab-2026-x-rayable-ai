# Condensed AI response: is it again the head?

## First answer

**Mostly no, going by the model weights alone.** I computed this on your Mac:
- Each of the 1024 channels on its own pushes the 11 outputs mostly *differently*. Typically only 6 % of a channel's push is shared, and only 4 % of channels push all 11 outputs the same way.
- A random change of the channels gives only about 14 % shared.

So the head doesn't make everything look "shared". The 97 % comes from the way age moves many channels together.

**But this check isn't the fair one yet.** It treats every channel as if it varied equally in real images, and your Phase II doc warns against weights-only analyses for exactly that reason. Real images may mostly move h in directions the head turns into one shared rise: H1 found that the 11 outputs move 83 % together.

The fair test needs the images, so it needs a new Kaggle run:
1. Compare age's 97 % with random age-shuffled versions.
2. List which channels carry the age rise.

## The new cell (H2 test 2b)

It uses only variables your running notebook already has; paste it right after H2 test 2. I test-ran it here on fake data with the real head weights. Those fake numbers mean nothing, so wait for your Kaggle output.

Core logic (full cell in `shared/H2_test2b_cell.py`):

```python
# Null 1 · shuffled ages: the same recipe on ages that carry no information.
# Null 2 · random pairs of healthy images: how shared is an ordinary image-to-image change in h?
# Null 3 · weights only: random directions, each channel scaled by its spread in the bank.
# Channels: c_k = 10 · w̄_k · a_k = what channel k adds to the shared rise per +10 years.
for sn, m in AGE_M.items():
    Hm, age = INT[sn]["H"][m], SETS[sn][0].age.to_numpy(float)[m]
    a = AGE_PAT[sn]; obs = shared_frac(a)
    i1, i2 = rng_b.integers(0, len(Hm), (2, 3000)); keep = i1 != i2
    NULLS[sn] = {
        "shuffled ages": [shared_frac(age_pattern(Hm, rng_b.permutation(age))) for _ in range(300)],
        "random pairs of healthy images": [shared_frac(d) for d in Hm[i1[keep]] - Hm[i2[keep]]],
        "weights only (random, scaled by SD)": [shared_frac(SD * g) for g in rng_b.standard_normal((2000, W.shape[1]))],
    }
    c = 10 * wbar * a        # per-channel contribution to the shared age rise
```

## What it tests

**Left plot: is it just the head?**
- Black line: age's shared share (97 % in run 2).
- Green curve: how shared an ordinary difference between two healthy images is. This is the fair comparison.
- Grey curve: shuffled ages. Pink curve: model weights only.
- How to read it:
  - Black line far right of green: age is more "shared" than normal image changes, so it's not just the head.
  - Green also near 90 % or higher: everything comes out shared in this model, so the 97 % tells us little about age.

**Right plot: which channels carry the age rise?**
- Bars: the 30 channels that add most to the shared rise.
- Blue bars: channels with negative weight that drop with age, so "normal" evidence goes missing (the same mechanism as H1).
- Orange bars: channels with positive weight that rise with age, so more "sick" evidence.
- A handful of channels: one specific feature, worth looking at. Hundreds: spread across the whole picture.
