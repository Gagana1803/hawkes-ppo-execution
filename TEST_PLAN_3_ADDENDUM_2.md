# Second addendum to the third test plan: Hawkes forecasts of limit-order fills (fixed 4 November 2026)

This file is committed to Git together with `src/signal/fill_analysis.py` and `config.toml` (new split `test3`),
before any file of the third test's fresh days (3-8 November 2026) is downloaded, processed or looked at. The
commit time is the record. `TEST_PLAN_3.md` (c62f1db) and `TEST_PLAN_3_ADDENDUM.md` (d228750) are unchanged; this
file adds a separate family of hypotheses (F1-F6).

**Disclosure.** The analysis was designed on 4 November and run on the validation days (20-22 October) and,
exploratory, on the second test's days (27 October - 2 November); the hypotheses below were chosen after seeing
both. Only the third test's days are unseen.

## What is tested
Every second, a one-lot sell at the best ask and a one-lot buy at the best bid join the back of the queue
(BTCUSDT spot, Binance clock). Fill rule as in `fill_analysis.py`: the order fills at the first hit-side market
order after which the volume at or through its price exceeds the queue ahead at placement, or after the real best
price on its side has moved away; cancellations ahead are ignored. Targets: fill within 2 s and 10 s; markout 10 s
and 60 s after a fill; post-or-cross saving (post up to 10 s, cross at 10 s if unfilled, minus crossing now).
Feature sets: base, base + Hawkes, base + placebo (Hawkes columns permuted within the day), base + decay (the
model's excitation states at its five timescales, without the fitted parameters), base + decay + Hawkes; logistic
or linear regression, and gradient-boosted trees for base vs base + Hawkes.

## Frozen now
- Code: `src/signal/fill_analysis.py` as committed (cache version 3, every 2nd second, all settings as in the
  file). No code change is needed: the fresh days are read through the `test3` split committed in `config.toml`.
- Hawkes model: `results/hawkes/binance_signal_model.json` (fitted on the training days), as frozen in the earlier plans.
- All models fitted on the 13 training days only (`--fit-sets train`), as in the validation run.
- Run on the fresh days: `python src\signal\fill_analysis.py --eval-sets test3 --tag _test3`.
- Days, data checks and exclusions as in `TEST_PLAN_3.md` (seconds with a stale book or a recording gap are dropped
  by the script, as on every earlier day).

## Decision rule
The gain is the reduction of the scoring loss (log loss for fills, squared error for markouts) per second, the two
orders of a second averaged. A gain counts as **established** only if ALL hold: the day-resampled 95% interval
excludes zero; the sign is the same on at least 5 of the 6 days (70% of the days used); the Newey-West t (as
computed by the script) exceeds 2. The Newey-West t is known to be too optimistic here (a placebo reached |t| > 10
on the second week while its day interval included zero), so it is a necessary but not a sufficient condition;
the day criteria are the binding ones. Otherwise: "no detectable difference". Models are deterministic (fixed
seeds), so there is no seed criterion.

## Hypotheses
| # | Hypothesis | Validation (3 days) | Second week, exploratory (7 days) |
|---|---|---|---|
| F1 (primary of this addendum) | Fill within 2 s: base + decay + Hawkes forecasts better than base + decay (linear): the fitted Hawkes model adds information beyond counting past orders at its own timescales | +0.31% of log loss, t 9.3, day interval > 0, 3 of 3 days | +0.38%, t 16.1, > 0, 6 of 7 |
| F2 | Fill within 2 s, gradient-boosted trees: base + Hawkes better than base | +0.21%, > 0, 3 of 3 | +0.30%, > 0, 7 of 7 |
| F3 | Fill within 10 s: base + decay + Hawkes better than base + decay (linear) | +0.09%, > 0, 3 of 3 | +0.15%, > 0, 6 of 7 |
| F4 | Fill within 2 s: base + Hawkes better than base + placebo (linear) | +0.97%, > 0, 3 of 3 | +1.11%, > 0, 7 of 7 |
| F5 | Markout 10 s after a fill: base + decay + Hawkes better than base + decay (linear); expected: no detectable difference | -0.05%, interval includes 0 | +0.00%, interval includes 0 |
| F6 | No economic value on BTC spot without fees: (a) the perfect-foresight post-or-cross saving is below 0.03 bps per order; (b) rule base + decay + Hawkes minus rule base + decay lies within +/- 0.03 bps (day interval) | (a) +0.0034; (b) -0.0000 [-0.0006, +0.0004] | (a) +0.0023; (b) +0.0001 [-0.0000, +0.0002] |

F1 is the primary hypothesis of this family; F2-F5 are also reported with a Holm correction within the family.
F6 is a stated bound, not a significance test (0.03 bps is the equivalence margin used in all earlier plans).

**Power.** On validation the F1 day interval was about [+0.0006, +0.0015] for a gain of +0.0009 (log loss), on
the second week [+0.0005, +0.0019] for +0.0011; with 6 days F1 is likely to be established if the effect is
real. F3 is the weakest (smallest gain, wider day interval).

**Expected outcome.** F1, F2, F4 supported; F3 likely; F5 no detectable difference; F6 holds.

## Not allowed after this point
No change of the fill rule, features, models, targets, days or decision rules based on any result on the fresh
days. Any further analysis on these days is labelled exploratory.
