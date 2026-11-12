# Fourth test plan: is the Hawkes forecast's gain due to Hawkes timing? (fixed 12 November 2026)

This file is committed to Git, together with `src/eval/placebo_permutation.py`, the `test4` split in
`config.toml`, the one-line split additions to `evaluate.py`, `adaptive_ac.py`, `build_env_data.py`,
`risk_horizons.py` and `risk_features.py`, and `src/run_test4.ps1`, before any file of the days below is
downloaded, processed or looked at. The commit time is the record. The earlier plans (`TEST_PLAN.md` ebc1a5f,
`TEST_PLAN_2.md` c8cc263, `TEST_PLAN_3.md` c62f1db and its addenda d228750, 070f220) are complete and unchanged.
Anything on these days not listed here is reported as exploratory.

## Why this test
On the 16 evaluation days analysed so far (validation, second and third test; 2,271 episodes), the volatility-
adaptive Almgren-Chriss schedule with the Hawkes forecast has a lower objective than with the standard forecast
(lambda 0.02: -0.022 bps). The pre-registered placebo (Hawkes inputs shuffled in time, one shuffle per day) was
almost as good, so the earlier tests could not say whether the gain comes from the timing of the Hawkes inputs.
An exploratory decomposition (`forecast_decomposition.py`) and permutation test (`placebo_permutation.py`, 200
placebos) on those 16 days found that the one pre-registered placebo was unusually lucky:

- 20 placebos: placebo minus standard mean -0.0036 (sd 0.0066); real Hawkes better than 20 of 20 placebos;
  real minus the average placebo -0.0185 bps (paired t -1.51; days resampled [-0.0355, -0.0019]; 9 of 16 days).
- 200 placebos: see `results/tables/placebo_permutation_validation_test2_test3_summary.csv` (exploratory;
  numbers added to the project log, not to this plan's decision rules).

These days were all seen before this analysis was designed, so the result is exploratory. This plan tests it on
days nobody has looked at.

## Fresh days
BTCUSDT (Binance spot), every complete UTC day from **9 November to 6 December 2026** (28 days, about 4,000
episodes), recorded by the collector, downloaded and verified against the SHA-256 checksums. A day is used if the
book processing finds a usable book by the same automatic checks as every earlier day; exclusions are reported.
If the collector fails on a day, that day is dropped and reported; no day is added or replaced. If the collector
stops before 6 December, the test is run on the days recorded up to that point, and the shortfall is reported.

**Interim look (descriptive, no decision).** 9-11 November are processed and scored on 12 November so that the
thesis can report them. This look decides nothing: there is no stopping rule, nothing is changed after it, and
the decision below is made once, on all available days of the window. The interim output is kept in
`results/test4_run_log.txt`.

## Frozen now
- Code: as committed with this plan. The only change from the third test is that the scripts accept the `test4`
  split; models, rules and outputs are unchanged.
- Forecast models: `risk_horizons.py` refitted on the 13 training days only (deterministic; the same
  coefficients as every earlier test), horizons 10, 60, 300 s; schedule, calibration, order size (2 x median
  depth), permanent impact and episode construction as in `TEST_PLAN_3.md`.
- Placebos: 200 shuffles of the Hawkes inputs in time within each day, shuffle k with seed (day as integer, k),
  shuffle 0 with the seed of the earlier plans, each with its own level scaling from the training days, exactly
  as in `placebo_permutation.py`. Nothing else is shuffled.
- No fees, as in every earlier test.

## Hypotheses (all at the frozen settings; negative = Hawkes better)
| # | Hypothesis | Statistic |
|---|---|---|
| T1 (primary) | The gain of the real Hawkes forecast over the standard forecast (lambda = 0.02) is larger than the gain of forecasts built from time-shuffled Hawkes inputs | one-sided permutation p = (1 + #{placebo gain <= real gain}) / 201 |
| T2 | At lambda = 0.02, the real Hawkes forecast schedule has a lower objective than the average of the 200 placebo schedules, episode by episode | paired difference, t, intervals |
| T3 | At lambda = 0.02, the Hawkes forecast schedule has a lower objective than the standard forecast schedule (replication of `TEST_PLAN_3.md` H1) | paired difference, t, intervals |
| T4 | The same as T3 at lambda = 0.005 and at lambda = 0.05 (two tests) | as T3 |

## Decision rules
- **T1 established** if the permutation p <= 0.05 **and** the day-resampled 95% interval of T2 lies below zero.
  The permutation test is the exact randomisation test of "timing matters" on these days; the second condition
  guards against a result carried by a few episodes.
- **T2-T4 established** under the rules of the earlier plans: paired t over episodes < -2; both 95% bootstrap
  intervals (episodes and days resampled) exclude zero; the sign the same on at least 70% of the days used.
- Otherwise: "no detectable difference". T1 is the primary hypothesis; T2-T4 (four tests) are secondary and also
  reported with a Holm correction. The day-sign share is reported for T1 but is not binding for it: with an
  effect of about 0.02 bps and day-level noise of several times that, a 70% sign rule would reject a real effect
  most of the time (on the 16 earlier days the sign agreed on 9).

## Power (stated in advance)
From the 16 earlier days: the standard deviation per episode of real minus average placebo is about 0.58 bps, and
the spread of the placebo gains (mean over all episodes) is about 0.0066 bps with 2,271 episodes.
- T1 with about 4,000 episodes: the placebo spread shrinks to about 0.005, so a real effect of -0.0185 would sit
  about 3.5 spreads below the placebos; T1 is likely to be established if the effect is real.
- T2 with about 4,000 episodes: standard error about 0.009, expected t about -2.0; roughly an even chance.
- Interim look, 3 days (about 430 episodes): expected T2 t about -0.7 and T1 z about -1.2; the interim look is
  expected to be inconclusive whether or not the effect is real.
- T3: on 16 days -0.022 (t -3.26, same sign on 14 of 16 days); expected t about -4 with 4,000 episodes.
- T4: on 16 days -0.024 (t -2.63) at lambda 0.005 and -0.014 (t -2.55) at 0.05; expected t about -3.4 each.

## Expected outcome
T1 supported; T2 uncertain; T3 and T4 supported. The economic size
is small (about 0.02 bps per order of 2 x median depth) and is reported as such.

## Not allowed after this point
No change of forecasts, placebos, schedule, lambda values, episodes, days, statistics or decision rules based on
any result on the fresh days, the interim look included. Any further analysis on these days is labelled
exploratory.
