# Third test plan: volatility-adaptive execution on fresh BTC days (fixed 3 November 2026, evening)

This file is committed to Git before any of the days below is downloaded or processed, and before the
volatility-adaptive schedule is run on any day outside the training and validation days. The commit time is the
record. The first two test plans (`TEST_PLAN.md`, `TEST_PLAN_2.md`, as committed) are complete and unchanged.
Anything on these days not listed here is reported as exploratory.

## Background (validation days 20-22 October, 427 episodes; exploratory)
`adaptive_ac.py` re-solves Almgren-Chriss at every 10-s decision with the current volatility forecast of
`risk_horizons.py` (no parameter fitted). Hawkes forecast minus standard forecast, objective (shortfall + lambda x
realised inventory-P&L variance, bps): lambda 0.005: -0.021 (t -1.37); lambda 0.02: -0.021 (t -2.00, days
interval [-0.024, -0.019], 3 of 3 days); lambda 0.05: -0.014 (t -1.55, 3 of 3 days). Standard forecast minus
constant volatility at lambda 0.02: -0.053 (t -1.64); look-ahead oracle minus constant: -0.084 (t -2.02).

## Fresh days
BTCUSDT (Binance spot), 3, 4, 5, 6, 7 and 8 November 2026 (UTC; six complete days, about 850 episodes), recorded
by the collector, downloaded after 8 November and verified against the SHA-256 checksums. A day is used if the
book processing finds a usable book by the same automatic checks as every earlier day; exclusions are reported.
If the collector fails on a day, that day is dropped and reported; no day is added or replaced.

## Frozen now
- Code: `src/signal/risk_horizons.py` and `src/eval/adaptive_ac.py` as committed with this plan (the only change
  allowed is to let them read the new day set; no change to models, rules or outputs).
- Forecast models: fitted on the 13 training days only (rerunning `risk_horizons.py` refits them on exactly these
  days, which is deterministic and reproduces the same coefficients); horizons 10, 60, 300 s; inputs, log model,
  smearing, training-range bounds and level scaling as in the code.
- Schedule: Almgren-Chriss re-solved each step, forecast horizon 300 s if >= 300 s remain, 60 s if >= 60 s, else
  10 s; temporary impact, volatility level, order size (2 x median depth) and permanent impact from
  `results/benchmarks/binance_calibration.json` (training days).
- Hawkes model, signal features and RL models: as frozen for the second test plan (no refitting or retraining).
- Episodes: every non-overlapping 600-s episode on the fresh days, written once and used by every strategy.

## Decision rule
A difference counts as **established** only if ALL hold: paired t over episodes < -2; both 95% bootstrap
intervals (episodes and days resampled) exclude zero; the sign is the same on at least 70% of the days used (5 of
6). The schedules are deterministic, so there is no seed criterion; for RL agents (H8, H9) the rules of
`TEST_PLAN_2.md` apply (paired seed test for warm-started agents). Otherwise: "no detectable difference".

## Hypotheses
| # | Hypothesis |
|---|---|
| H1 (primary) | At lambda = 0.02, the adaptive schedule with the Hawkes forecast has a lower objective than with the standard forecast |
| H2 | The same at lambda = 0.005 |
| H3 | The same at lambda = 0.05 |
| H4 | At lambda = 0.02, the adaptive schedule with the Hawkes forecast has a lower objective than with the shuffled-Hawkes placebo |
| H5 | At lambda = 0.02, the adaptive schedule with the standard forecast has a lower objective than Almgren-Chriss with constant volatility (value of volatility timing) |
| H6 | At lambda = 0.02, CVaR 95% of the shortfall is lower with the Hawkes forecast than with the standard forecast (episode bootstrap interval excludes 0) |
| H7 | The Hawkes volatility forecast has a lower QLIKE loss than the standard one at 10, 60 and 300 s (Diebold-Mariano t > 2 at each horizon) |
| H8 | Reversal at short horizons: the endogenous share of the moving side lowers reversal at 10 s and at 30 s (eta_z < 0, specification (3), Newey-West t < -2 at each), events defined and scaled on the training days as before |
| H9 | Replication of the second test's H3 and H2: warm start (`v6_warm`, 10 seeds), Hawkes-PPO v2 cheaper than PPO+ (H9a) and than its shuffled copy (H9b) |

H1 is the primary hypothesis. H2-H9 are secondary; their p-values are also reported with a Holm correction.

**Power (stated in advance).** On validation days the H1 difference had a standard error of about 0.011 bps
with 427 episodes; with about 850 episodes it is about 0.0075, so if the validation difference (-0.021) is real
the expected t is about -2.8. A true difference of half that size would most likely not be established.

**Expected outcome.** H1-H3 and H5: small gains (about 0.01-0.05 bps), H1 has a fair chance; H4 and H6 uncertain;
H7 supported at 60 and 300 s; H8 supported at 10 s; H9a/H9b: no Hawkes-specific gain expected.

## Exploratory, not part of this test
Running `adaptive_ac.py` on the second test's fresh days (27 October - 2 November) is allowed after this plan is
committed; it is reported as exploratory and does not change anything above.

## Not allowed after this point
No change of forecasts, schedule, lambda values, episodes, days, controls or decision rules based on any result
outside the training and validation days. Any further analysis on the fresh days is labelled exploratory.
