> **NOT PRE-REGISTERED.** This revision of TEST_PLAN_2.md was drafted on 3 November at about 18:20, after the
> 10-seed validation results and before any fresh-day data was processed, but it was **never committed**: the
> committed plan (commit c8cc263, 18:03) is the binding pre-registration and is the one used to score the second
> test. This file is kept only to document what was drafted.

# Second test plan: fresh BTC days (fixed 3 November 2026, before any fresh-day data is processed)

This file is committed to Git before the fresh days are processed. The commit time is the record that the
days, models, hypotheses and decision rules below were fixed in advance. The first test plan (`TEST_PLAN.md`,
test days 23-26 October) is complete and unchanged; everything learned after it (versions 4-6) was developed on
training and validation days only. Any analysis of the fresh days not listed here is reported as exploratory.

## Fresh days
BTCUSDT (Binance spot), 27, 28, 29, 30, 31 October and 1, 2 November 2026 (UTC): every complete day after the
first test days, downloaded on 3 November and verified against the collector's and Binance's SHA-256 checksums.
A day is used if the order-book processing finds a usable book by the same automatic criteria as every earlier
day; an excluded day and the reason are reported. No other selection of days or hours.

## Frozen before processing (no refitting, re-tuning or retraining on or after the fresh days)
- Hawkes model `results/hawkes/binance_signal_model.json`; gate selection `binance_gate_v2_selected.json`;
  residual coefficients `binance_v2_resid_coefs.json`; forecast coefficients of `risk_features.py` and
  `forecast_features.py` (fitted on the 13 training days). Fresh-day features are computed with these saved
  models only (as in `repair_signal_day.py`).
- Order size Q (2 x median depth of the training days), permanent impact, feature scaling: from the training days.
- Episodes: every non-overlapping 600-s episode on the fresh days, written once to
  `results/benchmarks/binance_test2_episodes.csv` and used by every strategy.
- Models (final models, as stored in `results/rl/binance/<tag>/`):
  - **primary:** `v6_warm`, seeds 0-9 (seeds 0-4 warm-started from `v3_x2_d10`, seeds 5-9 from
    `v3_x2_d10_more`; all trained and evaluated on validation days by the evening of 3 November);
  - secondary: `v3_x2_d10` (from scratch, as in the first test), `v6_warm_noise`, `v4_lim`, `v5_fc`, `v5_risk`,
    `v5_risk_l02` (if complete).

## Decision rule (as in the first plan, adapted to 7 days and to paired seeds)
A difference counts as **established** only if ALL hold: paired t over episodes < -2 (> 2 for a positive
effect); both 95% bootstrap intervals (episodes and days resampled) exclude zero; the sign is the same on at least
5 of the 7 days (or 70% of the days used); and over seeds p < 0.05. For warm-started agents, seed k of every agent
starts from the same PPO model, so the seed test is the **paired** t-test over seeds of the per-seed mean
difference (two-sided); for agents trained from scratch it is the Welch test over seed means, as before.
Otherwise: "no detectable difference". **Equivalence** ("no material difference") is claimed only if both 95%
intervals lie inside +/- 0.03 bps.

## Hypotheses
The validation results with all 10 warm-start seeds (3 November, evening) are the reference. They showed that
the earlier 5-seed edge of Hawkes-PPO v2 over PPO+ (-0.008 bps) was noise (-0.001 bps with 10 seeds), while
any informative extra input (Hawkes or simple) beat PPO trained further by about 0.013 bps. The Hawkes-specific
question is therefore Hawkes-PPO v2 against PPO+ (the same number of non-Hawkes inputs), as in the first plan.

| # | Hypothesis | Validation result, 10 seeds (for reference) |
|---|---|---|
| H1 (primary) | Warm start: Hawkes-PPO v2 is cheaper than PPO+ (value specific to Hawkes) | -0.001 bps, p 0.89, CI [-0.012, +0.011] |
| H1-eq | ... and if not: Hawkes-PPO v2 - PPO+ is equivalent to 0 (both 95% intervals inside +/- 0.03 bps) | yes |
| H2 | Warm start: Hawkes-PPO v2 is cheaper than its shuffled copy | -0.008 bps, p 0.045 |
| H3 | Warm start: Hawkes-PPO v2 is cheaper than PPO trained further | -0.014 bps, p 0.003 |
| H4 | Warm start: PPO+ is cheaper than PPO trained further (informative extra inputs help once the learning cost is removed) | -0.013 bps, p 0.025 |
| H5 | From scratch the extra inputs cost money: PPO+ - PPO > 0 and Hawkes-PPO v2 - PPO > 0 (`v3_x2_d10`) | +0.10 / +0.10 bps (validation), +0.10 / +0.09 (first test) |
| H6 | Every primary agent is cheaper than TWAP and than its fixed-schedule replica | yes, all agents and seeds |
| H7 | Reversal: the endogenous share of the moving side lowers 60-s reversal (eta_z < 0, specification (3), Newey-West t < -2) on fresh-day events | -0.38 bps per SD (train + validation); -0.29, t -1.97 (first test) |
| H8 | The Hawkes risk forecast is more accurate than the standard one on the fresh days (`risk_hawkes_60` vs `risk_base_60`, Diebold-Mariano t > 2, squared error) | R2 gain +1.00 points, DM t 3.64 (validation) |

H1 (with H1-eq) is the primary hypothesis. H2-H8 are secondary; their p-values are also reported with a Holm
correction over H2-H8. The equivalence margin of 0.03 bps ($3 per $1 million traded, about 3% of TWAP's cost) is
fixed here.

**Power (stated in advance).** The validation days had 427 episodes; the fresh days give about 990, so the
episode-level 95% interval of an agent difference is about +/- 0.008-0.01 bps wide: an equivalence within
+/- 0.03 bps is very likely to be shown if the true difference is near 0, and an edge of 0.013 bps (H3, H4) would
give an expected t of about -3. The seed-level test has low power for effects of this size (per-seed differences
have an SD of about 0.02-0.03 bps, so 10 seeds give an expected t of about -1.4 to -2 for 0.013 bps): H3 and H4 can
fail on the seed criterion even if the effect is real, and the paper reports both levels.

## Expected outcome (from validation)
H1 not supported, H1-eq supported (no Hawkes-specific value). H2-H4: small gains of about 0.01 bps from
informative inputs, likely not established on all criteria. H5, H6 supported. H7 and H8 supported.

## Not allowed after this point
No retraining, re-tuning, change of features, models, gate, episodes, controls, days or decision rules based on
fresh-day results. Fresh-day results are not used to choose among configurations; any further analysis on these
days is labelled exploratory in the log and the paper.
