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
  - **primary:** `v6_warm`, seeds 0-9 (seeds 0-4 trained 3 November; seeds 5-9 from the run started on the
    evening of 3 November, warm-started from `v3_x2_d10_more`; if a run fails, the seeds that completed);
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
| # | Hypothesis | Validation result (for reference) |
|---|---|---|
| H1 (primary) | Warm start: Hawkes-PPO v2 is cheaper than PPO trained further | -0.013 bps, p 0.044 (5 seeds) |
| H2 | Warm start: Hawkes-PPO v2 is cheaper than its shuffled copy | -0.011 bps, p 0.060 |
| H3 | Warm start: Hawkes-PPO v2 is cheaper than PPO+ | -0.008 bps, p 0.20 |
| H4 | Warm start removes the cost of extra inputs: PPO+ - PPO trained further is equivalent to 0 (within +/- 0.03) | -0.004 bps |
| H5 | From scratch the extra inputs cost money: PPO+ - PPO > 0 and Hawkes-PPO v2 - PPO > 0 (`v3_x2_d10`) | +0.10 / +0.10 bps (validation), +0.10 / +0.09 (first test) |
| H6 | Every primary agent is cheaper than TWAP and than its fixed-schedule replica | yes, all agents |
| H7 | Reversal: the endogenous share of the moving side lowers 60-s reversal (eta_z < 0, specification (3), Newey-West t < -2) on fresh-day events | -0.38 bps per SD (train + validation); -0.29, t -1.97 (first test) |
| H8 | The Hawkes risk forecast is more accurate than the standard one on the fresh days (`risk_hawkes_60` vs `risk_base_60`, Diebold-Mariano t > 2, squared error) | R2 gain +1.00 points, DM t 3.64 (validation) |

H1 is the primary hypothesis. H2-H8 are secondary; their p-values are also reported with a Holm correction over
H2-H8.

**Power (stated in advance).** The validation days had 427 episodes; the fresh days give about 990. If the
validation edge (-0.013 bps) is real, the expected episode-level t is about -3. The seed-level test has low power
for an edge of this size (per-seed differences had an SD of about 0.03 bps on validation days, so 10 seeds give an
expected t of about -1.4): H1 can therefore fail on the seed criterion even if the edge is real, and the paper
reports both levels.

## Expected outcome (from validation)
H1-H3: a small Hawkes edge of about 0.01 bps, likely not established on all criteria. H4, H5, H6 supported. H7
and H8 supported.

## Not allowed after this point
No retraining, re-tuning, change of features, models, gate, episodes, controls, days or decision rules based on
fresh-day results. Fresh-day results are not used to choose among configurations; any further analysis on these
days is labelled exploratory in the log and the paper.
