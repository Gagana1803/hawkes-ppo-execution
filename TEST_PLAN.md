# Final test plan (fixed 31 October 2026, before any test-day result is seen)

This file is committed to Git before the test days are used. The commit time is the record that the
configuration, hypotheses and decision rules below were fixed in advance. Test days are used once; any
analysis on them that is not listed here is reported as exploratory.

## Test days
- BTCUSDT (Binance): 23, 24, 25, 26 October 2026
- AAPL (IEX): 28, 29, 30, 31 July 2026

## Primary configuration (chosen on validation results)
BTCUSDT, 10-second decisions, order size 2x median displayed depth (8.38 BTC), 600-s horizon, reward relative to
a shadow TWAP, final models of run tag `v3_x2_d10` (already trained, frozen; no retraining on or after test days).
Reason: the only BTC configuration in which RL reliably beats TWAP on validation days (all agents, all seeds,
all days, genuine timing against fixed-schedule replicas), so it is the fair test of whether Hawkes adds value.
Agents: PPO, PPO+ (6 simple features), Hawkes-PPO v2 (6 gate-selected Hawkes features), Hawkes-PPO v2 shuffled.
Episodes: every non-overlapping 600-s episode on the test days (`results/benchmarks/binance_test_episodes.csv`,
written by the first `evaluate.py --split test` run and reused by every other strategy).

## Hypotheses and decision rules
A difference counts as established only if ALL hold: paired t < -2 (or > 2 for a positive effect); both 95%
bootstrap intervals (episodes and days) exclude zero; the sign is the same on at least 3 of 4 test days; and,
for agent comparisons, the Welch test over seed means has p < 0.05. Otherwise: "no detectable difference".

| # | Hypothesis | Validation result (for reference) |
|---|---|---|
| H1 (primary) | Hawkes-PPO v2 is cheaper than PPO+ | +0.000 bps, p 0.99 |
| H2 | Hawkes-PPO v2 is cheaper than its shuffled copy | -0.025 bps, p 0.48 |
| H3 | Hawkes-PPO v2 is cheaper than PPO | +0.100 bps (worse), p < 0.001 |
| H4 | Each agent is cheaper than TWAP and than its fixed-schedule replica | yes, all agents |
| H5 | Rule-based execution with Hawkes features is cheaper than the same rule with the simple features and than with shuffled Hawkes features (`hawkes_rule.py`, tuned on training days only) | pending |
| H6 | Reversal: the endogenous share of the moving side lowers 60-s reversal (coefficient on eta_z < 0, specification (3), Newey-West t < -2) on BTC test-day events | -0.38 bps per SD, t -4.8 (train + validation) |

Expected outcome from validation: H1-H3 not supported (no Hawkes advantage for RL), H4 supported, H6 supported.

## Control market
AAPL, 10-second decisions, 2x depth, final models of `v3_d10` (frozen); same H1-H4 and H5 (rule, `--market iex`).
Expected: no Hawkes advantage. H6 is not expected on AAPL (validation: explained by the IEX spread).

## Secondary configurations (reported, not used for the main claim)
BTC `v3_d2` (2-s decisions, 2x) and `v3_x10_d10` (10-s decisions, 10x), evaluated on the same test days.

## Not allowed after this point
No retraining, re-tuning, change of features, gate rule, episodes, controls or decision rules based on test-day
results. Any such later analysis is labelled exploratory in the log and the paper.
