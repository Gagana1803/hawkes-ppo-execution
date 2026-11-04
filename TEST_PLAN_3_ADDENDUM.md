# Addendum to the third test plan: Hawkes-informed teacher and RL students (fixed 4 November 2026)

This file is committed to Git together with the frozen `v7_teacher` models, before any file of the third test's
fresh days (3-8 November 2026) is downloaded, processed or looked at. The collector is still recording these days
on the server; nothing from them is on the analysis computer. The commit time is the record. `TEST_PLAN_3.md` (commit
c62f1db) is unchanged and its H1 remains the primary hypothesis of the third test; this addendum adds a separate
family of hypotheses (S1-S6) for the RL students of version 7.

**Disclosure.** The hypotheses below were chosen after the version-7 results on the validation days (20-22 October)
and an exploratory run on the second test's days (27 October - 2 November) were seen. Both are reported below for
reference. Only the third test's days are unseen.

## What is tested
- **Teacher:** volatility-adaptive Almgren-Chriss (`adaptive_ac.py`, as frozen in `TEST_PLAN_3.md`) at lambda = 0.02,
  with the constant-volatility, standard, Hawkes or shuffled-Hawkes (placebo) forecast.
- **Student:** a PPO policy first trained to imitate its teacher (`teacher.py`: actor on the teacher's action,
  critic on the reward still to come), then fine-tuned with PPO on the risk-adjusted reward (lambda = 0.02, action
  range 30x). The students see the volatility forecasts their teacher uses (`lrv_<source>_<10|60|300>`).
- **PPO:** the same network and action range (30x), trained from scratch with the same reward.

## Frozen now
- Models: `results/rl/binance/v7_teacher/`, agents `stu_const`, `stu_base`, `stu_hawkes`, `stu_hshuf` and `base`
  (PPO), seeds 0-4, final models (`final_model.zip`) with their `config.json`. Their SHA-256 hashes are listed in
  `docs/v7_teacher_model_hashes.txt`, committed with this file. No retraining or re-tuning.
- Student inputs on the fresh days: written by `teacher.py --prepare` from the frozen `risk_horizons.py` forecasts
  (fitted on the 13 training days) and the training-day feature scaling stored in each model's `config.json`.
- Code: `src/agents/teacher.py`, `src/agents/train_ppo.py`, `src/eval/evaluate.py` as committed with this file. The
  only change allowed is to let the scripts read the new day set.
- Days, episodes, data checks, exclusions and lambda: as in `TEST_PLAN_3.md`.

## Decision rule
As in `TEST_PLAN_3.md`: paired t over episodes < -2; both 95% bootstrap intervals (episodes and days resampled)
exclude zero; the same sign on at least 70% of the days used (5 of 6). In addition, over seeds p < 0.05: student
vs student, **paired** t-test over seeds (seed k of every student uses the same random seed); student vs PPO,
**Welch** test over seed means (PPO is trained from scratch). Agents are averaged over the 5 seeds (seed ensembles
are reported as well, not tested). Students differ little between seeds, so the episode and day criteria are the
binding ones. Otherwise: "no detectable difference". Equivalence: both intervals inside +/- 0.03 bps.

## Hypotheses (objective = shortfall + 0.02 x realised variance of the inventory P&L, lower = better)
| # | Hypothesis | Validation (427 episodes) | Second test's days, exploratory (993 episodes) |
|---|---|---|---|
| S1 (primary of this addendum) | Student (Hawkes forecast) has a lower objective than Student (standard forecast) | -0.033 (t -2.24, 3 of 3 days) | -0.014 (t -1.07, 5 of 7 days) |
| S2 | Student (Hawkes forecast) has a lower objective than Student (placebo) | -0.044 (t -1.75) | +0.027 (t +1.80) |
| S3 | Student (standard forecast) has a lower objective than PPO | -0.119 (t -0.62) | -0.498 (t -2.79, 4 of 7 days) |
| S4 | Student (constant AC) has a lower objective than PPO (teacher alone, no forecast) | -0.012 (t -0.09) | -0.373 (t -2.86, 4 of 7 days) |
| S5 | Student (standard forecast) has a lower objective than Student (constant AC) (value of volatility timing inside the RL policy) | -0.107 (t -1.36) | -0.125 (t -1.88) |
| S6 | RL fine-tuning changes the result: Student minus its own teacher, for the standard and the Hawkes forecast (two-sided, \|t\| > 2 with the same interval and day criteria; equivalence within +/- 0.03 also reported) | +0.002, -0.009 | +0.020, +0.018 |

S1 is the primary hypothesis of this family; p-values of S2-S6 are also reported with a Holm correction within the
family (S6 counts as two tests). The family is separate from H1-H9 of `TEST_PLAN_3.md`, whose correction is unchanged.

**Power (stated in advance).** The S1 difference had a standard error of about 0.015 bps on 427 episodes; with
about 850 episodes it is about 0.010. If the true difference is the validation value (-0.033) the expected t is
about -3.2; if it is the second week's value (-0.014), about -1.3; for the average of both (about -0.020), about
-1.9. S1 therefore has roughly even odds. For S3 and S4 the episode standard error is about 0.19 bps; the day
criterion is the main obstacle, because on calm days PPO's lower shortfall outweighs its higher risk.

**Expected outcome.** S1 even odds; S2 unlikely (contradicted on the second week); S3 and S4 likely on the episode
t, unlikely on the day criterion; S5 plausible; S6 no detectable difference.

## Not allowed after this point
No change of models, inputs, lambda, episodes, days, controls or decision rules based on any result on the fresh
days. Any further analysis on these days is labelled exploratory.
