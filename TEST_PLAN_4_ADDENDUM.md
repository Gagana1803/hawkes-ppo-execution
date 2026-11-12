# Addendum to the fourth test plan: end of the test window (fixed 12 November 2026, afternoon)

This file is committed to Git before any day after 11 November 2026 is downloaded, processed or looked at. The
commit time is the record. `TEST_PLAN_4.md` (244e4d0) is unchanged except for the end of the window below.

## Change
The test window ends on **23 November 2026** instead of 6 December 2026: fresh days 9-23 November (15 days,
about 2,100 episodes). The reason is the MSc thesis deadline, not any result. `TEST_PLAN_4.md` already provides for
a shorter window ("if the collector stops before 6 December, the test is run on the days recorded up to that
point, and the shortfall is reported"); this addendum fixes the date in advance.

**Disclosure.** The interim look at 9-11 November (descriptive, see `results/test4_run_log.txt`) had been seen when
this date was chosen: Hawkes minus standard forecast +0.0001 bps (t 0.01); permutation p 0.005; real minus average
placebo -0.048 (t -1.38). Nothing else is changed: hypotheses T1-T4, statistics, placebos, decision rules, code and
models are as committed in 244e4d0. The decision is made once, on all usable days of 9-23 November.

## Run (after 24 November, about 12:00 IST, once the server has compressed and checksummed 23 November)
    powershell -ExecutionPolicy Bypass -File src\run_test4.ps1 -Server ubuntu@51.20.6.97 -From 2026-11-12 -To 2026-11-23 -Final
The script downloads and processes 12-23 November and scores all processed test4 days (9-23 November).

## Power with 15 days (stated in advance)
From the 16 earlier days (exploratory estimates):
- T1 (permutation p <= 0.05 and day interval of T2 below zero): the placebo spread is about 0.006 bps with
  2,100 episodes, so the permutation part is likely to pass if timing matters; the day-interval part is the
  binding condition and has roughly an even chance.
- T2 (real minus average placebo): standard error about 0.013; expected t about -1.5 if the effect is -0.019;
  unlikely to be established.
- T3 (Hawkes vs standard, lambda 0.02): standard error about 0.007; expected t about -3 if the 16-day effect
  (-0.022) is real; the interim look (+0.0001 on 3 days) is within the noise of either answer.
- T4: as T3, at lambda 0.005 and 0.05.
A result of "no detectable difference" on 15 days does not show that the effect is zero; it bounds it.
