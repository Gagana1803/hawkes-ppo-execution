# Second addendum to the fourth test plan: last day of the window (fixed 23 November 2026, evening IST)

This file is committed to Git before any day after 11 November 2026 is downloaded, processed or looked at (no
signal or environment file exists for those days at the time of the commit). `TEST_PLAN_4.md` (244e4d0) and
`TEST_PLAN_4_ADDENDUM.md` (da864c3) are unchanged except for the point below.

## Change
The window ends on **22 November 2026** instead of 23 November: fresh days 9-22 November (14 days, about
2,000 episodes). The reason is the thesis submission deadline (23 November): the UTC day of 23 November ends at
05:30 IST on 24 November, after the deadline, so that day cannot be recorded in full in time. `TEST_PLAN_4.md`
already provides for this ("the test is run on the days recorded up to that point, and the shortfall is
reported"). Nothing else changes: hypotheses T1-T5, statistics, placebos, decision rules, code and models as
committed. The decision is made once, on all usable days of 9-22 November.

## Run
    powershell -ExecutionPolicy Bypass -File src\run_test4.ps1 -Server ubuntu@51.20.6.97 -From 2026-11-12 -To 2026-11-22 -Final
