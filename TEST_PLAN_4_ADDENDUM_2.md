# Second addendum to the fourth test plan: last day of the window (fixed 23 November 2026, evening IST)

This file is committed to Git before any day after 11 November 2026 is downloaded, processed or looked at (no
signal or environment file exists for those days at the time of the commit). `TEST_PLAN_4.md` (244e4d0) and
`TEST_PLAN_4_ADDENDUM.md` (da864c3) are unchanged except for the point below.

## Change
The window ends on **20 November 2026**: fresh days 9-20 November (12 days, about 1,700 episodes).

Reasons, both known before any data of these days was downloaded or analysed:
1. **Collector failure.** The server's disk filled during 21 November. The raw order-book files show it: depth10
   is about 489 MB for every complete day from 9 to 20 November, but 213 MB for 21 November and 20 KB for 22
   November (diffdepth likewise). 21 and 22 November are therefore incomplete and are dropped, as `TEST_PLAN_4.md`
   requires ("if the collector fails on a day, that day is dropped and reported; no day is added or replaced").
2. **Deadline.** 23 November could not be recorded in full before the thesis deadline in any case.

Nothing else changes: hypotheses T1-T5, statistics, placebos, decision rules, code and models as committed. The
decision is made once, on all usable days of 9-20 November. Power is lower than planned (12 instead of 15 days);
this is reported with the results.

## Run
    powershell -ExecutionPolicy Bypass -File src\run_test4.ps1 -Server ubuntu@51.20.6.97 -From 2026-11-12 -To 2026-11-20 -Final
