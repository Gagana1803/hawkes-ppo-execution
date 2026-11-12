r"""
pooled_risk.py  -  EXPLORATORY: the risk-channel comparisons pooled over all evaluation periods.

Not pre-registered. Every period below was already analysed on its own (validation: used for design; second and
third test: pre-registered tests, see TEST_PLAN_2.md, TEST_PLAN_3.md and its addenda). Pooling them gives more
episodes for comparisons whose sign was the same in every period; it does not replace the pre-registered tests.
Two pools are reported: all three periods, and the two fresh periods only (second + third test), which leaves out
the validation days on which the schedule and the students were designed.

Reads the per-episode files already written by adaptive_ac.py and evaluate.py (no model is run):
    results\tables\adaptive_ac_binance_<split>_episodes.csv
    results\tables\eval_binance_v7_teacher_<split>_episodes.csv
Run from the project folder:
    python src\eval\pooled_risk.py
Output: results\tables\pooled_risk_comparisons.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ["validation", "test2", "test3"]
NAMES = {"validation": "validation (20-22 Oct)", "test2": "second test (27 Oct - 2 Nov)", "test3": "third test (3-8 Nov)"}
N_BOOT = 4000

AC = "AC adaptive: "
SCHEDULE_PAIRS = [(AC + "Hawkes forecast", AC + "standard forecast", "Hawkes vs standard forecast"),
                  (AC + "Hawkes forecast", AC + "shuffled Hawkes", "Hawkes vs placebo forecast"),
                  (AC + "shuffled Hawkes", AC + "standard forecast", "placebo vs standard forecast"),
                  (AC + "standard forecast", "AC constant", "standard forecast vs constant volatility"),
                  (AC + "Hawkes forecast", "AC constant", "Hawkes forecast vs constant volatility")]
STUDENT_PAIRS = [("Student (Hawkes forecast)", "Student (standard forecast)", "Hawkes-taught vs standard-taught student"),
                 ("Student (Hawkes forecast)", "Student (placebo)", "Hawkes-taught vs placebo-taught student"),
                 ("Student (placebo)", "Student (standard forecast)", "placebo-taught vs standard-taught student"),
                 ("Student (standard forecast)", "Student (constant AC)", "standard-taught vs constant-taught student"),
                 ("Student (standard forecast)", "PPO", "standard-taught student vs PPO"),
                 ("Student (Hawkes forecast)", "PPO", "Hawkes-taught student vs PPO"),
                 ("Student (Hawkes forecast)", "Teacher: Hawkes forecast", "Hawkes-taught student vs its teacher")]


def boot(d, groups=None, seed=0):
    rng = np.random.default_rng(seed)
    if groups is None:
        m = d[rng.integers(0, len(d), (N_BOOT, len(d)))].mean(axis=1)
    else:
        u = np.unique(groups)
        parts = [d[groups == x] for x in u]
        m = np.array([np.concatenate([parts[i] for i in rng.integers(0, len(u), len(u))]).mean()
                      for _ in range(N_BOOT)])
    return np.percentile(m, [2.5, 97.5])


def stat(d, day):
    d, day = np.asarray(d, float), np.asarray(day)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    by_day = pd.Series(d).groupby(day).mean()
    ci, cid = boot(d), boot(d, day)
    # day-level test: one number per day (robust to dependence within a day)
    td = by_day.mean() / (by_day.std(ddof=1) / np.sqrt(len(by_day)))
    return {"diff": d.mean(), "episodes": len(d), "t": t, "p": 2 * stats.t.sf(abs(t), len(d) - 1),
            "ci_lo": ci[0], "ci_hi": ci[1], "ci_day_lo": cid[0], "ci_day_hi": cid[1],
            "days": len(by_day), "days_same_sign": int((np.sign(by_day) == np.sign(d.mean())).sum()),
            "t_over_days": td, "p_over_days": 2 * stats.t.sf(abs(td), len(by_day) - 1),
            "sign_test_p": stats.binomtest(int((by_day < 0).sum()), len(by_day), 0.5).pvalue}


def wide(path, lam=None):
    if not path.exists():
        return None
    e = pd.read_csv(path)
    if lam is not None and "lam" in e:
        e = e[np.isclose(e["lam"], lam)]
    if "seed" in e:                                   # agents: average over seeds (ensembles/replicas keep their name)
        e = e.groupby(["day", "start", "strategy"], as_index=False)["objective_bps"].mean()
    return e.pivot_table(index=["day", "start"], columns="strategy", values="objective_bps")


def report(title, tables, pairs, rows, fam, lam):
    print(f"\n================ {title} ================")
    for x, y, what in pairs:
        per, ds, days = [], [], []
        for s in SPLITS:
            w = tables.get(s)
            if w is None or x not in w or y not in w:
                continue
            d = (w[x] - w[y]).dropna()
            st = stat(d.to_numpy(), d.index.get_level_values(0).to_numpy())
            per.append(f"{s} {st['diff']:+.4f} (t {st['t']:.2f}, {st['days_same_sign']}/{st['days']} days)")
            ds.append(d.to_numpy())
            days.append(d.index.get_level_values(0).to_numpy())
            rows.append(dict(family=fam, lam=lam, comparison=what, first=x, second=y, pool=s, **st))
        if not ds:
            continue
        print(f"\n  {what}  [{x} minus {y}; negative = first better]")
        print("    by period: " + "; ".join(per))
        pools = [("all periods", slice(None))]
        if len(ds) == 3:
            pools.append(("fresh days only (second + third test)", slice(1, None)))
        for name, sl in pools:
            d, g = np.concatenate(ds[sl]), np.concatenate(days[sl])
            st = stat(d, g)
            rows.append(dict(family=fam, lam=lam, comparison=what, first=x, second=y, pool=name, **st))
            ok = (st["t"] < -2 and st["ci_hi"] < 0 and st["ci_day_hi"] < 0
                  and st["days_same_sign"] >= 0.7 * st["days"])
            print(f"    POOLED, {name}: {st['diff']:+.4f} bps, {st['episodes']} episodes, paired t {st['t']:.2f} "
                  f"(p {st['p']:.4f}), 95% CI [{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}], days resampled "
                  f"[{st['ci_day_lo']:+.4f}, {st['ci_day_hi']:+.4f}], same sign on {st['days_same_sign']} of "
                  f"{st['days']} days, t over day means {st['t_over_days']:.2f} (p {st['p_over_days']:.4f})"
                  f"{'  -> meets the criteria of the test plans' if ok else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default=str(ROOT / "results" / "tables"))
    ap.add_argument("--tag", default="v7_teacher")
    a = ap.parse_args()
    T = Path(a.tables)
    print("EXPLORATORY pooled analysis of the risk channel (not pre-registered; every period was already analysed).")
    rows = []
    for lam in (0.02, 0.005, 0.05):
        tabs = {s: wide(T / f"adaptive_ac_binance_{s}_episodes.csv", lam) for s in SPLITS}
        if all(v is None for v in tabs.values()):
            sys.exit(f"no adaptive_ac episode files in {T}")
        report(f"volatility-adaptive Almgren-Chriss, lambda = {lam:g}"
               + ("  (the pre-registered risk aversion)" if lam == 0.02 else ""), tabs, SCHEDULE_PAIRS, rows, "schedule", lam)
    tabs = {s: wide(T / f"eval_binance_{a.tag}_{s}_episodes.csv") for s in SPLITS}
    if any(v is not None for v in tabs.values()):
        report("teacher and students (version 7, lambda = 0.02, agents averaged over 5 seeds)", tabs, STUDENT_PAIRS,
               rows, "student", 0.02)
    out = T / "pooled_risk_comparisons.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nFile: {out}")


if __name__ == "__main__":
    main()
