r"""
forecast_decomposition.py  -  EXPLORATORY: why does the volatility-adaptive schedule with the Hawkes forecast beat
the one with the standard forecast, when a placebo (Hawkes inputs shuffled in time) does about as well?

The Hawkes forecast model of risk_horizons.py (fitted on the training days, unchanged) is fed altered versions of
its Hawkes inputs; everything else (standard inputs, coefficients, schedule, episodes) stays the same. Each variant
drives the same volatility-adaptive Almgren-Chriss schedule (adaptive_ac.py) and is compared with the standard
forecast on the same episodes, pooled over validation, second-test and third-test days.

    hawkes    the real Hawkes inputs (the forecast of the test plans)
    off       Hawkes inputs fixed at their training mean: only the different weights on the STANDARD inputs remain
              -> is the gain a differently weighted model?
    dayavg    Hawkes inputs replaced by their average over the day (uses the whole day: an explanation, not a
              usable strategy)   -> is the gain day-level information ("today is an active day")?
    runavg    the same with the average of the day SO FAR (usable in real time)
    within    Hawkes inputs minus their day average: only the moment-to-moment part   -> does timing add anything?
    shuffle   Hawkes inputs permuted in time within the day, for many independent permutations (the placebo of the
              test plans is one of them) -> how much do placebos vary, and where does the real forecast fall?
Every forecast is put on the calibration's volatility level with its own training-day mean, as in adaptive_ac.py.
Not pre-registered: all these days were already analysed. Nothing is written to the environment or signal files.

Run from the project folder (about 30-60 min with the default 20 shuffles; --shuffles 5 for a quick look):
    python src\eval\forecast_decomposition.py
Output: results\tables\forecast_decomposition_{comparisons,shuffles,episodes}.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "benchmarks", "eval", "signal"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv  # noqa: E402
from evaluate import run_batched  # noqa: E402
from adaptive_ac import adaptive_policy  # noqa: E402
import risk_horizons as RH  # noqa: E402
from pooled_risk import stat  # noqa: E402

ROOT = ev.ROOT
BATCH = 64
MARKET = "binance"
SPLITS = ["validation", "test2", "test3"]
FIXED = ["base", "hawkes", "off", "dayavg", "runavg", "within"]
WHAT = {"hawkes": "real Hawkes inputs", "off": "Hawkes inputs switched off (reweighted standard inputs only)",
        "dayavg": "Hawkes inputs = their day average", "runavg": "Hawkes inputs = their average of the day so far",
        "within": "Hawkes inputs minus their day average (timing only)"}


def predict_z(m, Z):
    g = np.clip(m.beta[0] + Z @ m.beta[1:], m.lo, m.hi)
    return np.maximum(np.exp(g) * m.smear - m.c, 1e-6 * m.c)


def variants(m, D, hk, day, n_shuffles):
    """Forecasts of the Hawkes model m for one day's frame D with altered Hawkes columns (indices hk of its design)."""
    Z = m.z(D)
    H = Z[:, hk]
    out = {"hawkes": predict_z(m, Z)}
    mean = H.mean(axis=0, keepdims=True)

    def with_h(Hn):
        Zn = Z.copy()
        Zn[:, hk] = Hn
        return predict_z(m, Zn)
    out["off"] = with_h(np.zeros_like(H))
    out["dayavg"] = with_h(np.repeat(mean, len(H), axis=0))
    out["runavg"] = with_h(np.cumsum(H, axis=0) / np.arange(1, len(H) + 1)[:, None])
    out["within"] = with_h(H - mean)
    seed0 = int(day.replace("-", ""))
    for k in range(n_shuffles):                        # k = 0 is the permutation of risk_horizons.py (the placebo)
        perm = np.random.default_rng(seed0 if k == 0 else [seed0, k]).permutation(len(H))
        out[f"shuf{k}"] = with_h(H[perm])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--size-mult", type=float, default=2.0)
    a = ap.parse_args()
    cfg = ev.load_config(None)
    with open(ROOT / "results" / "benchmarks" / f"{MARKET}_calibration.json") as f:
        cal = json.load(f)
    sig = ROOT / "data" / "processed" / "signal" / MARKET
    env_dir = ROOT / "data" / "processed" / "env" / MARKET
    sets = {s: ev.days(cfg, MARKET, (s,), need_book=True) for s in ["train"] + SPLITS}
    sets["validation"] = cal["evaluation_days"]

    def frame(d):
        head = pd.read_csv(sig / f"{d}.csv.gz", nrows=0).columns
        return pd.read_csv(sig / f"{d}.csv.gz", usecols=["t_sec", "mid"] + [c for c in RH.BASE + RH.HAWKES if c in head])

    print("EXPLORATORY decomposition of the Hawkes volatility forecast (not pre-registered).")
    t0 = time.time()
    train = {d: frame(d) for d in sets["train"]}
    A = pd.concat(train.values(), ignore_index=True)
    base = [c for c in RH.BASE if c in A]
    hawk = base + [c for c in RH.HAWKES if c in A]
    names = FIXED + [f"shuf{k}" for k in range(a.shuffles)]
    models, tmean = {}, {}
    for h in RH.HORIZONS:
        yA = np.concatenate([RH.realised(f, h) for f in train.values()])
        c = 0.01 * np.nanmean(yA)
        mb = RH.LogModel(base, RH.LOG_BASE, A, yA, c)
        mh = RH.LogModel(hawk, RH.LOG_BASE + RH.LOG_HAWKES, A, yA, c)
        cols = mh.cols + mh.logs                        # design order: raw columns, then log columns
        hk = np.array([i for i, cname in enumerate(cols)
                       if (i < len(mh.cols) and cname not in base) or (i >= len(mh.cols) and cname in RH.LOG_HAWKES)])
        models[h] = (mb, mh, hk)
        ok = np.isfinite(yA)
        parts = {n: [] for n in names}
        for d, f in train.items():
            parts["base"].append(mb.predict(f))
            for n, v in variants(mh, f, hk, d, a.shuffles).items():
                parts[n].append(v)
        tmean[h] = {n: float(np.mean(np.concatenate(v)[ok])) for n, v in parts.items()}
    del A
    sigma2 = cal["sigma_bps_per_sqrt_sec"] ** 2
    eta = max(cal["temporary_impact"]["eta_bps"], 1e-9)
    scale = {n: {h: sigma2 / tmean[h][n] for h in RH.HORIZONS} for n in names}
    print(f"models refitted on {len(train)} training days ({time.time() - t0:.0f} s); {len(hk)} Hawkes columns in the "
          f"design; level factors at 60 s: " + ", ".join(f"{n} {scale[n][60]:.2f}" for n in FIXED))
    del train

    pi = cal["permanent_impact"]
    gamma = pi.get("gamma_used", pi["gamma_bps_per_unit"])
    Q = a.size_mult * cal["median_depth"]
    stats_ = {k: tuple(v) for k, v in cal["feature_stats"].items()}
    rows = []
    for s in SPLITS:
        days = sets[s]
        ep_file = f"{MARKET}_eval_episodes.csv" if s == "validation" else f"{MARKET}_{s}_episodes.csv"
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / ep_file).itertuples(index=False, name=None))
        data, worst = {}, 0.0
        for d in days:
            z = dict(np.load(env_dir / f"{d}.npz"))
            f = frame(d)
            if len(f) != len(z["fresh"]):
                sys.exit(f"{d}: signal and environment files differ in length")
            for h, (mb, mh, hk) in models.items():
                fb = mb.predict(f)
                v = variants(mh, f, hk, d, a.shuffles)
                for key, col in (("base", fb), ("hawkes", v["hawkes"]), ("hshuf", v.get("shuf0"))):
                    if col is not None and f"rvf_{key}_{h}" in z:      # same forecasts as the stored ones?
                        ref = z[f"rvf_{key}_{h}"].astype(float)
                        worst = max(worst, float(np.nanmax(np.abs(col - ref) / np.maximum(np.abs(ref), 1e-12))))
                z[f"rvf_base_{h}"] = fb.astype(np.float32)
                for n, col in v.items():
                    z[f"rvf_{n}_{h}"] = col.astype(np.float32)
            data[d] = z
        print(f"\n{s}: {len(episodes)} episodes on {len(days)} days; largest relative difference to the stored "
              f"forecasts (base, Hawkes, placebo) {worst:.1e}")
        envs = [ExecutionEnv(MARKET, days, data=data, horizon=cal["horizon_sec"], decision=cal["decision_sec"], Q=Q,
                             perm_impact_bps=gamma * Q, phi=0.0, feature_horizon=10, stats=stats_, risk_lambda=a.lam)
                for _ in range(BATCH)]
        for i, n in enumerate(names):
            r, _ = run_batched(envs, episodes, adaptive_policy(n, a.lam, eta, sigma2, scale))
            rows.append(r.assign(strategy=n, split=s))
            print(f"  {n} done ({i + 1}/{len(names)}, {time.time() - t0:.0f} s)", flush=True)
        del data, envs

    E = pd.concat(rows, ignore_index=True)
    W = E.pivot_table(index=["split", "day", "start"], columns="strategy", values="objective_bps")
    day = W.index.get_level_values("day").to_numpy()
    fresh = W.index.get_level_values("split").to_numpy() != "validation"
    comps = []
    print(f"\n================ objective at lambda {a.lam:g}: each variant minus the STANDARD forecast "
          f"(negative = variant better) ================")
    for n in FIXED[1:]:
        d = (W[n] - W["base"]).to_numpy()
        for pool, m in (("all periods", np.ones(len(d), bool)), ("fresh days only", fresh)):
            st = stat(d[m], day[m])
            comps.append(dict(variant=n, meaning=WHAT[n], against="standard forecast", pool=pool, **st))
            if pool == "all periods":
                print(f"  {n:>7} [{WHAT[n]}]:")
            print(f"           {pool}: {st['diff']:+.4f} bps (t {st['t']:.2f}, 95% CI [{st['ci_lo']:+.4f}, "
                  f"{st['ci_hi']:+.4f}], days [{st['ci_day_lo']:+.4f}, {st['ci_day_hi']:+.4f}], same sign on "
                  f"{st['days_same_sign']} of {st['days']} days)")
    print("\n================ each variant minus the REAL Hawkes forecast (negative = variant better) ================")
    for n in FIXED[2:]:
        st = stat((W[n] - W["hawkes"]).to_numpy(), day)
        comps.append(dict(variant=n, meaning=WHAT[n], against="Hawkes forecast", pool="all periods", **st))
        print(f"  {n:>7}: {st['diff']:+.4f} bps (t {st['t']:.2f}, days [{st['ci_day_lo']:+.4f}, {st['ci_day_hi']:+.4f}], "
              f"same sign on {st['days_same_sign']} of {st['days']} days)")

    sh = [f"shuf{k}" for k in range(a.shuffles)]
    S = []
    if sh:
        real = float((W["hawkes"] - W["base"]).mean())
        real_f = float((W["hawkes"] - W["base"])[fresh].mean())
        for n in sh:
            d = (W[n] - W["base"]).to_numpy()
            st = stat(d, day)
            S.append({"shuffle": n, "gain_all": d.mean(), "gain_fresh": d[fresh].mean(), "t": st["t"],
                      "days_same_sign": st["days_same_sign"], "minus_hawkes": float((W[n] - W["hawkes"]).mean())})
        S = pd.DataFrame(S)
        g = S["gain_all"].to_numpy()
        avg = W[sh].mean(axis=1)                         # the average placebo, episode by episode
        st = stat((W["hawkes"] - avg).to_numpy(), day)
        stf = stat((W["hawkes"] - avg).to_numpy()[fresh], day[fresh])
        comps.append(dict(variant="hawkes", meaning="real Hawkes inputs", against=f"average of {len(sh)} placebos",
                          pool="all periods", **st))
        comps.append(dict(variant="hawkes", meaning="real Hawkes inputs", against=f"average of {len(sh)} placebos",
                          pool="fresh days only", **stf))
        print(f"\n================ {len(sh)} independent placebos (Hawkes inputs shuffled in time) ================")
        print(f"  placebo minus standard forecast, all periods: mean {g.mean():+.4f}, sd {g.std(ddof=1):.4f}, "
              f"range [{g.min():+.4f}, {g.max():+.4f}]; the placebo of the test plans (shuf0): {g[0]:+.4f}")
        print(f"  real Hawkes minus standard forecast: {real:+.4f} (fresh days {real_f:+.4f}); placebos at least as good "
              f"as the real forecast: {int((g <= real).sum())} of {len(g)} (all periods), "
              f"{int((S['gain_fresh'] <= real_f).sum())} of {len(g)} (fresh days)")
        print(f"  real Hawkes minus the AVERAGE placebo (same episodes): {st['diff']:+.4f} bps (t {st['t']:.2f}, 95% CI "
              f"[{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}], days [{st['ci_day_lo']:+.4f}, {st['ci_day_hi']:+.4f}], same "
              f"sign on {st['days_same_sign']} of {st['days']} days); fresh days only {stf['diff']:+.4f} (t {stf['t']:.2f})")

    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comps).to_csv(out / "forecast_decomposition_comparisons.csv", index=False)
    if len(S):
        S.to_csv(out / "forecast_decomposition_shuffles.csv", index=False)
    E[["split", "day", "start", "strategy", "shortfall_bps", "risk_qv", "objective_bps"]].to_csv(
        out / "forecast_decomposition_episodes.csv", index=False, float_format="%.6g")
    print(f"\nFiles: {out / 'forecast_decomposition_comparisons.csv'} (+ _shuffles, _episodes); "
          f"{(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
