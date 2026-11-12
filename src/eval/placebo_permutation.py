r"""
placebo_permutation.py  -  permutation test of the Hawkes volatility forecast in the adaptive schedule.

Question: is the gain of the Hawkes-forecast schedule over the standard-forecast schedule due to the TIME ALIGNMENT
of the Hawkes inputs? Under the null hypothesis that alignment does not matter, a forecast built from Hawkes inputs
shuffled in time within each day is as good as the real one. Each shuffle is one draw from that null. The p-value is
the share of draws whose schedule is at least as good as the real one (with the usual +1 correction):
    p = (1 + #{shuffles with gain <= real gain}) / (1 + number of shuffles)
reported for the gain over the standard forecast; also the real forecast minus the AVERAGE placebo, episode by
episode, with paired t and day-resampled interval. The forecast models are those of risk_horizons.py, refitted on
the 13 training days (identical to the stored forecasts); nothing is written to the environment or signal files.
Shuffle k uses the seed (day as integer, k) for k >= 1 and the seed of risk_horizons.py for k = 0, so the placebo
of the test plans is shuffle 0, and the shuffles are the same in every run.

Run from the project folder:
    python src\eval\placebo_permutation.py --splits validation test2 test3 --shuffles 200      (exploratory)
    python src\eval\placebo_permutation.py --splits test4 --shuffles 200                         (TEST_PLAN_4.md)
Output: results\tables\placebo_permutation_<splits>_{summary,shuffles}.csv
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
from forecast_decomposition import predict_z  # noqa: E402

ROOT = ev.ROOT
BATCH = 64
MARKET = "binance"


def shuffled_forecast(m, Z, hk, day, k):
    seed0 = int(day.replace("-", ""))
    perm = np.random.default_rng(seed0 if k == 0 else [seed0, k]).permutation(len(Z))
    Zn = Z.copy()
    Zn[:, hk] = Z[perm][:, hk]
    return predict_z(m, Zn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["validation", "test2", "test3"])
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=20, help="shuffles held in memory at once")
    ap.add_argument("--size-mult", type=float, default=2.0)
    a = ap.parse_args()
    cfg = ev.load_config(None)
    with open(ROOT / "results" / "benchmarks" / f"{MARKET}_calibration.json") as f:
        cal = json.load(f)
    sig = ROOT / "data" / "processed" / "signal" / MARKET
    env_dir = ROOT / "data" / "processed" / "env" / MARKET
    sets = {s: ev.days(cfg, MARKET, (s,), need_book=True) for s in ["train"] + a.splits}
    if "validation" in sets:
        sets["validation"] = cal["evaluation_days"]

    def frame(d):
        head = pd.read_csv(sig / f"{d}.csv.gz", nrows=0).columns
        return pd.read_csv(sig / f"{d}.csv.gz", usecols=["t_sec", "mid"] + [c for c in RH.BASE + RH.HAWKES if c in head])

    t0 = time.time()
    train = {d: frame(d) for d in sets["train"]}
    A = pd.concat(train.values(), ignore_index=True)
    base = [c for c in RH.BASE if c in A]
    hawk = base + [c for c in RH.HAWKES if c in A]
    models = {}
    names = ["base", "hawkes"] + [f"shuf{k}" for k in range(a.shuffles)]
    tsum = {h: {n: 0.0 for n in names} for h in RH.HORIZONS}
    tcnt = {h: 0 for h in RH.HORIZONS}
    for h in RH.HORIZONS:
        yA = np.concatenate([RH.realised(f, h) for f in train.values()])
        c = 0.01 * np.nanmean(yA)
        mb = RH.LogModel(base, RH.LOG_BASE, A, yA, c)
        mh = RH.LogModel(hawk, RH.LOG_BASE + RH.LOG_HAWKES, A, yA, c)
        cols = mh.cols + mh.logs
        hk = np.array([i for i, cn in enumerate(cols)
                       if (i < len(mh.cols) and cn not in base) or (i >= len(mh.cols) and cn in RH.LOG_HAWKES)])
        models[h] = (mb, mh, hk)
        off = 0
        for d, f in train.items():                     # training means of every forecast (for the level scaling)
            ok = np.isfinite(yA[off:off + len(f)])
            off += len(f)
            Z = mh.z(f)
            tsum[h]["base"] += mb.predict(f)[ok].sum()
            tsum[h]["hawkes"] += predict_z(mh, Z)[ok].sum()
            for k in range(a.shuffles):
                tsum[h][f"shuf{k}"] += shuffled_forecast(mh, Z, hk, d, k)[ok].sum()
            tcnt[h] += ok.sum()
    del A, train
    sigma2 = cal["sigma_bps_per_sqrt_sec"] ** 2
    eta = max(cal["temporary_impact"]["eta_bps"], 1e-9)
    scale = {n: {h: sigma2 / (tsum[h][n] / tcnt[h]) for h in RH.HORIZONS} for n in names}
    print(f"forecast models refitted on {len(sets['train'])} training days; training means of {a.shuffles} placebos "
          f"done ({time.time() - t0:.0f} s)")

    pi = cal["permanent_impact"]
    gamma = pi.get("gamma_used", pi["gamma_bps_per_unit"])
    Q = a.size_mult * cal["median_depth"]
    stats_ = {k: tuple(v) for k, v in cal["feature_stats"].items()}
    res = {}
    for s in a.splits:
        days = sets[s]
        ep_file = f"{MARKET}_eval_episodes.csv" if s == "validation" else f"{MARKET}_{s}_episodes.csv"
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / ep_file).itertuples(index=False, name=None))
        frames = {d: frame(d) for d in days}
        Zs = {(d, h): models[h][1].z(f) for d, f in frames.items() for h in RH.HORIZONS}
        data = {d: dict(np.load(env_dir / f"{d}.npz")) for d in days}
        for d, f in frames.items():
            for h, (mb, mh, hk) in models.items():
                data[d][f"rvf_base_{h}"] = mb.predict(f).astype(np.float32)
                data[d][f"rvf_hawkes_{h}"] = predict_z(mh, Zs[(d, h)]).astype(np.float32)
        envs = [ExecutionEnv(MARKET, days, data=data, horizon=cal["horizon_sec"], decision=cal["decision_sec"], Q=Q,
                             perm_impact_bps=gamma * Q, phi=0.0, feature_horizon=10, stats=stats_, risk_lambda=a.lam)
                for _ in range(BATCH)]
        for n in ("base", "hawkes"):
            r, _ = run_batched(envs, episodes, adaptive_policy(n, a.lam, eta, sigma2, scale))
            res[(s, n)] = r
        for c0 in range(0, a.shuffles, a.chunk):
            ks = range(c0, min(a.shuffles, c0 + a.chunk))
            for d in days:
                for h, (mb, mh, hk) in models.items():
                    for k in ks:
                        data[d][f"rvf_shuf{k}_{h}"] = shuffled_forecast(mh, Zs[(d, h)], hk, d, k).astype(np.float32)
            for k in ks:
                r, _ = run_batched(envs, episodes, adaptive_policy(f"shuf{k}", a.lam, eta, sigma2, scale))
                res[(s, f"shuf{k}")] = r[["day", "start", "objective_bps"]]
            for d in days:
                for h in RH.HORIZONS:
                    for k in ks:
                        del data[d][f"rvf_shuf{k}_{h}"]
            print(f"  {s}: {ks.stop} of {a.shuffles} placebos done ({time.time() - t0:.0f} s)", flush=True)
        del data, envs, Zs, frames

    def col(n):
        return np.concatenate([res[(s, n)]["objective_bps"].to_numpy() for s in a.splits])
    day = np.concatenate([res[(s, "base")]["day"].to_numpy() for s in a.splits])
    b, h = col("base"), col("hawkes")
    real = h - b
    G = np.array([(col(f"shuf{k}") - b).mean() for k in range(a.shuffles)])
    avg = np.mean([col(f"shuf{k}") for k in range(a.shuffles)], axis=0)
    st_real = stat(real, day)
    st_avg = stat(h - avg, day)
    st_pl = stat(avg - b, day)
    p = (1 + int((G <= real.mean()).sum())) / (1 + a.shuffles)
    print(f"\n================ permutation test, lambda {a.lam:g}, splits {', '.join(a.splits)} "
          f"({len(b)} episodes, {len(np.unique(day))} days) ================")
    print(f"  real Hawkes minus standard forecast: {real.mean():+.4f} bps (t {st_real['t']:.2f}, days "
          f"[{st_real['ci_day_lo']:+.4f}, {st_real['ci_day_hi']:+.4f}], same sign on {st_real['days_same_sign']} of "
          f"{st_real['days']} days)")
    print(f"  {a.shuffles} placebos minus standard forecast: mean {G.mean():+.4f}, sd {G.std(ddof=1):.4f}, 5% / 50% / "
          f"95% quantiles {np.percentile(G, 5):+.4f} / {np.percentile(G, 50):+.4f} / {np.percentile(G, 95):+.4f}, "
          f"best {G.min():+.4f}; placebo of the test plans (shuf0) {G[0]:+.4f}")
    print(f"  placebos at least as good as the real forecast: {int((G <= real.mean()).sum())} of {a.shuffles}  ->  "
          f"PERMUTATION p = {p:.4f} (one-sided)")
    print(f"  real Hawkes minus the AVERAGE placebo, episode by episode: {st_avg['diff']:+.4f} bps (paired t "
          f"{st_avg['t']:.2f}, 95% CI [{st_avg['ci_lo']:+.4f}, {st_avg['ci_hi']:+.4f}], days [{st_avg['ci_day_lo']:+.4f}, "
          f"{st_avg['ci_day_hi']:+.4f}], same sign on {st_avg['days_same_sign']} of {st_avg['days']} days)")
    print(f"  average placebo minus standard forecast: {st_pl['diff']:+.4f} bps (t {st_pl['t']:.2f})")
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    stem = "placebo_permutation_" + "_".join(a.splits)
    pd.DataFrame([dict(comparison="real Hawkes - standard", **st_real),
                  dict(comparison="real Hawkes - average placebo", **st_avg),
                  dict(comparison="average placebo - standard", **st_pl),
                  dict(comparison="permutation", diff=real.mean(), p=p, episodes=len(b),
                       days=len(np.unique(day)))]).to_csv(out / f"{stem}_summary.csv", index=False)
    pd.DataFrame({"shuffle": range(a.shuffles), "gain_vs_standard": G}).to_csv(out / f"{stem}_shuffles.csv", index=False)
    print(f"\nFiles: {out / (stem + '_summary.csv')} (+ _shuffles); {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
