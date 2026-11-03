r"""
forecast_features.py  -  condensed forecast inputs for the RL agents (version 5 design, fixed 31 Oct 2026).

Version 3 showed that six extra inputs cost an RL agent more than their information is worth. Here every
information set is condensed into ONE number: an OLS forecast of the mid return over the next H seconds
(default 60 s, the horizon the rule-based strategy chose on training days), fitted on TRAINING days only, in
units of its training-day standard deviation. Every agent then sees the 7 standard inputs plus exactly one
forecast, so the learning cost is identical and only the information differs:
    fc60_base      forecast from the standard features
    fc60_plus      standard + the simple features of PPO+ (same number as the Hawkes features)
    fc60_hawkes    standard + the Hawkes features selected by the gate
    fc60_shuffled  standard + the Hawkes features shuffled in time within each day (same per-day permutation
                   as the shuffled agent), fitted and applied shuffled
Inputs are clipped to the 1st-99th percentile and standardised with training-day statistics (as the agents
see them); missing values count as 0 (the training mean). Written as new columns into the environment files
data\processed\env\<market>\<date>.npz of all days present (train, validation, test); nothing is fitted on
validation or test days.

Run from the project folder (after build_env_data.py):
    python src\signal\forecast_features.py --market binance
Outputs: the four columns in every env file; results\signal\<market>_forecast_features.json (coefficients,
training R2 per set).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for sub in ("data", "env"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
from execution_env import feature_names  # noqa: E402

ROOT = ev.ROOT


def safe_replace(src, dst, tries=30):
    """os.replace that waits while Windows (e.g. a virus scanner looking at the new file) still holds it."""
    import gc
    import time as _time
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            gc.collect()
            _time.sleep(1.0)
PLUS_POOL = ["ofi_60", "tfi_60", "rv_60", "n_60", "rv_10", "n_10"]


def mid(a):
    return 0.5 * (a["bid_px"][:, 0].astype(float) + a["ask_px"][:, 0].astype(float))


def shuffled(a, cols, day):
    perm = np.random.default_rng(int(day.replace("-", ""))).permutation(len(a["t_sec"]))
    out = dict(a)
    for c in cols:
        out[c] = a[c][perm]
    return out


def stats_of(train, cols):
    st = {}
    for c in cols:
        x = np.concatenate([d[c][np.isfinite(d[c])] for d in train.values()]).astype(float)
        lo, hi = np.percentile(x, [1, 99])
        x = np.clip(x, lo, hi)
        st[c] = (float(x.mean()), float(x.std() or 1.0), float(lo), float(hi))
    return st


def design(a, cols, st):
    X = np.empty((len(a["t_sec"]), len(cols)))
    for j, c in enumerate(cols):
        m, s, lo, hi = st[c]
        x = np.clip(a[c].astype(float), lo, hi)
        X[:, j] = np.where(np.isfinite(x), (x - m) / s, 0.0)
    return np.c_[np.ones(len(X)), X]


def main():
    ap = argparse.ArgumentParser(description="Condensed forecast features for the RL agents")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--feature-horizon", type=int, default=10, choices=[1, 10])
    a = ap.parse_args()
    cfg = ev.load_config()
    folder = ROOT / "data" / "processed" / "env" / a.market
    files = sorted(q for q in folder.glob("*.npz") if not q.stem.endswith("_tmp"))
    train_days = set(ev.days(cfg, a.market, ("train",), need_book=True))
    data = {f.stem: dict(np.load(f)) for f in files}
    train = {d: v for d, v in data.items() if d in train_days}
    if not train:
        sys.exit("no training-day environment files - run build_env_data.py first")
    sel = json.load(open(ROOT / "results" / "signal" / f"{a.market}_gate_v2_selected.json"))["selected"]
    base = feature_names(a.feature_horizon)[0]
    sets = {"base": base, "plus": base + PLUS_POOL[:len(sel)], "hawkes": base + sel, "shuffled": base + sel}
    st = stats_of(train, sorted(set(sum(sets.values(), []))))
    H = a.horizon
    report = {"horizon_s": H, "train_days": sorted(train), "hawkes_features": sel, "sets": {}}
    fitted = {}
    for name, cols in sets.items():
        Xs, ys = [], []
        for d, arr in train.items():
            arr2 = shuffled(arr, sel, d) if name == "shuffled" else arr
            m = mid(arr2)
            idx = np.arange(0, len(m) - H)
            y = (m[idx + H] / m[idx] - 1) * 1e4
            ok = np.isfinite(y) & (arr2["fresh"][idx] == 1) & (arr2["fresh"][idx + H] == 1)
            Xs.append(design(arr2, cols, st)[idx[ok]])
            ys.append(y[ok])
        X, y = np.vstack(Xs), np.concatenate(ys)
        lo, hi = np.percentile(y, [0.5, 99.5])
        y = np.clip(y, lo, hi)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        f = X @ beta
        sd = float(f.std()) or 1.0
        fitted[name] = (cols, beta, sd)
        report["sets"][name] = {"features": cols, "coef": beta.tolist(), "forecast_sd_bps": sd,
                                "train_R2_%": 100 * float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))}
        print(f"  {name:9s}: {len(cols)} inputs, training R2 {report['sets'][name]['train_R2_%']:.3f}%, "
              f"forecast sd {sd:.3f} bps")
    for f in files:
        arr = data[f.stem]
        for name, (cols, beta, sd) in fitted.items():
            arr2 = shuffled(arr, sel, f.stem) if name == "shuffled" else arr
            arr[f"fc{H}_{name}"] = (design(arr2, cols, st) @ beta / sd).astype(np.float32)
        tmp = f.with_name(f.stem + "_tmp.npz")          # write to a temporary file, then replace
        np.savez_compressed(tmp, **arr)
        safe_replace(tmp, f)
        print(f"  {f.stem}: forecast columns written")
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.market}_forecast_features.json", "w") as fo:
        json.dump(report, fo, indent=2)
    print(f"Columns fc{H}_base, fc{H}_plus, fc{H}_hawkes, fc{H}_shuffled in {len(files)} files; "
          f"report {out / (a.market + '_forecast_features.json')}")


if __name__ == "__main__":
    main()
