r"""
risk_features.py  -  one condensed risk feature per agent: a forecast of the size of the next 60-s price move.

Version 3 gave the agent six raw Hawkes features, and every extra input cost it about 0.1 bps of learning. The
Hawkes information that is clearly unique is about RISK (move size), not direction (gate, task 3.5: +0.9 R2 points
beyond trade counts and realised volatility, BTC and AAPL). Here that information is condensed into ONE number,
and the control agent gets one number too, so the learning cost is the same and only the information differs:

    risk_base_60     OLS forecast of |mid return over the next 60 s| (bps) from the standard features plus
                     trade counts and realised volatility (n_10, n_60, rv_10, rv_60)
    risk_hawkes_60   the same regression plus the Hawkes features (feature sets v1 and v2)

Both are fitted on TRAINING days only (standardised with training-day means and SDs; missing inputs = training mean)
and computed for every second of every day (train, validation, test) from past information only.
The script reports the out-of-sample forecast quality on validation days (R2, Diebold-Mariano t of
risk_hawkes_60 against risk_base_60). It writes the two columns into the signal files and into the
environment files (data\processed\env\<market>\<date>.npz), so build_env_data.py need not be rerun.

Run from the project folder (after hawkes_features_v2.py and build_env_data.py):
    python src\signal\risk_features.py --market binance
Outputs: the two columns; results\signal\<market>_risk_features.json (coefficients, fit quality)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
from hawkes_signal import nw_tstat  # noqa: E402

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
BASE = ["tfi_1", "tfi_10", "tfi_60", "ofi_1", "ofi_10", "ofi_60", "qimb", "ret_1", "ret_10", "spread_bps",
        "n_10", "n_60", "rv_10", "rv_60"]
HAWKES = ["hawkes_net_1", "hawkes_net_10", "hawkes_imb", "hk_eta_buy", "hk_eta_sell", "hk_pend_buy", "hk_pend_sell",
          "hk_pend_net", "hk_fast_buy", "hk_fast_sell", "hk_surp_buy", "hk_surp_sell", "hk_surp_net", "hawkes_net_60",
          "hk_tot_10", "hk_tot_60", "hk_net1_resid", "hk_net10_resid", "hk_lam_tot", "hk_activity", "hk_cross_buy",
          "hk_cross_sell", "hk_branch_local"]
H = 60


def target(f):
    m, t = f["mid"].to_numpy(float), f["t_sec"].to_numpy(float)
    j = np.searchsorted(t, t + H)
    jj = np.minimum(j, len(t) - 1)
    ok = (j < len(t)) & (np.abs(t[jj] - t - H) < 0.5)
    return np.abs(np.where(ok, m[jj], np.nan) / m - 1) * 1e4


class Model:
    def __init__(self, cols, A):
        self.cols = cols
        X = A[cols].to_numpy(float)
        self.mu = np.nanmean(X, axis=0)
        sd = np.nanstd(X, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = self.z(A)
        y = A["_y"].to_numpy(float)
        ok = np.isfinite(y)
        lo, hi = np.percentile(y[ok], [0.5, 99.5])
        self.beta = np.linalg.lstsq(np.c_[np.ones(ok.sum()), Z[ok]], np.clip(y[ok], lo, hi), rcond=None)[0]

    def z(self, D):
        X = D[self.cols].to_numpy(float)
        Z = (X - self.mu) / self.sd
        return np.where(np.isfinite(Z), np.clip(Z, -10, 10), 0.0)

    def predict(self, D):
        return self.beta[0] + self.z(D) @ self.beta[1:]


def main():
    ap = argparse.ArgumentParser(description="Condensed risk features (one number per agent)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    sig = ROOT / "data" / "processed" / "signal" / a.market
    env_dir = ROOT / "data" / "processed" / "env" / a.market
    days = {s: [d for d in ev.days(cfg, a.market, (s,), need_book=True) if (sig / f"{d}.csv.gz").exists()]
            for s in ("train", "validation", "test", "test2", "test3", "test4")}
    frames = {}
    for s, ds in days.items():
        for d in ds:
            f = pd.read_csv(sig / f"{d}.csv.gz")
            if "mid" not in f or "hk_eta_buy" not in f:
                continue
            f["_y"] = target(f)
            frames[d] = (s, f)
    A = pd.concat([f for s, f in frames.values() if s == "train"], ignore_index=True)
    def fit_quality(D):
        y = D["_y"].to_numpy(float)
        ok = np.isfinite(y)
        e0, e1 = y[ok] - mb.predict(D)[ok], y[ok] - mh.predict(D)[ok]
        sst = np.sum((y[ok] - A["_y"].mean()) ** 2)
        dl = e0 ** 2 - e1 ** 2
        se = np.sqrt(nw_tstat(dl, H) / len(dl))
        return {"seconds": int(ok.sum()), "R2_base_%": 100 * (1 - np.sum(e0 ** 2) / sst),
                "R2_hawkes_%": 100 * (1 - np.sum(e1 ** 2) / sst), "R2_gain_pts": 100 * (np.sum(e0 ** 2) - np.sum(e1 ** 2)) / sst,
                "DM_t_hawkes_vs_base": float(dl.mean() / se) if se > 0 else None,
                "corr_between_forecasts": float(np.corrcoef(mb.predict(D)[ok], mh.predict(D)[ok])[0, 1])}

    B = [f for s, f in frames.values() if s == "validation"]
    B = pd.concat(B, ignore_index=True) if B else None
    base = [c for c in BASE if c in A]
    hawk = base + [c for c in HAWKES if c in A]
    mb, mh = Model(base, A), Model(hawk, A)
    report = {"market": a.market, "target": f"|mid return over the next {H} s| (bps)", "train_days": days["train"],
              "base_inputs": base, "hawkes_inputs": hawk}
    if B is not None:
        y = B["_y"].to_numpy(float)
        ok = np.isfinite(y)
        e0, e1 = y[ok] - mb.predict(B)[ok], y[ok] - mh.predict(B)[ok]
        sst = np.sum((y[ok] - A["_y"].mean()) ** 2)
        dl = e0 ** 2 - e1 ** 2
        se = np.sqrt(nw_tstat(dl, H) / len(dl))
        report.update({"validation_days": days["validation"],
                       "R2_base_%": 100 * (1 - np.sum(e0 ** 2) / sst), "R2_hawkes_%": 100 * (1 - np.sum(e1 ** 2) / sst),
                       "R2_gain_pts": 100 * (np.sum(e0 ** 2) - np.sum(e1 ** 2)) / sst,
                       "DM_t_hawkes_vs_base": float(dl.mean() / se) if se > 0 else None,
                       "corr_between_forecasts": float(np.corrcoef(mb.predict(B)[ok], mh.predict(B)[ok])[0, 1])})
    C = [f for s, f in frames.values() if s == "test2"]
    if C:                                              # TEST_PLAN_2.md, H8 (models fitted on training days only)
        report["test2"] = dict(fit_quality(pd.concat(C, ignore_index=True)), days=days["test2"])
    C3 = [f for s, f in frames.values() if s == "test3"]
    if C3:                                             # third test's days: not a hypothesis of TEST_PLAN_3 (exploratory)
        report["test3"] = dict(fit_quality(pd.concat(C3, ignore_index=True)), days=days["test3"])
    report["coef_base"] = dict(zip(["const"] + base, map(float, mb.beta)))
    report["coef_hawkes"] = dict(zip(["const"] + hawk, map(float, mh.beta)))
    n_env = 0
    for d, (s, f) in frames.items():
        f = f.drop(columns=["_y"])
        f["risk_base_60"] = mb.predict(f).astype(np.float32)
        f["risk_hawkes_60"] = mh.predict(f).astype(np.float32)
        tmp = sig / f"{d}.csv.gz.tmp"                      # write to a temporary file, then replace: an
        f.to_csv(tmp, index=False, compression="gzip", float_format="%.10g")  # interruption never damages a file
        safe_replace(tmp, sig / f"{d}.csv.gz")
        p = env_dir / f"{d}.npz"
        if p.exists():
            z = dict(np.load(p))
            if len(z["fresh"]) != len(f):
                print(f"  {d}: environment file has a different length - rerun build_env_data.py")
                continue
            z["risk_base_60"] = f["risk_base_60"].to_numpy(np.float32)
            z["risk_hawkes_60"] = f["risk_hawkes_60"].to_numpy(np.float32)
            tmpz = p.with_name(p.stem + "_tmp.npz")
            np.savez_compressed(tmpz, **z)
            safe_replace(tmpz, p)
            n_env += 1
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{a.market}_risk_features.json", "w") as fo:
        json.dump(report, fo, indent=2)
    print(f"{a.market}: fitted on {len(days['train'])} training days ({len(A):,} s); "
          f"{len(base)} base inputs, {len(hawk)} with Hawkes")
    if B is not None:
        print(f"validation days ({len(B):,} s): R2 base {report['R2_base_%']:.2f}%, with Hawkes {report['R2_hawkes_%']:.2f}% "
              f"(gain {report['R2_gain_pts']:+.2f} pts, DM t {report['DM_t_hawkes_vs_base']:.2f}); "
              f"correlation of the two forecasts {report['corr_between_forecasts']:.3f}")
    if C:
        q = report["test2"]
        print(f"FRESH DAYS (TEST_PLAN_2 H8, {len(days['test2'])} days, {q['seconds']:,} s): R2 base {q['R2_base_%']:.2f}%, "
              f"with Hawkes {q['R2_hawkes_%']:.2f}% (gain {q['R2_gain_pts']:+.2f} pts, DM t {q['DM_t_hawkes_vs_base']:.2f})")
    if C3:
        q = report["test3"]
        print(f"third test's days (exploratory, {len(days['test3'])} days, {q['seconds']:,} s): R2 base {q['R2_base_%']:.2f}%, "
              f"with Hawkes {q['R2_hawkes_%']:.2f}% (gain {q['R2_gain_pts']:+.2f} pts, DM t {q['DM_t_hawkes_vs_base']:.2f})")
    print(f"columns risk_base_60, risk_hawkes_60 written to {len(frames)} signal files and {n_env} environment files")


if __name__ == "__main__":
    main()
