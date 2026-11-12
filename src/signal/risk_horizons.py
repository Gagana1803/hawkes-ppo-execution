r"""
risk_horizons.py  -  step 1 of the risk work: how good is the Hawkes VOLATILITY forecast at the horizons that
matter for execution, and the forecasts that the volatility-adaptive schedule (adaptive_ac.py) uses.

Target   realised variance of the mid over the next h seconds, per second:
             v_h(t) = (1/h) * sum_{s=t+1..t+h} r_s^2,  r_s = 1-s mid log return in bps
         for h = 10 s (one decision step: the risk the agent carries per step), 60 s and 300 s.
Model    OLS of log(v_h + c) on standardised inputs (HAR-style: volatility and activity inputs also in logs),
         fitted on TRAINING days only; forecast = exp(fit) x smearing factor - c (Duan), so it is unbiased for v_h.
           base     standard features + trade counts + realised volatility (the same inputs as risk_features.py)
           hawkes   base + every Hawkes feature (feature sets v1 and v2)
           hshuf    the hawkes model applied with the Hawkes inputs shuffled in time within each day (placebo:
                    same distribution, no information), as in the shuffled agents
           oracle   the realised future value itself (look-ahead; only as an upper bound on what perfect
                    volatility information could be worth)
Report   on the VALIDATION days (out of sample): R2 of v_h, QLIKE loss (the standard volatility-forecast loss),
         Diebold-Mariano t of hawkes against base on QLIKE and on squared error (Newey-West, h lags), and the
         correlation of the two forecasts. Test days are not scored here.
Output   columns rvf_<src>_<h> (forecast per-second variance, bps^2/s) and rvo_<h> (oracle) in every environment
         file data\processed\env\<market>\<date>.npz; results\signal\<market>_risk_horizons.json (fit quality,
         training means used by adaptive_ac.py to put every forecast on the same level as the calibration).

Run from the project folder (after risk_features.py / forecast_features.py; not while they run):
    python src\signal\risk_horizons.py --market binance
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
HORIZONS = (10, 60, 300)
BASE = ["tfi_1", "tfi_10", "tfi_60", "ofi_1", "ofi_10", "ofi_60", "qimb", "ret_1", "ret_10", "spread_bps",
        "n_10", "n_60", "rv_10", "rv_60"]
HAWKES = ["hawkes_net_1", "hawkes_net_10", "hawkes_imb", "hk_eta_buy", "hk_eta_sell", "hk_pend_buy", "hk_pend_sell",
          "hk_pend_net", "hk_fast_buy", "hk_fast_sell", "hk_surp_buy", "hk_surp_sell", "hk_surp_net", "hawkes_net_60",
          "hk_tot_10", "hk_tot_60", "hk_net1_resid", "hk_net10_resid", "hk_lam_tot", "hk_activity", "hk_cross_buy",
          "hk_cross_sell", "hk_branch_local"]
LOG_BASE = ["n_10", "n_60", "rv_10", "rv_60"]                 # also entered as log(1 + x)
LOG_HAWKES = ["hk_tot_10", "hk_tot_60", "hk_lam_tot", "hk_activity", "hk_fast_buy", "hk_fast_sell"]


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


def realised(f, h):
    """Per-second realised variance over (t, t+h] from the 1-s mid; NaN where the grid has a gap."""
    t, m = f["t_sec"].to_numpy(float), f["mid"].to_numpy(float)
    r = np.r_[np.diff(np.log(m)) * 1e4, np.nan]               # r[i] = return from t[i] to t[i+1]
    ok_step = np.r_[np.abs(np.diff(t) - 1.0) < 1e-6, False]
    r2 = np.where(ok_step & np.isfinite(r), r * r, np.nan)
    c = np.r_[0.0, np.cumsum(np.nan_to_num(r2))]
    bad = np.r_[0, np.cumsum(~np.isfinite(r2))]
    n = len(t)
    i = np.arange(n)
    j = np.minimum(i + h, n)
    s = (c[j] - c[i]) / h
    ok = (i + h <= n - 1) & (bad[j] - bad[i] == 0)
    return np.where(ok, s, np.nan)


def design(D, cols, logs):
    X = [D[c].to_numpy(float) for c in cols]
    X += [np.log1p(np.maximum(D[c].to_numpy(float), 0.0)) for c in logs]
    return np.column_stack(X)


class LogModel:
    def __init__(self, cols, logs, A, y, c):
        self.cols, self.logs, self.c = cols, [x for x in logs if x in A], c
        X = design(A, self.cols, self.logs)
        self.mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        Z = self.z(A)
        ok = np.isfinite(y)
        ly = np.log(y[ok] + c)
        self.beta = np.linalg.lstsq(np.c_[np.ones(ok.sum()), Z[ok]], ly, rcond=None)[0]
        fit = self.beta[0] + Z[ok] @ self.beta[1:]
        self.smear = float(np.mean(np.exp(ly - fit)))
        self.lo, self.hi = float(fit.min()), float(fit.max())   # forecasts stay within the training range

    def z(self, D):
        Z = (design(D, self.cols, self.logs) - self.mu) / self.sd
        return np.where(np.isfinite(Z), np.clip(Z, -10, 10), 0.0)

    def predict(self, D):
        g = np.clip(self.beta[0] + self.z(D) @ self.beta[1:], self.lo, self.hi)
        return np.maximum(np.exp(g) * self.smear - self.c, 1e-6 * self.c)


def shuffled(D, cols, day):
    """Hawkes inputs permuted in time within the day (fixed permutation per day, as in execution_env.py)."""
    D = D.copy()
    perm = np.random.default_rng(int(day.replace("-", ""))).permutation(len(D))
    for c in cols:
        if c in D:
            D[c] = D[c].to_numpy()[perm]
    return D


def qlike(y, f):
    q = y / f
    return q - np.log(np.maximum(q, 1e-12)) - 1


def main():
    ap = argparse.ArgumentParser(description="Volatility forecasts at 10 / 60 / 300 s (step 1 of the risk work)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    sig = ROOT / "data" / "processed" / "signal" / a.market
    env_dir = ROOT / "data" / "processed" / "env" / a.market
    sets = {s: ev.days(cfg, a.market, (s,), need_book=True) for s in ("train", "validation", "test", "test2", "test3", "test4")}
    frames = {}
    for s, ds in sets.items():
        for d in ds:
            p = sig / f"{d}.csv.gz"
            if not p.exists() or not (env_dir / f"{d}.npz").exists():
                continue
            head = pd.read_csv(p, nrows=0).columns
            if "mid" not in head or "hk_eta_buy" not in head:
                continue
            use = ["t_sec", "mid"] + [c for c in BASE + HAWKES if c in head]
            frames[d] = (s, pd.read_csv(p, usecols=use))
    base = [c for c in BASE if c in next(iter(frames.values()))[1]]
    hawk = base + [c for c in HAWKES if c in next(iter(frames.values()))[1]]
    hk_only = [c for c in hawk if c not in base]
    train = [d for d, (s, _) in frames.items() if s == "train"]
    val = [d for d, (s, _) in frames.items() if s == "validation"]
    A = pd.concat([frames[d][1] for d in train], ignore_index=True)
    V = pd.concat([frames[d][1] for d in val], ignore_index=True) if val else None
    t3 = [d for d, (s, _) in frames.items() if s == "test3"]
    T3 = pd.concat([frames[d][1] for d in t3], ignore_index=True) if t3 else None
    report = {"market": a.market, "train_days": train, "validation_days": val, "horizons": list(HORIZONS),
              "base_inputs": base, "hawkes_inputs": hawk, "train_mean": {}, "fit": {},
              "test3_days": t3, "fit_test3": {}}
    models = {}
    print(f"{a.market}: fitted on {len(train)} training days ({len(A):,} s), scored on {len(val)} validation days")
    for h in HORIZONS:
        yA = np.concatenate([realised(frames[d][1], h) for d in train])
        c = 0.01 * np.nanmean(yA)
        mb = LogModel(base, LOG_BASE, A, yA, c)
        mh = LogModel(hawk, LOG_BASE + LOG_HAWKES, A, yA, c)
        models[h] = (mb, mh)
        report["train_mean"][str(h)] = {"realised": float(np.nanmean(yA)),
                                        "base": float(np.mean(mb.predict(A)[np.isfinite(yA)])),
                                        "hawkes": float(np.mean(mh.predict(A)[np.isfinite(yA)]))}
        hs = np.concatenate([mh.predict(shuffled(frames[d][1], hk_only, d)) for d in train])
        report["train_mean"][str(h)]["hshuf"] = float(np.mean(hs[np.isfinite(yA)]))
        if V is not None:
            yV = np.concatenate([realised(frames[d][1], h) for d in val])
            fb, fh = mb.predict(V), mh.predict(V)
            fs = np.concatenate([mh.predict(shuffled(frames[d][1], hk_only, d)) for d in val])
            ok = np.isfinite(yV)
            y, fb, fh, fs = yV[ok], fb[ok], fh[ok], fs[ok]
            sst = np.sum((y - np.nanmean(yA)) ** 2)
            r2 = lambda f: 100 * (1 - np.sum((y - f) ** 2) / sst)
            qb, qh, qs = qlike(y, fb), qlike(y, fh), qlike(y, fs)
            dq, ds = qb - qh, (y - fb) ** 2 - (y - fh) ** 2
            tq = dq.mean() / np.sqrt(nw_tstat(dq, h) / len(dq))
            tse = ds.mean() / np.sqrt(nw_tstat(ds, h) / len(ds))
            fit = {"R2_base_%": r2(fb), "R2_hawkes_%": r2(fh), "R2_hshuf_%": r2(fs),
                   "QLIKE_base": float(qb.mean()), "QLIKE_hawkes": float(qh.mean()), "QLIKE_hshuf": float(qs.mean()),
                   "QLIKE_gain_%": float(100 * (qb.mean() - qh.mean()) / qb.mean()),
                   "DM_t_QLIKE_hawkes_vs_base": float(tq), "DM_t_sqerr_hawkes_vs_base": float(tse),
                   "corr_base_hawkes": float(np.corrcoef(fb, fh)[0, 1]),
                   "corr_log_base_hawkes": float(np.corrcoef(np.log(fb), np.log(fh))[0, 1])}
            report["fit"][str(h)] = fit
            print(f"  {h:>3d} s: R2 base {fit['R2_base_%']:.2f}% / Hawkes {fit['R2_hawkes_%']:.2f}% / shuffled "
                  f"{fit['R2_hshuf_%']:.2f}%;  QLIKE base {fit['QLIKE_base']:.4f} -> Hawkes {fit['QLIKE_hawkes']:.4f} "
                  f"({fit['QLIKE_gain_%']:+.1f}%, DM t {tq:.2f});  squared-error DM t {tse:.2f};  "
                  f"corr(log forecasts) {fit['corr_log_base_hawkes']:.3f}")
        if T3 is not None:                            # TEST_PLAN_3.md H7: the same scores on the third test's days
            yT = np.concatenate([realised(frames[d][1], h) for d in t3])
            fb, fh = mb.predict(T3), mh.predict(T3)
            fs = np.concatenate([mh.predict(shuffled(frames[d][1], hk_only, d)) for d in t3])
            ok = np.isfinite(yT)
            y, fb, fh, fs = yT[ok], fb[ok], fh[ok], fs[ok]
            sst = np.sum((y - np.nanmean(yA)) ** 2)
            r2 = lambda f: 100 * (1 - np.sum((y - f) ** 2) / sst)
            qb, qh, qs = qlike(y, fb), qlike(y, fh), qlike(y, fs)
            dq, ds = qb - qh, (y - fb) ** 2 - (y - fh) ** 2
            tq = dq.mean() / np.sqrt(nw_tstat(dq, h) / len(dq))
            tse = ds.mean() / np.sqrt(nw_tstat(ds, h) / len(ds))
            fit3 = {"R2_base_%": r2(fb), "R2_hawkes_%": r2(fh), "R2_hshuf_%": r2(fs),
                    "QLIKE_base": float(qb.mean()), "QLIKE_hawkes": float(qh.mean()), "QLIKE_hshuf": float(qs.mean()),
                    "QLIKE_gain_%": float(100 * (qb.mean() - qh.mean()) / qb.mean()),
                    "DM_t_QLIKE_hawkes_vs_base": float(tq), "DM_t_sqerr_hawkes_vs_base": float(tse)}
            report["fit_test3"][str(h)] = fit3
            print(f"  TEST_PLAN_3 H7, {h:>3d} s, third test's days: QLIKE base {fit3['QLIKE_base']:.4f} -> Hawkes "
                  f"{fit3['QLIKE_hawkes']:.4f} ({fit3['QLIKE_gain_%']:+.1f}%, DM t {tq:.2f}); R2 base "
                  f"{fit3['R2_base_%']:.2f}% / Hawkes {fit3['R2_hawkes_%']:.2f}%; squared-error DM t {tse:.2f}")
    n = 0
    for d, (s, f) in frames.items():
        p = env_dir / f"{d}.npz"
        z = dict(np.load(p))
        if len(z["fresh"]) != len(f):
            print(f"  {d}: environment file has a different length - skipped (rerun build_env_data.py)")
            continue
        fsh = shuffled(f, hk_only, d)
        for h, (mb, mh) in models.items():
            z[f"rvf_base_{h}"] = mb.predict(f).astype(np.float32)
            z[f"rvf_hawkes_{h}"] = mh.predict(f).astype(np.float32)
            z[f"rvf_hshuf_{h}"] = mh.predict(fsh).astype(np.float32)
            z[f"rvo_{h}"] = realised(f, h).astype(np.float32)
        tmp = p.with_name(p.stem + "_tmp.npz")
        np.savez_compressed(tmp, **z)
        safe_replace(tmp, p)
        n += 1
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    report["coef"] = {str(h): {"base": mb.beta.tolist(), "hawkes": mh.beta.tolist(), "smear_base": mb.smear,
                               "smear_hawkes": mh.smear, "c": mb.c} for h, (mb, mh) in models.items()}
    with open(out / f"{a.market}_risk_horizons.json", "w") as fo:
        json.dump(report, fo, indent=2)
    print(f"columns rvf_base/hawkes/hshuf_<h> and rvo_<h> (h = {', '.join(map(str, HORIZONS))} s) written to {n} "
          f"environment files; report results\\signal\\{a.market}_risk_horizons.json")


if __name__ == "__main__":
    main()
