r"""
hawkes_gate_v2.py  -  tracker task 3.5 (gate): which v2 Hawkes features carry information the standard
features do not have? Selection is done HERE, by forecasting tests, never by RL results.

Fit on training days, score on validation days (test days are not touched). For each candidate feature f
and each execution-relevant target, compare OLS forecasts with the standard features alone and with f added:
out-of-sample R2 gain and a Diebold-Mariano test (Newey-West). Targets:
    fut_ret_10, fut_ret_30, fut_ret_60   mid return over the next 10 / 30 / 60 s (bps)   <- selection
    fut_absret_60                        size of the next-60-s move (bps), a risk / volatility target
    fut_flow_10                          net market-order flow over the next 10 s
    absret_60_vs_vol                     fut_absret_60 again, baseline + activity / realised-volatility features
Pre-agreed selection rule: a feature is selected if DM t > 2 and R2 gain > 0 for at least one RETURN
target; selected features are ranked by their largest DM t; a feature correlated > 0.9 (training days)
with one already selected is skipped; at most 6 are kept. If none passes, the gate is failed: the Hawkes
information adds nothing beyond standard features for execution timing (decision rule of Table 6.4).

Economic test (reversal): after a large 10-s move (top 10% of |ret_10|), how much of it reverses over the
next 60 s, depending on whether the move came with a cascade (high endogenous share on the moving side)
or with outside pressure (low endogenous share)? Reversal = -sign(ret_10) x fut_ret_60, in bps.

Run from the project folder, after hawkes_features_v2.py:
    python src\signal\hawkes_gate_v2.py --market binance
    python src\signal\hawkes_gate_v2.py --market iex
Outputs: results\signal\<market>_gate_v2.csv, <market>_gate_v2_selected.json, <market>_reversal.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
from hawkes_signal import nw_tstat  # noqa: E402

ROOT = ev.ROOT
BASE = ["tfi_1", "tfi_10", "tfi_60", "ofi_1", "ofi_10", "ofi_60", "qimb", "ret_1", "ret_10", "spread_bps"]
CANDIDATES = ["hawkes_net_1", "hawkes_net_10", "hawkes_imb",                         # v1 (for reference)
              "hk_eta_buy", "hk_eta_sell", "hk_pend_buy", "hk_pend_sell", "hk_pend_net", "hk_fast_buy",
              "hk_fast_sell", "hk_surp_buy", "hk_surp_sell", "hk_surp_net", "hawkes_net_60", "hk_tot_10",
              "hk_tot_60", "hk_net1_resid", "hk_net10_resid", "hk_lam_tot", "hk_activity", "hk_cross_buy",
              "hk_cross_sell", "hk_branch_local"]
RET_TARGETS = ["fut_ret_10", "fut_ret_30", "fut_ret_60"]
OTHER_TARGETS = ["fut_absret_60", "fut_flow_10"]
MAX_SELECTED, DM_MIN, CORR_MAX = 6, 2.0, 0.9


def load(cfg, market, sets):
    sig = ROOT / "data" / "processed" / "signal" / market
    out = []
    for d in ev.days(cfg, market, sets, need_book=True):
        p = sig / f"{d}.csv.gz"
        if not p.exists():
            continue
        f = pd.read_csv(p)
        if "mid" not in f or "hk_eta_buy" not in f:
            continue
        m = f["mid"].to_numpy(float)
        t = f["t_sec"].to_numpy(float)
        for h in (10, 30, 60):
            j = np.searchsorted(t, t + h)
            ok = (j < len(t)) & (np.abs(t[np.minimum(j, len(t) - 1)] - t - h) < 0.5)
            fut = np.where(ok, m[np.minimum(j, len(t) - 1)], np.nan)
            f[f"fut_ret_{h}"] = (fut / m - 1) * 1e4
        f["fut_absret_60"] = f["fut_ret_60"].abs()
        f["day"] = d
        out.append(f)
    return pd.concat(out, ignore_index=True) if out else None


def ols_oos(A, B, X, y):
    mu, sd = A[X].mean(), A[X].std().replace(0, 1)
    Xa = np.c_[np.ones(len(A)), ((A[X] - mu) / sd).to_numpy()]
    Xb = np.c_[np.ones(len(B)), ((B[X] - mu) / sd).to_numpy()]
    beta = np.linalg.lstsq(Xa, A[y].to_numpy(), rcond=None)[0]
    return B[y].to_numpy() - Xb @ beta


def compare(A, B, base, extra, y, lag):
    cols = base + extra + [y]
    A_, B_ = A[cols].dropna(), B[cols].dropna()
    if len(A_) < 200 or len(B_) < 200:
        return None
    e0, e1 = ols_oos(A_, B_, base, y), ols_oos(A_, B_, base + extra, y)
    sst = np.sum((B_[y] - A_[y].mean()) ** 2)
    d = e0 ** 2 - e1 ** 2
    se = np.sqrt(nw_tstat(d, lag) / len(d))
    return {"R2_base_%": 100 * (1 - np.sum(e0 ** 2) / sst), "R2_with_%": 100 * (1 - np.sum(e1 ** 2) / sst),
            "R2_gain_pts": 100 * (np.sum(e0 ** 2) - np.sum(e1 ** 2)) / sst,
            "DM_t": d.mean() / se if se > 0 else np.nan, "n_test": len(B_)}


def main():
    ap = argparse.ArgumentParser(description="Gate for the v2 Hawkes features (task 3.5)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    A, B = load(cfg, a.market, ("train",)), load(cfg, a.market, ("validation",))
    if A is None or B is None:
        sys.exit("signal files with v2 features missing - run hawkes_signal.py and hawkes_features_v2.py first")
    base = [c for c in BASE if c in A]
    cands = [c for c in CANDIDATES if c in A]
    print(f"{a.market}: fit on {A['day'].nunique()} training days ({len(A):,} s), "
          f"score on {B['day'].nunique()} validation days ({len(B):,} s); {len(cands)} candidates")
    rows = []
    for c in cands + ["ALL v2"]:
        extra = [x for x in cands if x not in ("hawkes_net_1", "hawkes_net_10", "hawkes_imb")] if c == "ALL v2" else [c]
        for y in RET_TARGETS + OTHER_TARGETS:
            lag = int(y.rsplit("_", 1)[1])
            r = compare(A, B, base, extra, y, lag)
            if r:
                rows.append({"feature": c, "target": y, **r})
    # volatility target against a fairer baseline: standard features + simple activity / realised-volatility
    # measures (n_10, n_60, rv_10, rv_60). A Hawkes gain here is information beyond "recent activity is high".
    base_vol = base + [c for c in ("n_10", "n_60", "rv_10", "rv_60") if c in A]
    if len(base_vol) > len(base):
        for c in cands + ["ALL v2"]:
            extra = [x for x in cands if x not in ("hawkes_net_1", "hawkes_net_10", "hawkes_imb")] if c == "ALL v2" else [c]
            r = compare(A, B, base_vol, extra, "fut_absret_60", 60)
            if r:
                rows.append({"feature": c, "target": "absret_60_vs_vol", **r})
    res = pd.DataFrame(rows)
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"{a.market}_gate_v2.csv", index=False)

    # ---------------- selection (pre-agreed rule) ----------------
    # the raw v1 forecasts are reported for reference but not selectable: their residualised versions carry the
    # same information beyond the standard features and are decorrelated from them (better agent inputs)
    ret = res[res.target.isin(RET_TARGETS) & ~res.feature.isin(["ALL v2", "hawkes_net_1", "hawkes_net_10"])]
    passed = ret[(ret.DM_t > DM_MIN) & (ret.R2_gain_pts > 0)].groupby("feature")["DM_t"].max().sort_values(ascending=False)
    corr = A[cands].corr().abs()
    selected = []
    for f in passed.index:
        if all(corr.loc[f, s] <= CORR_MAX for s in selected):
            selected.append(f)
        if len(selected) == MAX_SELECTED:
            break
    with open(out / f"{a.market}_gate_v2_selected.json", "w") as fo:
        json.dump({"selected": selected, "rule": f"DM t > {DM_MIN} and R2 gain > 0 on a return target; "
                   f"|corr| <= {CORR_MAX}; at most {MAX_SELECTED}", "passed": passed.round(3).to_dict()}, fo, indent=2)

    # ---------------- reversal after large moves ----------------
    rev_rows = []
    for name, D in (("training", A), ("validation", B)):
        D = D.dropna(subset=["ret_10", "fut_ret_60", "hk_eta_buy", "hk_eta_sell"])
        thr = np.nanpercentile(np.abs(A["ret_10"]), 90)
        big = D[np.abs(D["ret_10"]) >= thr].copy()
        if len(big) < 50:
            continue
        big["reversal_bps"] = -np.sign(big["ret_10"]) * big["fut_ret_60"]
        big["eta_moving_side"] = np.where(big["ret_10"] > 0, big["hk_eta_buy"], big["hk_eta_sell"])
        big["group"] = pd.qcut(big["eta_moving_side"], 3, labels=["low (outside pressure)", "middle", "high (cascade)"])
        for g, x in big.groupby("group", observed=True):
            rv = x["reversal_bps"]
            rev_rows.append({"days": name, "endogenous share of the move": g, "moves": len(x),
                             "mean reversal over 60 s (bps)": rv.mean(), "t": rv.mean() / (rv.std() / np.sqrt(len(rv))),
                             "mean |move| (bps)": x["ret_10"].abs().mean()})
        hi = big[big.group == "high (cascade)"]["reversal_bps"]
        lo = big[big.group == "low (outside pressure)"]["reversal_bps"]
        tt = stats.ttest_ind(hi, lo, equal_var=False)
        rev_rows.append({"days": name, "endogenous share of the move": "high minus low", "moves": len(hi) + len(lo),
                         "mean reversal over 60 s (bps)": hi.mean() - lo.mean(), "t": tt.statistic})
    rev = pd.DataFrame(rev_rows)
    rev.to_csv(out / f"{a.market}_reversal.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n================ incremental out-of-sample value beyond the standard features (validation days) ================")
    piv = res.pivot_table(index="feature", columns="target", values="DM_t").reindex(cands + ["ALL v2"])
    gain = res.pivot_table(index="feature", columns="target", values="R2_gain_pts").reindex(cands + ["ALL v2"])
    print("Diebold-Mariano t (positive = the feature improves forecasts; > 2 = significant):")
    cols = RET_TARGETS + OTHER_TARGETS + [c for c in ["absret_60_vs_vol"] if c in piv]
    print(piv[cols].round(2).to_string())
    print("\nR2 gain (percentage points):")
    print(gain[cols].round(3).to_string())
    if "absret_60_vs_vol" in cols:
        print("(absret_60_vs_vol = size of the next-60-s move, baseline also contains n_10, n_60, rv_10, rv_60)")
    print(f"\nGATE 3.5: {len(passed)} feature(s) pass; selected for the agent: {selected if selected else 'NONE (gate failed)'}")
    if len(rev):
        print("\n================ reversal after large 10-s moves (top 10%) ================")
        print(rev.round(3).to_string(index=False))
    print(f"\nFiles in {out}")


if __name__ == "__main__":
    main()
