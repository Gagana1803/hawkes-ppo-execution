r"""
reversal_analysis.py  -  do price moves driven by self-exciting order flow (cascades) persist, and moves
driven by outside pressure revert? The rigorous version of the reversal table of hawkes_gate_v2.py.

Events: seconds where the absolute 10-s mid return |ret_10| is in the top 10% (threshold from training
days). Events are de-clustered: after an event, the next one may start only after the full outcome window
(no overlapping outcomes, so events are close to independent).
For each event: direction dir = sign(ret_10); outcome = reversal over the next h seconds,
    rev_h = -dir * (mid[t+h] / mid[t] - 1) * 1e4  (bps; > 0 = the move reverts, < 0 = it continues)
Explanatory variable: endogenous share of the side that moved the price (hk_eta_buy for up-moves,
hk_eta_sell for down-moves), standardised (z), from the Hawkes model fitted on training days, past events only.
Controls (all measured before or at t): log size of the move, realised volatility over the previous 60 s,
log number of market orders over the previous 60 s, bid-ask spread, hour-of-day dummies, day fixed effects.
Regressions:
    (1) rev_h ~ eta_z
    (2) + log|move| + rv_60 + log(1+n_60) + spread
    (3) + hour dummies + day fixed effects
Standard errors: Newey-West (HAC, events in time order) and clustered by day (t with days-1 degrees of freedom;
only reported with at least 8 days, e.g. not for the 3-4 validation days alone).
Non-parametric check: high-minus-low endogeneity tercile difference WITHIN each quintile of move size.
Event study: average signed price path dir * (mid[t+tau]/mid[t] - 1), tau = -30..120 s, by endogeneity tercile.

Run from the project folder (after hawkes_features_v2.py):
    python src\signal\reversal_analysis.py --market binance
    python src\signal\reversal_analysis.py --market iex
    python src\signal\reversal_analysis.py --market binance --sets train test --tag _test   (Phase 7: test days)
Outputs: results\signal\<market>_reversal_regressions.csv, _reversal_by_size.csv, _event_study.csv,
         results\figures\reversal_<market>.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import events as ev  # noqa: E402

ROOT = ev.ROOT
HORIZONS = (10, 30, 60, 120)
TAUS = np.arange(-30, 121, 2)
MIN_CLUSTERS = 8          # day-clustered errors only with at least this many days


def future_mid(t, m, h):
    j = np.searchsorted(t, t + h)
    jj = np.minimum(j, len(t) - 1)
    ok = (j < len(t)) & (np.abs(t[jj] - t - h) < 0.5)
    return np.where(ok, m[jj], np.nan)


def day_events(f, thr, gap):
    t, m = f["t_sec"].to_numpy(float), f["mid"].to_numpy(float)
    r10 = f["ret_10"].to_numpy(float)
    cand = np.where(np.isfinite(r10) & (np.abs(r10) >= thr))[0]
    keep, nxt = [], -np.inf
    for i in cand:                                              # de-cluster: no overlapping outcome windows
        if t[i] >= nxt:
            keep.append(i)
            nxt = t[i] + gap
    keep = np.array(keep, int)
    if not len(keep):
        return None, None
    dirn = np.sign(r10[keep])
    out = pd.DataFrame({"t_sec": t[keep], "dir": dirn, "move": np.abs(r10[keep])})
    for h in HORIZONS:
        fm = future_mid(t, m, h)[keep]
        out[f"rev_{h}"] = -dirn * (fm / m[keep] - 1) * 1e4
    up = dirn > 0
    out["eta_moving"] = np.where(up, f["hk_eta_buy"].to_numpy(float)[keep], f["hk_eta_sell"].to_numpy(float)[keep])
    out["eta_other"] = np.where(up, f["hk_eta_sell"].to_numpy(float)[keep], f["hk_eta_buy"].to_numpy(float)[keep])
    for c in ("rv_60", "n_60", "spread_bps", "hk_branch_local"):
        out[c] = f[c].to_numpy(float)[keep] if c in f else np.nan
    path = np.full((len(keep), len(TAUS)), np.nan)              # event study
    for k, tau in enumerate(TAUS):
        path[:, k] = dirn * (future_mid(t, m, tau)[keep] / m[keep] - 1) * 1e4
    return out, path


def load(cfg, market, sets):
    sig = ROOT / "data" / "processed" / "signal" / market
    out = {}
    for s in sets:
        for d in ev.days(cfg, market, (s,), need_book=True):
            p = sig / f"{d}.csv.gz"
            if p.exists():
                f = pd.read_csv(p)
                if "hk_eta_buy" in f:
                    out[d] = (s, f)
    return out


def ols(y, X, names, groups, order, lags):
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X, groups, order = y[ok], X[ok], groups[ok], order[ok]
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    srt = np.argsort(order)                                     # Newey-West in time order
    Z = Xu[srt]
    S = Z.T @ Z
    for L in range(1, lags + 1):
        G = Z[L:].T @ Z[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    V_hac = XtX_inv @ S @ XtX_inv * n / (n - k)
    gs = np.unique(groups)                                      # clustered by day
    Sc = np.zeros((k, k))
    for g in gs:
        s_ = Xu[groups == g].sum(axis=0)
        Sc += np.outer(s_, s_)
    G_ = len(gs)
    V_cl = XtX_inv @ Sc @ XtX_inv * G_ / max(G_ - 1, 1) * (n - 1) / (n - k)
    r2 = 1 - np.sum(u ** 2) / np.sum((y - y.mean()) ** 2)
    res = {}
    for j, nm in enumerate(names):
        se_h = np.sqrt(V_hac[j, j])
        se_c = np.sqrt(V_cl[j, j]) if G_ >= MIN_CLUSTERS else np.nan     # too few days: not reliable
        res[nm] = {"coef": b[j], "se_hac": se_h, "t_hac": b[j] / se_h, "se_day": se_c, "t_day": b[j] / se_c,
                   "p_day": 2 * stats.t.sf(abs(b[j] / se_c), G_ - 1) if np.isfinite(se_c) else np.nan}
    return res, n, r2, G_


def main():
    ap = argparse.ArgumentParser(description="Reversal after large moves: cascades vs outside pressure")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="*", default=["train", "validation"])
    ap.add_argument("--quantile", type=float, default=90.0)
    ap.add_argument("--hac-lags", type=int, default=5)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. _test")
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    data = load(cfg, a.market, a.sets)
    if not data:
        sys.exit("no signal files with v2 features - run hawkes_features_v2.py first")
    train_r10 = np.concatenate([np.abs(f["ret_10"].to_numpy(float)) for s, f in data.values() if s == "train"])
    thr = np.nanpercentile(train_r10, a.quantile)
    gap = 10 + max(HORIZONS)
    evs, paths = [], []
    for d, (s, f) in data.items():
        e, p = day_events(f, thr, gap)
        if e is None:
            continue
        e["day"], e["set"] = d, s
        e["hour"] = (e["t_sec"] // 3600).astype(int) % 24
        evs.append(e)
        paths.append(p)
    E = pd.concat(evs, ignore_index=True)
    P = np.vstack(paths)
    mu, sd = E.loc[E.set == "train", "eta_moving"].mean(), E.loc[E.set == "train", "eta_moving"].std()
    E["eta_z"] = (E["eta_moving"] - mu) / sd
    E["log_move"] = np.log(E["move"])
    E["log_n60"] = np.log1p(E["n_60"])
    E["order"] = pd.factorize(E["day"], sort=True)[0] * 1e6 + E["t_sec"]
    print(f"{a.market}: {len(E):,} de-clustered events (|ret_10| >= {thr:.2f} bps, top {100 - a.quantile:g}% of "
          f"training seconds) on {E.day.nunique()} days ({', '.join(f'{k} {v}' for k, v in E.set.value_counts().items())}); "
          f"mean |move| {E.move.mean():.2f} bps")

    # ---------------- regressions ----------------
    rows = []
    hours = sorted(E.hour.unique())[1:]
    days = sorted(E.day.unique())[1:]
    for sample in ["all"] + list(a.sets):
        D = E if sample == "all" else E[E.set == sample]
        if len(D) < 100:
            continue
        g = D["day"].to_numpy()
        for h in HORIZONS:
            y = D[f"rev_{h}"].to_numpy(float)
            specs = {
                "(1) eta only": ["eta_z"],
                "(2) + move, volatility, activity, spread": ["eta_z", "log_move", "rv_60", "log_n60", "spread_bps"],
                "(3) + hour and day fixed effects": ["eta_z", "log_move", "rv_60", "log_n60", "spread_bps"],
            }
            for spec, cols in specs.items():
                X = [np.ones(len(D))] + [D[c].to_numpy(float) for c in cols]
                names = ["const"] + cols
                if spec.startswith("(3)"):
                    X += [(D.hour == hh).to_numpy(float) for hh in hours if (D.hour == hh).any()]
                    X += [(D.day == dd).to_numpy(float) for dd in days if (D.day == dd).any()]
                    names += [f"h{hh}" for hh in hours if (D.hour == hh).any()] + [f"d{dd}" for dd in days if (D.day == dd).any()]
                res, n, r2, G = ols(y, np.column_stack(X), names, g, D["order"].to_numpy(), a.hac_lags)
                for var in [c for c in cols if c in res]:
                    rows.append({"sample": sample, "horizon_s": h, "spec": spec, "variable": var, "n": n, "days": G,
                                 "R2_%": 100 * r2, **res[var]})
    reg = pd.DataFrame(rows)
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    reg.to_csv(out / f"{a.market}_reversal_regressions{a.tag}.csv", index=False)

    # ---------------- non-parametric: within move-size quintiles ----------------
    E["size_q"] = pd.qcut(E["move"], 5, labels=False, duplicates="drop")
    E["eta_t"] = E.groupby("size_q")["eta_moving"].transform(lambda x: pd.qcut(x, 3, labels=False, duplicates="drop"))
    bs = []
    for q, G_ in E.groupby("size_q"):
        hi, lo = G_[G_.eta_t == 2]["rev_60"].dropna(), G_[G_.eta_t == 0]["rev_60"].dropna()
        tt = stats.ttest_ind(hi, lo, equal_var=False)
        bs.append({"move-size quintile": int(q) + 1, "mean |move| (bps)": G_.move.mean(), "events": len(G_),
                   "rev_60 low eta": lo.mean(), "rev_60 high eta": hi.mean(), "high minus low": hi.mean() - lo.mean(),
                   "t": tt.statistic})
    bys = pd.DataFrame(bs)
    w = bys["events"] / bys["events"].sum()
    pooled = float((bys["high minus low"] * w).sum())
    bys.to_csv(out / f"{a.market}_reversal_by_size{a.tag}.csv", index=False)

    # ---------------- event study ----------------
    terc = pd.qcut(E["eta_moving"], 3, labels=["low (outside pressure)", "middle", "high (cascade)"])
    es = []
    for lab in terc.cat.categories:
        sel = (terc == lab).to_numpy()
        Pm = P[sel]
        n_ = np.sum(np.isfinite(Pm), axis=0)
        es.append(pd.DataFrame({"tau_s": TAUS, "group": lab, "mean_signed_return_bps": np.nanmean(Pm, axis=0),
                                "se": np.nanstd(Pm, axis=0) / np.sqrt(np.maximum(n_, 1)), "n": n_}))
    es = pd.concat(es, ignore_index=True)
    es.to_csv(out / f"{a.market}_event_study{a.tag}.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n================ effect of the endogenous share of the moving side on reversal (bps per 1 SD) ================")
    print("positive = more reversal, negative = the move persists more; t_hac: Newey-West, t_day / p_day: clustered by day")
    show = reg[reg.variable == "eta_z"][["sample", "horizon_s", "spec", "n", "days", "coef", "t_hac", "t_day", "p_day"]]
    print(show.round(3).to_string(index=False))
    print("\ncontrols in specification (3), 60-s horizon, all days:")
    print(reg[(reg["sample"] == "all") & (reg.horizon_s == 60) & reg.spec.str.startswith("(3)")]
          [["variable", "coef", "t_hac", "t_day"]].round(3).to_string(index=False))
    print("\n================ within move-size quintiles: 60-s reversal, high minus low endogeneity tercile ================")
    print(bys.round(3).to_string(index=False))
    print(f"event-weighted average high minus low: {pooled:+.3f} bps")
    end = es[es.tau_s == 60].set_index("group")["mean_signed_return_bps"]
    print("\nevent study: signed return from the event second to +60 s (bps; > 0 = continuation): "
          + ", ".join(f"{k} {v:+.3f}" for k, v in end.items()))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for (lab, G_), col in zip(es.groupby("group", sort=False), ["#2b8cbe", "#999999", "#d7301f"]):
            ax[0].plot(G_.tau_s, G_.mean_signed_return_bps, color=col, label=lab)
            ax[0].fill_between(G_.tau_s, G_.mean_signed_return_bps - 1.96 * G_.se,
                               G_.mean_signed_return_bps + 1.96 * G_.se, color=col, alpha=0.15)
        ax[0].axvline(0, color="k", lw=0.8)
        ax[0].axhline(0, color="k", lw=0.5)
        ax[0].set_xlabel("seconds from the event")
        ax[0].set_ylabel("signed return (bps, in the direction of the move)")
        ax[0].set_title("Price path after large 10-s moves, by endogenous share")
        ax[0].legend(fontsize=8)
        x = np.arange(len(bys))
        ax[1].bar(x, bys["high minus low"], color="#d7301f")
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].set_xticks(x)
        ax[1].set_xticklabels([f"Q{int(q)}\n{m:.1f} bps" for q, m in zip(bys["move-size quintile"], bys["mean |move| (bps)"])])
        ax[1].set_ylabel("60-s reversal: high minus low endogeneity (bps)")
        ax[1].set_title("Within move-size quintiles")
        fig.suptitle(f"{'BTCUSDT (Binance)' if a.market == 'binance' else 'AAPL (IEX)'}: cascades versus outside pressure")
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / f"reversal_{a.market}{a.tag}.png", dpi=150)
    except ImportError:
        pass
    print(f"\nFiles in {out} and results\\figures\\reversal_{a.market}.png")


if __name__ == "__main__":
    main()
