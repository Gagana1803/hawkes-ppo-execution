r"""
hawkes_stability.py  -  tracker task 2.3: stability of the Hawkes parameters across days, across the
                        trading day, and between AAPL and BTC.

Model: the sum-of-exponentials Hawkes chosen at gate 2.4 (5 scales, 1 ms ... 10 s, baseline per 30 min).
Days used: training + validation (test days stay untouched).

1. One fit per day. For each day: branching matrix, spectral radius (endogeneity) with standard errors
   (delta method), self-excitation weight per time scale, plus day characteristics: number of market
   orders, buy share, realised volatility (1-minute mid returns), weekend (BTC).
   Stability tests across days (Cochran's Q, chi-square with D-1 df): is the variation larger than the
   estimation noise? With large samples small differences are "significant", so the coefficient of
   variation across days is reported as the practical size. Spearman correlations of daily endogeneity
   with activity and volatility (exploratory: few days).
2. One fit per time-of-day window, pooling days:
     AAPL  open 09:30-10:30, morning 10:30-12:00, midday 12:00-14:30, afternoon 14:30-15:30, close 15:30-16:00 ET
     BTC   Asia 00:00-08:00, Europe 08:00-13:30, US 13:30-20:00, late 20:00-24:00 UTC
   (excitation from events before a window's start is ignored: a small edge effect).
3. AAPL versus BTC: printed side by side, with one figure.

Run from the project folder (numba strongly recommended for BTC):
    python src\hawkes\hawkes_stability.py --market iex
    python src\hawkes\hawkes_stability.py --market binance
    python src\hawkes\hawkes_stability.py --compare            # table + figure from both saved results
Outputs: results\hawkes\<market>_stability_days.csv, <market>_stability_intraday.csv,
         results\hawkes\stability_comparison.csv, results\figures\hawkes_stability.png
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hawkes_mle as H  # noqa: E402

ev, ROOT = H.ev, H.ROOT
BETAS = H.SUMEXP_BETAS
WINDOWS = {
    "iex": [("open 09:30-10:30", 0, 3600), ("morning 10:30-12:00", 3600, 9000),
            ("midday 12:00-14:30", 9000, 18000), ("afternoon 14:30-15:30", 18000, 21600),
            ("close 15:30-16:00", 21600, 23400)],
    "binance": [("Asia 00:00-08:00", 0, 28800), ("Europe 08:00-13:30", 28800, 48600),
                ("US 13:30-20:00", 48600, 72000), ("late 20:00-24:00", 72000, 86400)],
}
NAMES = {"iex": "AAPL (IEX)", "binance": "BTCUSDT (Binance)"}


# ------------------------------------------------------------------ fitting ----
def alpha_cov(R, blk, nb, lam, alpha):
    """Covariance of alpha (mu profiled out); zero rows/cols for parameters on the boundary."""
    P = R.shape[1]
    w = 1.0 / np.maximum(lam, 1e-300) ** 2
    Hmm = np.bincount(blk, w, minlength=nb)
    Hma = np.column_stack([np.bincount(blk, w * R[:, p], minlength=nb) for p in range(P)])
    Haa = (R * w[:, None]).T @ R
    keep = Hmm > 0
    S = Haa - Hma[keep].T @ (Hma[keep] / Hmm[keep][:, None])
    cov = np.zeros((P, P))
    free = alpha > 1e-6
    if free.any():
        try:
            cov[np.ix_(free, free)] = np.linalg.inv(S[np.ix_(free, free)])
        except np.linalg.LinAlgError:
            cov[:] = np.nan
    return cov


def spectral(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def fit_with_errors(ds, warm):
    """Sum-of-exponentials fit with standard errors of the branching matrix and spectral radius."""
    K = len(BETAS)
    design, G = ds.design(BETAS)
    nb = ds.nb * len(ds.days)
    alpha = np.zeros((2, 2, K))
    covA = np.zeros((4, 4))                          # order: A00, A01, A10, A11
    for i, (R, blk) in enumerate(design):
        if len(blk) < 50:
            return None
        a0 = None if warm is None else np.asarray(warm)[i].reshape(-1)
        mu, a, ll, lam = H.fit_target(R, blk, nb, G, ds.block, alpha0=a0)
        alpha[i] = a.reshape(2, K)
        c = alpha_cov(R, blk, nb, lam, a)
        S = np.zeros((2, 2 * K))                     # row sums over scales, per source j
        S[0, :K] = 1
        S[1, K:] = 1
        covA[2 * i:2 * i + 2, 2 * i:2 * i + 2] = S @ c @ S.T
    A = alpha.sum(axis=2)
    rho = spectral(A)
    g = np.zeros(4)                                  # delta method for the spectral radius
    for p in range(4):
        dA = np.zeros(4)
        dA[p] = 1e-6
        g[p] = (spectral(A + dA.reshape(2, 2)) - rho) / 1e-6
    se_A = np.sqrt(np.clip(np.diag(covA), 0, None))
    return {"alpha": alpha, "A": A, "se_A": se_A.reshape(2, 2), "rho": rho,
            "se_rho": float(np.sqrt(max(g @ covA @ g, 0.0)))}


# ------------------------------------------------------------------ data helpers ----
def one_day(ds, k):
    d = copy.copy(ds)
    d.days, d.t, d.dim = [ds.days[k]], [ds.t[k]], [ds.dim[k]]
    d.n_events = len(ds.t[k])
    return d


def window(ds, lo, hi):
    d = copy.copy(ds)
    d.lo, d.hi = float(lo), float(hi)
    d.nb = max(1, int(round((hi - lo) / ds.block)))
    d.t, d.dim = [], []
    for t, s in zip(ds.t, ds.dim):
        m = (t >= lo) & (t < hi)
        d.t.append(t[m])
        d.dim.append(s[m])
    d.n_events = sum(len(x) for x in d.t)
    return d


def realised_vol(cfg, market, day):
    """Square root of the sum of squared 1-minute log mid returns over the session, in %."""
    try:
        if market == "binance" and day not in set(ev.days(cfg, market, sets=("train", "validation"), need_book=True)):
            return np.nan
        _, tsec, bid, ask = ev.book(cfg, market, day)
    except Exception:
        return np.nan
    lo, hi = ev.session(market)
    grid = np.arange(lo + 60, hi + 1e-9, 60.0)
    i = np.searchsorted(tsec, grid, side="right") - 1
    ok = (i >= 0) & (ask[np.maximum(i, 0)] > bid[np.maximum(i, 0)])
    mid = np.where(ok, (bid[np.maximum(i, 0)] + ask[np.maximum(i, 0)]) / 2, np.nan)
    r = np.diff(np.log(mid))
    return float(100 * np.sqrt(np.nansum(r ** 2)))


def warm_start(market):
    p = ROOT / "results" / "hawkes" / f"{market}_sumexp.json"
    if p.exists():
        with open(p) as f:
            return np.array(json.load(f)["alpha[i][j][k]"], float)
    return None


def cochran(x, se):
    ok = np.isfinite(x) & np.isfinite(se) & (se > 0)
    x, se = np.asarray(x)[ok], np.asarray(se)[ok]
    if len(x) < 3:
        return np.nan, np.nan
    w = 1 / se ** 2
    xbar = np.sum(w * x) / np.sum(w)
    Q = float(np.sum(w * (x - xbar) ** 2))
    return Q, float(stats.chi2.sf(Q, len(x) - 1))


# ------------------------------------------------------------------ main parts ----
def run_market(cfg, market):
    t0 = time.time()
    days = ev.days(cfg, market, sets=("train", "validation"))
    ds = H.DaySet(cfg, market, days)
    warm = warm_start(market)
    print(f"{NAMES[market]}: {len(days)} days, {ds.n_events:,} events   [numba {'on' if H.HAVE_NUMBA else 'off'}]")

    rows = []
    for k, d in enumerate(days):
        di = one_day(ds, k)
        f = fit_with_errors(di, warm)
        if f is None:
            continue
        t, s = di.t[0], di.dim[0]
        row = {"date": d, "weekday": pd.Timestamp(d).day_name()[:3],
               "set": "validation" if d in ev.days(cfg, market, sets=("validation",)) else "train",
               "events": len(t), "buy_share_%": 100 * float((s == 0).mean()),
               "realised_vol_%": realised_vol(cfg, market, d),
               "buy<-buy": f["A"][0, 0], "buy<-sell": f["A"][0, 1], "sell<-buy": f["A"][1, 0],
               "sell<-sell": f["A"][1, 1], "se buy<-buy": f["se_A"][0, 0], "se sell<-sell": f["se_A"][1, 1],
               "spectral_radius": f["rho"], "se_spectral_radius": f["se_rho"]}
        for kk, b in enumerate(BETAS):
            row[f"self {1 / b:g}s"] = (f["alpha"][0, 0, kk] + f["alpha"][1, 1, kk]) / 2
        rows.append(row)
        print(f"  {d}: {len(t):>9,} events  spectral radius {f['rho']:.3f} ({f['se_rho']:.3f})"
              f"   [{time.time() - t0:,.0f}s]")
    byday = pd.DataFrame(rows)

    wrows = []
    for name, lo, hi in WINDOWS[market]:
        dw = window(ds, lo, hi)
        f = fit_with_errors(dw, warm)
        if f is None:
            continue
        row = {"window": name, "events": dw.n_events, "events_per_minute": dw.n_events / len(days) / ((hi - lo) / 60),
               "buy<-buy": f["A"][0, 0], "buy<-sell": f["A"][0, 1], "sell<-buy": f["A"][1, 0],
               "sell<-sell": f["A"][1, 1], "spectral_radius": f["rho"], "se_spectral_radius": f["se_rho"]}
        for kk, b in enumerate(BETAS):
            row[f"self {1 / b:g}s"] = (f["alpha"][0, 0, kk] + f["alpha"][1, 1, kk]) / 2
        wrows.append(row)
        print(f"  window {name:<22} spectral radius {f['rho']:.3f} ({f['se_rho']:.3f})   [{time.time() - t0:,.0f}s]")
    intraday = pd.DataFrame(wrows)

    out = ROOT / "results" / "hawkes"
    out.mkdir(parents=True, exist_ok=True)
    byday.to_csv(out / f"{market}_stability_days.csv", index=False)
    intraday.to_csv(out / f"{market}_stability_intraday.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print(f"\n================ {NAMES[market]}: one fit per day ================")
    show = ["date", "weekday", "set", "events", "buy_share_%", "realised_vol_%", "buy<-buy", "buy<-sell",
            "sell<-buy", "sell<-sell", "spectral_radius", "se_spectral_radius"]
    print(byday[show].round(3).to_string(index=False))
    print("\nstability across days (CV = standard deviation / mean across days; Q-test p < 0.05 = differences "
          "exceed estimation noise):")
    for col, se in (("buy<-buy", "se buy<-buy"), ("sell<-sell", "se sell<-sell"), ("spectral_radius", "se_spectral_radius")):
        Q, p = cochran(byday[col], byday[se])
        x = byday[col]
        print(f"   {col:<16} mean {x.mean():.3f}  range {x.min():.3f}-{x.max():.3f}  CV {x.std() / x.mean():.3f}"
              f"   Q {Q:,.1f}  p {p:.3g}")
    print("\nSpearman correlation of daily spectral radius with day characteristics (exploratory):")
    for col in ("events", "realised_vol_%", "buy_share_%"):
        ok = byday[col].notna()
        if ok.sum() >= 5:
            r, p = stats.spearmanr(byday.loc[ok, col], byday.loc[ok, "spectral_radius"])
            print(f"   {col:<15} rho {r:+.2f}  p {p:.3f}  (n={ok.sum()})")
    if market == "binance":
        wk = byday["weekday"].isin(["Sat", "Sun"])
        if wk.any() and (~wk).any():
            print(f"   weekend mean spectral radius {byday.loc[wk, 'spectral_radius'].mean():.3f} "
                  f"vs weekdays {byday.loc[~wk, 'spectral_radius'].mean():.3f}")
    print(f"\n================ {NAMES[market]}: one fit per time-of-day window (days pooled) ================")
    print(intraday.round(3).to_string(index=False))
    print(f"\nTime {time.time() - t0:,.0f}s. Files: {out}")


def compare():
    out, figs = ROOT / "results" / "hawkes", ROOT / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    have = [m for m in ("iex", "binance") if (out / f"{m}_stability_days.csv").exists()]
    if not have:
        sys.exit("Run --market iex and/or --market binance first.")
    rows = []
    for m in have:
        d = pd.read_csv(out / f"{m}_stability_days.csv")
        pooled = json.load(open(out / f"{m}_sumexp.json")) if (out / f"{m}_sumexp.json").exists() else None
        r = {"market": NAMES[m], "days": len(d), "market orders per day": d["events"].mean(),
             "pooled spectral radius": pooled["spectral_radius"] if pooled else np.nan,
             "daily spectral radius mean": d["spectral_radius"].mean(),
             "daily min": d["spectral_radius"].min(), "daily max": d["spectral_radius"].max(),
             "daily CV": d["spectral_radius"].std() / d["spectral_radius"].mean(),
             "self-excitation mean": ((d["buy<-buy"] + d["sell<-sell"]) / 2).mean(),
             "cross-excitation mean": ((d["buy<-sell"] + d["sell<-buy"]) / 2).mean()}
        for c in [c for c in d.columns if c.startswith("self ")]:
            r[f"share of self-excitation at {c[5:]}"] = (d[c] / d[[x for x in d.columns if x.startswith("self ")]].sum(1)).mean()
        rows.append(r)
    comp = pd.DataFrame(rows).set_index("market").T
    comp.to_csv(out / "stability_comparison.csv")
    pd.set_option("display.width", 200)
    print("================ AAPL versus BTC ================")
    print(comp.map(lambda v: f"{v:,.3f}" if isinstance(v, float) else v).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    col = {"iex": "#1f6f8b", "binance": "#d2691e"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for m in have:
        d = pd.read_csv(out / f"{m}_stability_days.csv")
        x = np.arange(len(d))
        axes[0].errorbar(x, d["spectral_radius"], yerr=1.96 * d["se_spectral_radius"], fmt="o", ms=4,
                         color=col[m], capsize=2, label=NAMES[m])
        scales = [c for c in d.columns if c.startswith("self ")]
        share = d[scales].div(d[scales].sum(1), axis=0).mean()
        offs = -0.2 if m == "iex" else 0.2
        axes[1].bar(np.arange(len(scales)) + offs, share.values, width=0.4, color=col[m], label=NAMES[m])
        axes[1].set_xticks(range(len(scales)))
        axes[1].set_xticklabels([s[5:] for s in scales])
        w = pd.read_csv(out / f"{m}_stability_intraday.csv")
        axes[2].errorbar(w["events_per_minute"], w["spectral_radius"], yerr=1.96 * w["se_spectral_radius"],
                         fmt="o-", color=col[m], capsize=2, label=NAMES[m])
        for _, r in w.iterrows():
            axes[2].annotate(r["window"].split()[0], (r["events_per_minute"], r["spectral_radius"]),
                             textcoords="offset points", xytext=(4, 4), fontsize=7)
    axes[0].set_xlabel("day (in date order)"); axes[0].set_ylabel("spectral radius (95% CI)")
    axes[0].set_title("Endogeneity, one fit per day")
    axes[1].set_xlabel("time scale"); axes[1].set_ylabel("share of self-excitation")
    axes[1].set_title("Where the excitation sits")
    axes[2].set_xscale("log"); axes[2].set_xlabel("market orders per minute"); axes[2].set_ylabel("spectral radius")
    axes[2].set_title("Endogeneity by time of day")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / "hawkes_stability.png", dpi=150)
    print(f"\nFigure: {figs / 'hawkes_stability.png'}")


def main():
    ap = argparse.ArgumentParser(description="Hawkes parameter stability (task 2.3)")
    ap.add_argument("--market", choices=["iex", "binance"])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    if a.market:
        run_market(ev.load_config(a.config), a.market)
    if a.compare or not a.market:
        compare()


if __name__ == "__main__":
    main()
