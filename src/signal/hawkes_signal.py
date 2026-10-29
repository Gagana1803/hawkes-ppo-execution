r"""
hawkes_signal.py  -  tracker tasks 3.1 + 3.2: the Hawkes order-flow signal and its predictive value.

3.1  SIGNAL (no look-ahead). On a 1-second grid, using only events strictly before each grid time g and
     Hawkes parameters fitted on earlier (training) days:
       lambda_buy(g), lambda_sell(g)      current intensities of the sum-of-exponentials model (gate 2.4)
       hawkes_imb = (lambda_buy - lambda_sell) / (lambda_buy + lambda_sell)
       hawkes_net_h = E[N_buy - N_sell over (g, g+h]]  for h = 1, 5, 10 s: the model's expected net market
                      order flow, computed EXACTLY (including orders triggered by future orders) by solving
                      the linear equations for the expected excitation with a matrix exponential.
     Saved per day for later phases: data\processed\signal\<market>\<date>.csv.gz

3.2  PREDICTIVE TEST. Targets: future mid return (bps) and future net market-order flow over h seconds.
     Competing feature sets (linear regression, fitted on fit days, scored on held-out days):
       baseline   trade-flow imbalance (net signed orders, last 1/10/60 s), book order-flow imbalance
                  (Cont-Kukanov-Stoikov, last 1/10/60 s), queue imbalance at the best quotes,
                  past mid returns (1, 10 s)
       hawkes     hawkes_net_h + hawkes_imb only
       both       baseline + hawkes
     Scores on held-out days: out-of-sample R^2 (against the fit-days mean), hit rate (sign), and a
     Diebold-Mariano test of 'both' against 'baseline' with Newey-West standard errors (overlapping
     horizons). A positive DM t-stat means adding the Hawkes signal reduces squared forecast error.

Days
  IEX:     Hawkes from results\hawkes\iex_sumexp.json (fitted on training days); regressions fitted on
           training days, scored on validation days.
  Binance: no validation days yet -> training days are split by date: the first 70% are used to fit the
           Hawkes model (refitted here, so the scored days are never seen) and the regressions, the last
           30% are scored. Days without a usable book (config exclude_book_days) get a signal but are not
           scored. Test days are never used.

Run from the project folder (numba strongly recommended):
    python src\signal\hawkes_signal.py --market iex
    python src\signal\hawkes_signal.py --market binance
Outputs: results\signal\<market>_signal_eval.csv, <market>_coefficients.csv,
         results\figures\signal_<market>_r2.png, data\processed\signal\<market>\<date>.csv.gz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import expm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "hawkes"))
import events as ev  # noqa: E402
import hawkes_mle as H  # noqa: E402

ROOT = ev.ROOT
HORIZONS = [1, 5, 10]
WINDOWS = [1, 10, 60]
STALE_SEC = 5.0
NAMES = {"iex": "AAPL (IEX)", "binance": "BTCUSDT (Binance)"}


# ------------------------------------------------------------------ Hawkes model ----
class HawkesModel:
    """Sum-of-exponentials bivariate Hawkes with a baseline per block of the session."""

    def __init__(self, betas, alpha, mu_profile, block, lo):
        self.betas = np.asarray(betas, float)
        self.alpha = np.asarray(alpha, float)                 # (2, 2, K): target i, source j, scale k
        self.mu = np.asarray(mu_profile, float)               # (2, n_blocks)
        self.block, self.lo = float(block), float(lo)
        self.K = len(self.betas)
        self._maps = {}

    @classmethod
    def from_json(cls, path, market):
        j = json.load(open(path))
        return cls(j["betas_per_second"], j["alpha[i][j][k]"], j["mu_median_by_block[i][block]"],
                   j.get("block_seconds", H.BLOCK), ev.session(market)[0])

    def expected_count_map(self, h, b):
        """For block b and horizon h: y(h) = Ys @ s0 + y1, with y = integral of the excitation states."""
        key = (h, b)
        if key in self._maps:
            return self._maps[key]
        K, n = self.K, 2 * self.K
        M = np.zeros((n, n))
        c = np.zeros(n)
        for j in (0, 1):
            for k in range(K):
                r = j * K + k
                M[r, r] -= self.betas[k]
                for jj in (0, 1):
                    for kk in range(K):
                        M[r, jj * K + kk] += self.betas[k] * self.alpha[j, jj, kk]
                c[r] = self.betas[k] * self.mu[j, b]
        Q = np.zeros((2 * n + 1, 2 * n + 1))
        Q[:n, :n] = M
        Q[:n, n] = c
        Q[n + 1:, :n] = np.eye(n)
        E = expm(Q * h)
        self._maps[key] = (E[n + 1:, :n], E[n + 1:, n])
        return self._maps[key]

    def features(self, t, dim, grid):
        """Intensities and expected net flow on the grid, from events strictly before each grid time."""
        K = self.K
        S = np.zeros((len(grid), 2 * K))
        idx = np.searchsorted(t, grid, side="left") - 1
        ok = idx >= 0
        ii = np.maximum(idx, 0)
        for j in (0, 1):
            m = (dim == j).astype(float)
            for k, b in enumerate(self.betas):
                s_after = H.excitation(t, m, b) + b * m          # state just after each event
                S[:, j * K + k] = np.where(ok, s_after[ii] * np.exp(-b * (grid - t[ii])), 0.0)
        blk = np.clip(((grid - self.lo) // self.block).astype(int), 0, self.mu.shape[1] - 1)
        a0, a1 = self.alpha[0].reshape(-1), self.alpha[1].reshape(-1)
        lam_b = self.mu[0, blk] + S @ a0
        lam_s = self.mu[1, blk] + S @ a1
        out = {"lambda_buy": lam_b, "lambda_sell": lam_s,
               "hawkes_imb": (lam_b - lam_s) / np.maximum(lam_b + lam_s, 1e-12)}
        for h in HORIZONS:
            net = np.zeros(len(grid))
            for b in np.unique(blk):
                sel = blk == b
                Ys, y1 = self.expected_count_map(h, b)
                y = S[sel] @ Ys.T + y1
                net[sel] = (self.mu[0, b] - self.mu[1, b]) * h + y @ (a0 - a1)
            out[f"hawkes_net_{h}"] = net
        return out


# ------------------------------------------------------------------ book with sizes and OFI ----
def iex_book(cfg, day):
    sym = cfg.get("iex", {}).get("symbol", "AAPL")
    p = Path(cfg["paths"]["iex_extracted"]) / day.replace("-", "") / f"{sym}_book.csv"
    b = pd.read_csv(p, usecols=["ts_ns", "t_sec", "bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1", "ofi"],
                    dtype={"ts_ns": str}).dropna()
    o = np.argsort(b["t_sec"].to_numpy(), kind="mergesort")
    return {k: b[c].to_numpy(float)[o] for k, c in
            (("t", "t_sec"), ("bid", "bid_price_1"), ("bsz", "bid_size_1"), ("ask", "ask_price_1"),
             ("asz", "ask_size_1"), ("ofi", "ofi"))}


def binance_book(cfg, day):
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    base = Path(cfg["paths"]["binance_local"])
    f = base / "data" / "depth10" / f"{sym}_depth10_{day}.csv"
    f = f if f.exists() else f.with_name(f.name + ".gz")
    cols = ["last_update_id", "bid_price_1", "bid_qty_1", "ask_price_1", "ask_qty_1"]
    b = pd.read_csv(f, usecols=cols, dtype=str, on_bad_lines="skip").apply(pd.to_numeric, errors="coerce").dropna()
    xt = pd.read_csv(base / "processed" / day / f"{sym}_depth10_exchange_time.csv.gz",
                     usecols=["last_update_id", "exchange_time_ns"]).drop_duplicates("last_update_id")
    tmap = pd.Series(xt["exchange_time_ns"].to_numpy("int64"), index=xt["last_update_id"].to_numpy("int64"))
    T = tmap.reindex(b["last_update_id"].to_numpy("int64")).to_numpy()
    ok = ~np.isnan(T)
    b, T = b[ok], T[ok]
    o = np.argsort(T, kind="mergesort")
    t = (T[o] - pd.Timestamp(day, tz="UTC").value) / 1e9
    bid, bsz = b["bid_price_1"].to_numpy()[o], b["bid_qty_1"].to_numpy()[o]
    ask, asz = b["ask_price_1"].to_numpy()[o], b["ask_qty_1"].to_numpy()[o]
    pb, pbs, pa, pas = np.r_[bid[0], bid[:-1]], np.r_[bsz[0], bsz[:-1]], np.r_[ask[0], ask[:-1]], np.r_[asz[0], asz[:-1]]
    e_b = np.where(bid > pb, bsz, np.where(bid == pb, bsz - pbs, -pbs))
    e_a = np.where(ask < pa, -asz, np.where(ask == pa, pas - asz, pas))
    ofi = e_b + e_a
    ofi[0] = 0.0
    return {"t": t, "bid": bid, "bsz": bsz, "ask": ask, "asz": asz, "ofi": ofi}


# ------------------------------------------------------------------ one day of features ----
def day_features(cfg, market, day, model, with_book=True):
    lo, hi = ev.session(market)
    e = ev.events(cfg, market, day)
    t, s = e["t_sec"].to_numpy(float), e["side"].to_numpy()
    keep = (t >= lo) & (t < hi)
    o = np.argsort(t[keep], kind="mergesort")
    t, sgn = t[keep][o], s[keep][o]
    dim = np.where(sgn == 1, 0, 1)
    grid = np.arange(lo + 60, hi - max(HORIZONS), 1.0)
    f = pd.DataFrame({"t_sec": grid, **model.features(t, dim, grid)})

    cum = np.r_[0, np.cumsum(sgn)]
    for w in WINDOWS:                                     # net signed orders in (g - w, g)
        f[f"tfi_{w}"] = cum[np.searchsorted(t, grid, "left")] - cum[np.searchsorted(t, grid - w, "left")]
    for h in HORIZONS:                                    # target: net flow in [g, g + h)
        f[f"fut_flow_{h}"] = cum[np.searchsorted(t, grid + h, "left")] - cum[np.searchsorted(t, grid, "left")]
    if not with_book:
        return f

    bk = iex_book(cfg, day) if market == "iex" else binance_book(cfg, day)
    T = bk["t"]
    cofi = np.r_[0.0, np.cumsum(bk["ofi"])]

    def at(x):
        i = np.searchsorted(T, x, "right") - 1
        fresh = (i >= 0) & ((x - T[np.maximum(i, 0)]) <= STALE_SEC) if market == "binance" else (i >= 0)
        return np.maximum(i, 0), fresh

    i0, ok0 = at(grid)
    mid = (bk["bid"] + bk["ask"]) / 2
    valid = ok0 & (bk["ask"][i0] > bk["bid"][i0])
    m0 = np.where(valid, mid[i0], np.nan)
    f["mid"] = m0
    f["spread_bps"] = (bk["ask"][i0] - bk["bid"][i0]) / m0 * 1e4
    f["qimb"] = (bk["bsz"][i0] - bk["asz"][i0]) / np.maximum(bk["bsz"][i0] + bk["asz"][i0], 1e-12)
    for w in WINDOWS:
        iw, okw = at(grid - w)
        f[f"ofi_{w}"] = np.where(okw, cofi[i0 + 1] - cofi[iw + 1], np.nan)
    for w in (1, 10):
        iw, okw = at(grid - w)
        f[f"ret_{w}"] = np.where(okw, (m0 / mid[iw] - 1) * 1e4, np.nan)
    for h in HORIZONS:
        ih, okh = at(grid + h)
        f[f"fut_ret_{h}"] = np.where(okh, (mid[ih] / m0 - 1) * 1e4, np.nan)
    return f


# ------------------------------------------------------------------ evaluation ----
def nw_tstat(d, lag):
    d = d - d.mean()
    n = len(d)
    v = np.dot(d, d) / n
    for L in range(1, lag + 1):
        v += 2 * (1 - L / (lag + 1)) * np.dot(d[L:], d[:-L]) / n
    return v


def evaluate(fit, test, market):
    base = [f"tfi_{w}" for w in WINDOWS] + [f"ofi_{w}" for w in WINDOWS] + ["qimb", "ret_1", "ret_10"]
    rows, coefs = [], []
    for target in ("fut_ret", "fut_flow"):
        for h in HORIZONS:
            y = f"{target}_{h}"
            hk = [f"hawkes_net_{h}", "hawkes_imb"]
            cols = base + hk + [y]
            A, B = fit[cols].dropna(), test[cols].dropna()
            if len(A) < 100 or len(B) < 100:
                continue
            mu_x, sd_x = A[base + hk].mean(), A[base + hk].std()
            usable = [c for c in base + hk if sd_x[c] > 1e-9 * max(1.0, abs(mu_x[c]))]   # drop constant features
            preds, errs = {}, {}
            for name, X in (("baseline", base), ("hawkes", hk), ("both", base + hk)):
                X = [c for c in X if c in usable]
                Xa = np.c_[np.ones(len(A)), ((A[X] - mu_x[X]) / sd_x[X]).to_numpy()]
                Xb = np.c_[np.ones(len(B)), ((B[X] - mu_x[X]) / sd_x[X]).to_numpy()]
                beta = np.linalg.lstsq(Xa, A[y].to_numpy(), rcond=None)[0]
                p = Xb @ beta
                preds[name], errs[name] = p, B[y].to_numpy() - p
                if name == "both":
                    coefs.append({"target": y, **dict(zip(["intercept"] + X, beta))})
            yb = B[y].to_numpy()
            sst = np.sum((yb - A[y].mean()) ** 2)
            d = errs["baseline"] ** 2 - errs["both"] ** 2
            se = np.sqrt(nw_tstat(d, lag=max(1, h)) / len(d))
            tdm = d.mean() / se if se > 0 else np.nan
            nz = yb != 0
            row = {"market": NAMES[market], "target": "mid return (bps)" if target == "fut_ret" else "net order flow",
                   "horizon_s": h, "n_fit": len(A), "n_test": len(B)}
            for name in ("baseline", "hawkes", "both"):
                row[f"R2_oos_{name}_%"] = 100 * (1 - np.sum(errs[name] ** 2) / sst)
                row[f"hit_{name}_%"] = 100 * np.mean(np.sign(preds[name][nz]) == np.sign(yb[nz])) if nz.any() else np.nan
            row["DM_t_both_vs_baseline"] = tdm
            row["DM_p_one_sided"] = float(stats.norm.sf(tdm)) if np.isfinite(tdm) else np.nan
            row["corr_hawkes_net_vs_target"] = float(np.corrcoef(B[f"hawkes_net_{h}"], yb)[0, 1])
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(coefs)


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Hawkes order-flow signal and predictive test (tasks 3.1, 3.2)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--fit-share", type=float, default=0.7, help="Binance: share of training days used for fitting")
    ap.add_argument("--with-test", action="store_true",
                    help="also write signal files for the TEST days (features only; test days are never scored here)")
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    t0 = time.time()
    m = a.market
    excl = set(cfg.get("binance", {}).get("exclude_book_days", ev.DEFAULT_EXCLUDE_BOOK)) if m == "binance" else set()

    if m == "iex":
        fit_days, test_days = ev.days(cfg, m, ("train",)), ev.days(cfg, m, ("validation",))
        jp = ROOT / "results" / "hawkes" / "iex_sumexp.json"
        if not jp.exists():
            sys.exit(f"{jp} missing - run hawkes_mle.py --market iex first.")
        model = HawkesModel.from_json(jp, m)
        (ROOT / "results" / "hawkes" / f"{m}_signal_model.json").write_text(jp.read_text())
        print(f"AAPL: Hawkes from {jp.name}; regressions fitted on {len(fit_days)} training days, "
              f"scored on {len(test_days)} validation days")
    else:
        tr = ev.days(cfg, m, ("train",))
        va = ev.days(cfg, m, ("validation",))
        if va:
            fit_days, test_days = tr, va
        else:
            if len(tr) < 3:
                sys.exit("BTC: need at least 3 training days to split into fit and scoring days.")
            cut = min(len(tr) - 1, max(1, int(round(len(tr) * a.fit_share))))
            fit_days, test_days = tr[:cut], tr[cut:]
            print(f"BTC: no validation days yet -> fit on {fit_days[0]}..{fit_days[-1]} ({len(fit_days)} days), "
                  f"score on {test_days[0]}..{test_days[-1]} ({len(test_days)} days)")
        print(f"  refitting the Hawkes model on the fit days only (no look-ahead)   [numba {'on' if H.HAVE_NUMBA else 'off'}]")
        ds = H.DaySet(cfg, m, fit_days)
        warm = None
        jp = ROOT / "results" / "hawkes" / "binance_sumexp.json"
        if jp.exists():
            warm = {"alpha": np.array(json.load(open(jp))["alpha[i][j][k]"], float)}
        r = H.fit_model(ds, None, H.SUMEXP_BETAS, "sumexp", warm=warm, with_se=False)
        mu_prof = np.median(np.stack(r["mu"]), axis=1)
        model = HawkesModel(H.SUMEXP_BETAS, r["alpha"], mu_prof, ds.block, ds.lo)
        print(f"  Hawkes refit done: spectral radius {r['spectral_radius']:.3f} ({time.time() - t0:,.0f}s)")
        with open(ROOT / "results" / "hawkes" / f"{m}_signal_model.json", "w") as fo:      # used by later steps
            json.dump(H.to_json(r, ds, None), fo, indent=2)

    sig_dir = ROOT / "data" / "processed" / "signal" / m
    sig_dir.mkdir(parents=True, exist_ok=True)
    parts = {"fit": [], "test": []}
    for d in fit_days + test_days:
        with_book = d not in excl
        f = day_features(cfg, m, d, model, with_book)
        f.insert(0, "date", d)
        f.to_csv(sig_dir / f"{d}.csv.gz", index=False, compression="gzip", float_format="%.10g")
        if with_book:
            parts["fit" if d in fit_days else "test"].append(f)
        print(f"  {d}: {len(f):,} seconds{'' if with_book else ' (signal only, no usable book)'}"
              f"   [{time.time() - t0:,.0f}s]")
    if a.with_test:
        for d in ev.days(cfg, m, ("test",)):
            f = day_features(cfg, m, d, model, d not in excl)
            f.insert(0, "date", d)
            f.to_csv(sig_dir / f"{d}.csv.gz", index=False, compression="gzip", float_format="%.10g")
            print(f"  {d}: {len(f):,} seconds (TEST day: signal written, not scored)   [{time.time() - t0:,.0f}s]")
    if not parts["fit"] or not parts["test"]:
        sys.exit("Not enough days with a usable book on both sides of the split to score the signal.")
    fit, test = pd.concat(parts["fit"]), pd.concat(parts["test"])

    res, coefs = evaluate(fit, test, m)
    out, figs = ROOT / "results" / "signal", ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"{m}_signal_eval.csv", index=False)
    coefs.to_csv(out / f"{m}_coefficients.csv", index=False)

    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    print(f"\n================ {NAMES[m]}: out-of-sample predictive value of the Hawkes signal ================")
    show = ["target", "horizon_s", "n_test", "R2_oos_baseline_%", "R2_oos_hawkes_%", "R2_oos_both_%",
            "hit_baseline_%", "hit_both_%", "DM_t_both_vs_baseline", "DM_p_one_sided", "corr_hawkes_net_vs_target"]
    print(res[show].round(4).to_string(index=False))
    print("\nR2_oos: % of the variance of the held-out target explained (can be negative).")
    print("DM t > 1.65 (p < 0.05): adding the Hawkes signal significantly reduces squared forecast error.")
    ret = res[res["target"] == "mid return (bps)"]
    wins = ret[(ret["DM_p_one_sided"] < 0.05) & (ret["R2_oos_both_%"] > ret["R2_oos_baseline_%"])]
    print("\nGATE 3.3 (mid returns): " + (
        f"the Hawkes signal adds significant out-of-sample information at horizon(s) {list(wins['horizon_s'])} s."
        if len(wins) else "no significant out-of-sample improvement over the baseline features."))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        colors = {"baseline": "#999999", "hawkes": "#d2691e", "both": "#1f6f8b"}
        for ax, tgt in zip(axes, ("mid return (bps)", "net order flow")):
            d = res[res["target"] == tgt]
            x = np.arange(len(d))
            for k, name in enumerate(("baseline", "hawkes", "both")):
                ax.bar(x + (k - 1) * 0.27, d[f"R2_oos_{name}_%"], width=0.27, color=colors[name], label=name)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{h} s" for h in d["horizon_s"]])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel("out-of-sample R² (%)")
            ax.set_title(f"{NAMES[m]}: future {tgt}")
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / f"signal_{m}_r2.png", dpi=150)
    except ImportError:
        pass
    print(f"\nTime {time.time() - t0:,.0f}s. Results in {out}; per-day signal files in {sig_dir}")


if __name__ == "__main__":
    main()
