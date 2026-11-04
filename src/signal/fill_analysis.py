r"""
fill_analysis.py  -  does the Hawkes model forecast WHEN A RESTING LIMIT ORDER FILLS, and HOW BADLY the price
                     moves against it after the fill, better than standard order-book features? (BTCUSDT)

Hypothetical order. Every second g (Binance clock), two one-lot limit orders are placed at the back of the queue:
  * a SELL at the best ask a (it is hit by buyer-initiated market orders), and
  * a BUY at the best bid b (hit by seller-initiated market orders);
the analysis treats both the same way, with every feature oriented to the order ("hit side" = the side of market
orders that would fill it). Only data before g is used for the features.
Fill rule (conservative: cancellations ahead of us are ignored, the queue ahead only shrinks through trades):
  the order fills at the first market order on the hit side after g such that
    (i)  the market-order volume at our price or through it (vwap >= a for the sell) since g exceeds the queue
         ahead of us at g (the best-ask quantity at g), or
    (ii) the real best price on our side has moved away from our price (ask > a: every order ahead of us has
         gone, so ours would be alone at the front).
Targets
  fill_2, fill_10     filled within 2 s / 10 s (10 s = the decision interval of the execution agents)
  mo_10, mo_60        markout after a fill within 10 s: adverse move of the mid h seconds after the fill,
                      (mid - a) / a for the sell, (b - mid) / b for the buy, in bps (> 0 = the price moved
                      against the order: adverse selection)
  save_10             the economic question: posting for up to 10 s and crossing the spread at 10 s if not
                      filled, minus crossing now (bps of the mid at g; > 0 = posting was cheaper). A rule
                      "post if the forecast saving is > 0, else cross now" is scored by its realised saving
                      for each feature set (fitted on the fit days): does a better forecast make execution cheaper?
Feature sets (all oriented to the order)
  base      queue ahead and opposite queue (log), queue imbalance, spread, order-flow imbalance (book, 1/10/60 s),
            past mid return (1/10/60 s), realised variance (60 s), number and volume of hit-side and other-side
            market orders (1/10/60 s), seconds since the last hit-side / other-side market order, time of day,
            order side
  hawkes    the frozen Hawkes model (results\hawkes\binance_signal_model.json, fitted on the training days):
            intensities of both sides (log), intensity imbalance, expected number of market orders on each side
            over the next 2 and 10 s (exact, including triggered orders), endogenous share of each side
  placebo   the hawkes columns permuted in time within each day (fixed permutation per day)
  decay     the model's raw excitation states (exponentially decayed counts at the same five timescales,
            1 ms - 10 s) without the fitted parameters: does the fitted Hawkes structure add anything beyond
            counting past orders at the right speeds?
Models (fitted on the fit days, scored on the evaluation days): logistic regression for fills, linear regression
for markouts (fitted on filled orders); a gradient-boosted tree model (base vs base + hawkes) as a check that the
gain is not an artefact of the linear form.
Scores: log loss and AUC (fills), out-of-sample R^2 and squared error (markouts). Comparison A vs B: per-second
loss difference (both orders of a second averaged), mean, Newey-West t (lag 20 s for fills, 120 s for markouts),
day-resampled 95% interval, same sign on k of n days. Positive gain = A forecasts better.

Run from the project folder (needs numba and scikit-learn):
    python src\signal\fill_analysis.py                              # fit on train, score on validation
    python src\signal\fill_analysis.py --eval-sets test2 --tag _test2   # exploratory: second test's days
Features per day are cached in data\processed\fill\binance\<date>.npz (delete to rebuild).
Outputs: results\signal\binance_fill<tag>_comparisons.csv, _scores.csv, _by_day.csv, _coefficients.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "hawkes"))
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
import hawkes_mle as H  # noqa: E402
from hawkes_signal import HawkesModel, binance_book  # noqa: E402

try:
    from numba import njit
except ImportError:
    sys.exit("numba is needed:  pip install numba")

ROOT = ev.ROOT
VERSION = 3
TICK = 0.01
FILL_H = (2, 10)
MARKOUT_H = (10, 60)
WINDOWS = (1, 10, 60)
STALE_SEC = 1.0
EPS = 1e-9
NW_LAG = {"fill": 20, "mo": 120}

BASE = (["log_q_ahead", "log_q_opp", "qimb", "log_spread_ticks"]
        + [f"ofi_{w}" for w in WINDOWS] + [f"ret_{w}" for w in WINDOWS] + ["rv_60"]
        + [f"log_n_hit_{w}" for w in WINDOWS] + [f"log_n_oth_{w}" for w in WINDOWS]
        + [f"log_v_hit_{w}" for w in WINDOWS] + [f"log_v_oth_{w}" for w in WINDOWS]
        + ["log_since_hit", "log_since_oth", "tod_s1", "tod_c1", "tod_s2", "tod_c2", "is_sell"])
HAWKES = (["hk_loglam_hit", "hk_loglam_oth", "hk_imb"] + [f"hk_logE_hit_{h}" for h in FILL_H]
          + [f"hk_logE_oth_{h}" for h in FILL_H] + ["hk_endo_hit", "hk_endo_oth"])
PLACEBO = [c.replace("hk_", "pl_") for c in HAWKES]
DECAY = [f"dk_{s}_{k}" for s in ("hit", "oth") for k in range(5)]
SETS = {"base": BASE, "base+hawkes": BASE + HAWKES, "base+placebo": BASE + PLACEBO,
        "base+decay": BASE + DECAY, "base+decay+hawkes": BASE + DECAY + HAWKES}
COMPARE = [("base+hawkes", "base"), ("base+hawkes", "base+placebo"), ("base+placebo", "base"),
           ("base+decay+hawkes", "base+decay"), ("base+decay", "base")]
TARGETS = ["fill_2", "fill_10", "mo_10", "mo_60", "save_10"]


# ------------------------------------------------------------------ fill simulation ----
@njit(cache=True)
def _fill_times(g, price, queue, te, ve, se, tb, pb, hmax):
    """Prices are oriented so that our order is a SELL at `price` (buy side: all prices negated).
    te, ve, se: time, oriented vwap and size of hit-side market orders; tb, pb: book times and our-side best price."""
    n = len(g)
    out = np.full(n, np.inf)
    j0 = 0
    k0 = 0
    ne, nb = len(te), len(tb)
    for i in range(n):
        gi = g[i]
        while j0 < ne and te[j0] <= gi:
            j0 += 1
        while k0 < nb and tb[k0] <= gi:
            k0 += 1
        a = price[i]
        q = queue[i]
        cum = 0.0
        gone = False
        k = k0
        j = j0
        while j < ne and te[j] <= gi + hmax:
            while k < nb and tb[k] <= te[j]:
                if pb[k] > a + EPS:
                    gone = True
                k += 1
            if gone:
                out[i] = te[j]
                break
            if ve[j] >= a - EPS:
                cum += se[j]
                if cum > q:
                    out[i] = te[j]
                    break
            j += 1
    return out


# ------------------------------------------------------------------ Hawkes features ----
def hawkes_states(model, t, dim, grid):
    K = model.K
    S = np.zeros((len(grid), 2 * K))
    idx = np.searchsorted(t, grid, side="left") - 1
    ok = idx >= 0
    ii = np.maximum(idx, 0)
    for j in (0, 1):
        m = (dim == j).astype(float)
        for k, b in enumerate(model.betas):
            s_after = H.excitation(t, m, b) + b * m
            S[:, j * K + k] = np.where(ok, s_after[ii] * np.exp(-b * (grid - t[ii])), 0.0)
    blk = np.clip(((grid - model.lo) // model.block).astype(int), 0, model.mu.shape[1] - 1)
    a0, a1 = model.alpha[0].reshape(-1), model.alpha[1].reshape(-1)
    mu_b, mu_s = model.mu[0, blk], model.mu[1, blk]
    out = {"lam_b": mu_b + S @ a0, "lam_s": mu_s + S @ a1, "mu_b": mu_b, "mu_s": mu_s, "S": S}
    for h in FILL_H:
        eb, es = np.zeros(len(grid)), np.zeros(len(grid))
        for b in np.unique(blk):
            sel = blk == b
            Ys, y1 = model.expected_count_map(h, b)
            y = S[sel] @ Ys.T + y1
            eb[sel] = model.mu[0, b] * h + y @ a0
            es[sel] = model.mu[1, b] * h + y @ a1
        out[f"E_b_{h}"], out[f"E_s_{h}"] = eb, es
    return out


# ------------------------------------------------------------------ one day ----
def day_table(cfg, day, model):
    lo, hi = ev.session("binance")
    e = ev.events(cfg, "binance", day)
    t = e["t_sec"].to_numpy(float)
    o = np.argsort(t, kind="mergesort")
    t, sgn = t[o], e["side"].to_numpy()[o]
    size, vwap = e["size"].to_numpy(float)[o], e["vwap"].to_numpy(float)[o]
    dim = np.where(sgn == 1, 0, 1)

    bk = binance_book(cfg, day)
    T, bid, ask, bsz, asz = bk["t"], bk["bid"], bk["ask"], bk["bsz"], bk["asz"]
    good = (ask > bid) & (bid > 0)
    T, bid, ask, bsz, asz, ofi = T[good], bid[good], ask[good], bsz[good], asz[good], bk["ofi"][good]
    mid = (bid + ask) / 2
    pad = max(WINDOWS) + 1
    grid = np.arange(lo + pad, hi - max(FILL_H) - max(MARKOUT_H) - 1, 1.0)
    k = np.searchsorted(T, grid, "right") - 1
    ok = (k >= 0) & (grid - T[np.maximum(k, 0)] <= STALE_SEC)
    for s_ns, e_ns in ev.binance_gaps(cfg, day):
        midnight = pd.Timestamp(day, tz="UTC").value
        s0, e0 = (s_ns - midnight) / 1e9, (e_ns - midnight) / 1e9
        ok &= ~((grid + max(FILL_H) + max(MARKOUT_H) >= s0) & (grid - max(WINDOWS) <= e0))
    grid, k = grid[ok], k[ok]
    n = len(grid)

    # ---- common (side-free) pieces
    def mid_at(x):
        return mid[np.maximum(np.searchsorted(T, x, "right") - 1, 0)]
    m0 = mid[k]
    ret = {w: (m0 / mid_at(grid - w) - 1) * 1e4 for w in WINDOWS}
    sec = np.arange(lo, hi + 1, 1.0)
    msec = mid_at(sec)
    r1 = np.r_[0.0, np.diff(np.log(msec))] * 1e4
    crv = np.r_[0.0, np.cumsum(r1 ** 2)]
    gi = (grid - lo).astype(int)
    rv60 = crv[gi + 1] - crv[gi + 1 - 60]
    cofi = np.r_[0.0, np.cumsum(ofi)]
    ofi_w = {w: cofi[np.searchsorted(T, grid, "right")] - cofi[np.searchsorted(T, grid - w, "right")]
             for w in WINDOWS}
    spread_ticks = np.maximum(np.round((ask[k] - bid[k]) / TICK), 1)
    hour = 2 * np.pi * (grid % 86400) / 86400
    hk = hawkes_states(model, t, dim, grid)
    perm = np.random.default_rng(int(day.replace("-", ""))).permutation(n)

    by_side = {}
    for s_, tag in ((1, "buy"), (-1, "sell")):
        m = sgn == s_
        tt, vv = t[m], size[m]
        cn, cv = np.r_[0, np.arange(1, m.sum() + 1)], np.r_[0.0, np.cumsum(vv)]
        i_g = np.searchsorted(tt, grid, "left")
        by_side[tag] = {
            "n": {w: cn[i_g] - cn[np.searchsorted(tt, grid - w, "left")] for w in WINDOWS},
            "v": {w: cv[i_g] - cv[np.searchsorted(tt, grid - w, "left")] for w in WINDOWS},
            "since": np.where(i_g > 0, grid - tt[np.maximum(i_g - 1, 0)], 600.0),
            "t": tt, "vwap": vwap[m], "size": vv}

    K = model.K
    rows = []
    for is_sell in (1, 0):
        hit, oth = ("buy", "sell") if is_sell else ("sell", "buy")
        sg = 1.0 if is_sell else -1.0                       # orientation: + = towards our order being hit
        price = ask[k] if is_sell else bid[k]
        q_ahead, q_opp = (asz[k], bsz[k]) if is_sell else (bsz[k], asz[k])
        lam_h, lam_o = (hk["lam_b"], hk["lam_s"]) if is_sell else (hk["lam_s"], hk["lam_b"])
        mu_h, mu_o = (hk["mu_b"], hk["mu_s"]) if is_sell else (hk["mu_s"], hk["mu_b"])
        jh, jo = (0, 1) if is_sell else (1, 0)
        d = {"day": np.repeat(day, n), "g": grid, "is_sell": np.full(n, float(is_sell)),
             "log_q_ahead": np.log1p(q_ahead), "log_q_opp": np.log1p(q_opp),
             "qimb": (q_opp - q_ahead) / np.maximum(q_opp + q_ahead, 1e-12),
             "log_spread_ticks": np.log(spread_ticks), "rv_60": rv60,
             "tod_s1": np.sin(hour), "tod_c1": np.cos(hour), "tod_s2": np.sin(2 * hour), "tod_c2": np.cos(2 * hour),
             "log_since_hit": np.log1p(by_side[hit]["since"]), "log_since_oth": np.log1p(by_side[oth]["since"])}
        for w in WINDOWS:
            d[f"ofi_{w}"] = sg * ofi_w[w]
            d[f"ret_{w}"] = sg * ret[w]
            d[f"log_n_hit_{w}"] = np.log1p(by_side[hit]["n"][w])
            d[f"log_n_oth_{w}"] = np.log1p(by_side[oth]["n"][w])
            d[f"log_v_hit_{w}"] = np.log1p(by_side[hit]["v"][w])
            d[f"log_v_oth_{w}"] = np.log1p(by_side[oth]["v"][w])
        d["hk_loglam_hit"], d["hk_loglam_oth"] = np.log(lam_h), np.log(lam_o)
        d["hk_imb"] = (lam_h - lam_o) / np.maximum(lam_h + lam_o, 1e-12)
        for h in FILL_H:
            eh, eo = (hk[f"E_b_{h}"], hk[f"E_s_{h}"]) if is_sell else (hk[f"E_s_{h}"], hk[f"E_b_{h}"])
            d[f"hk_logE_hit_{h}"], d[f"hk_logE_oth_{h}"] = np.log(np.maximum(eh, 1e-9)), np.log(np.maximum(eo, 1e-9))
        d["hk_endo_hit"], d["hk_endo_oth"] = 1 - mu_h / lam_h, 1 - mu_o / lam_o
        for c in HAWKES:
            d[c.replace("hk_", "pl_")] = d[c][perm]
        for kk in range(K):
            d[f"dk_hit_{kk}"] = np.log1p(hk["S"][:, jh * K + kk])
            d[f"dk_oth_{kk}"] = np.log1p(hk["S"][:, jo * K + kk])

        # ---- targets
        hs = by_side[hit]
        if is_sell:
            tf = _fill_times(grid, price, q_ahead, hs["t"], hs["vwap"], hs["size"], T, ask, float(max(FILL_H)))
        else:
            tf = _fill_times(grid, -price, q_ahead, hs["t"], -hs["vwap"], hs["size"], T, -bid, float(max(FILL_H)))
        for h in FILL_H:
            d[f"fill_{h}"] = (tf <= grid + h).astype(float)
        filled = np.isfinite(tf) & (tf <= grid + max(FILL_H))
        for h in MARKOUT_H:
            mm = mid_at(np.where(filled, tf + h, grid))
            d[f"mo_{h}"] = np.where(filled, sg * (mm - price) / price * 1e4, np.nan)
        d["t_fill"] = np.where(filled, tf - grid, np.nan)
        # post-or-cross: post for up to 10 s, cross at 10 s if not filled, versus crossing now (bps of mid at g;
        # > 0 = posting was cheaper)
        f10 = tf <= grid + 10
        j10 = np.maximum(np.searchsorted(T, grid + 10, "right") - 1, 0)
        if is_sell:
            d["save_10"] = (np.where(f10, ask[k], bid[j10]) - bid[k]) / m0 * 1e4
        else:
            d["save_10"] = (ask[k] - np.where(f10, bid[k], ask[j10])) / m0 * 1e4
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def load_day(cfg, day, model, cache):
    p = cache / f"{day}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:          # closes the file (Windows cannot replace an open file)
            if int(z["_version"]) == VERSION:
                D = pd.DataFrame({c: z[c] for c in z.files if c not in ("_version", "_day")})
                D.insert(0, "day", str(z["_day"]))
                return D
    D = day_table(cfg, day, model)
    tmp = p.with_name(p.stem + "_tmp.npz")
    np.savez_compressed(tmp, _version=VERSION, _day=day,
                        **{c: D[c].to_numpy(np.float32 if c not in ("g",) else np.float64)
                           for c in D.columns if c != "day"})
    for attempt in range(30):                              # antivirus may hold the new file for a moment
        try:
            tmp.replace(p)
            break
        except PermissionError:
            if attempt == 29:
                raise
            time.sleep(1)
    return D


# ------------------------------------------------------------------ statistics ----
def day_boot(per_day_sum, per_day_n, B=4000, seed=0):
    rng = np.random.default_rng(seed)
    s, c = np.asarray(per_day_sum), np.asarray(per_day_n)
    idx = rng.integers(0, len(s), (B, len(s)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(m, [2.5, 97.5])


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan


def comparison(E, la, lb, lag):
    """la, lb: per-row losses of A and B on E (aligned). Gain = lb - la (positive: A better)."""
    G = pd.DataFrame({"day": E["day"].to_numpy(), "g": E["g"].to_numpy(), "d": lb - la, "lb": lb})
    G = G.groupby(["day", "g"], sort=True)[["d", "lb"]].mean().reset_index()
    # Newey-West t of the pooled mean: autocovariances within each day (lags do not cross days)
    N = len(G)
    mean = G["d"].mean()
    var = 0.0
    for dd, x in G.groupby("day")["d"]:
        u = x.to_numpy() - mean
        s = u @ u
        for l_ in range(1, min(lag, len(u) - 1) + 1):
            s += 2 * (1 - l_ / (lag + 1)) * (u[l_:] @ u[:-l_])
        var += s
    t = mean / np.sqrt(var / N ** 2) if var > 0 else np.nan
    pd_ = G.groupby("day")["d"].agg(["sum", "count", "mean"])
    lo_, hi_ = day_boot(pd_["sum"], pd_["count"])
    same = int((np.sign(pd_["mean"]) == np.sign(mean)).sum())
    return {"gain": mean, "gain_pct": 100 * mean / G["lb"].mean(), "nw_t": t, "day_ci_lo": lo_, "day_ci_hi": hi_,
            "same_sign_days": same, "days": len(pd_), "n_seconds": N}, pd_["mean"]


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-sets", nargs="*", default=["train"])
    ap.add_argument("--eval-sets", nargs="*", default=["validation"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--step", type=int, default=2, help="use every step-th second (memory; default 2)")
    ap.add_argument("--no-gbm", action="store_true")
    a = ap.parse_args()

    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cfg = ev.load_config()
    model = HawkesModel.from_json(ROOT / "results" / "hawkes" / "binance_signal_model.json", "binance")
    cache = ROOT / "data" / "processed" / "fill" / "binance"
    cache.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / "signal"
    out.mkdir(parents=True, exist_ok=True)
    fit_days = ev.days(cfg, "binance", a.fit_sets, need_book=True)
    eval_days = ev.days(cfg, "binance", a.eval_sets, need_book=True)
    if set(fit_days) & set(eval_days):
        sys.exit("fit and evaluation days overlap")
    print(f"fill analysis (BTCUSDT): fit on {len(fit_days)} days {a.fit_sets}, scored on {len(eval_days)} days "
          f"{a.eval_sets}: {', '.join(eval_days)}")

    def load(days_):
        parts = []
        for d in days_:
            t0 = time.time()
            D = load_day(cfg, d, model, cache)
            if a.step > 1:
                D = D[(D["g"].astype(int) % a.step) == 0]
            parts.append(D)
            print(f"  {d}: {len(D) // 2} seconds, fill within 10 s {D['fill_10'].mean():.1%}, "
                  f"markout 10 s {np.nanmean(D['mo_10']):+.3f} bps ({time.time() - t0:.0f} s)")
        return pd.concat(parts, ignore_index=True)

    F, E = load(fit_days), load(eval_days)
    for D in (F, E):
        bad = ~np.isfinite(D[BASE + HAWKES + PLACEBO + DECAY].to_numpy(float)).all(1)
        D.drop(index=D.index[bad], inplace=True)
        D.reset_index(drop=True, inplace=True)

    score_rows, comp_rows, day_rows, coef_rows = [], [], [], []
    for tgt in TARGETS:
        is_fill = tgt.startswith("fill")
        Fi = F if is_fill else F[np.isfinite(F[tgt])].reset_index(drop=True)
        Ei = E if is_fill else E[np.isfinite(E[tgt])].reset_index(drop=True)
        yF, yE = Fi[tgt].to_numpy(float), Ei[tgt].to_numpy(float)
        print(f"\n==== {tgt}: {len(Fi)} fit rows, {len(Ei)} scored rows; "
              + (f"fill rate fit {yF.mean():.1%}, scored {yE.mean():.1%}" if is_fill else
                 f"mean {yE.mean():+.3f} bps, sd {yE.std():.3f}"))
        losses, preds = {}, {}
        for name, cols in SETS.items():
            if is_fill:
                m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
                m.fit(Fi[cols].to_numpy(float), yF)
                p = m.predict_proba(Ei[cols].to_numpy(float))[:, 1]
                losses[name] = logloss(yE, p)
                score_rows.append({"target": tgt, "set": name, "log_loss": losses[name].mean(),
                                   "auc": auc(yE, p), "base_rate_log_loss": logloss(yE, np.full_like(yE, yF.mean())).mean()})
                coefs = m[-1].coef_[0]
            else:
                m = make_pipeline(StandardScaler(), LinearRegression())
                m.fit(Fi[cols].to_numpy(float), yF)
                p = m.predict(Ei[cols].to_numpy(float))
                preds[name] = p
                losses[name] = (yE - p) ** 2
                score_rows.append({"target": tgt, "set": name, "mse": losses[name].mean(),
                                   "r2_oos_%": 100 * (1 - losses[name].mean() / ((yE - yF.mean()) ** 2).mean())})
                coefs = m[-1].coef_
            if name in ("base+hawkes", "base+decay+hawkes"):
                coef_rows += [{"target": tgt, "set": name, "feature": c, "coef_per_sd": v} for c, v in zip(cols, coefs)]
            print(f"  {name:>18}: " + ", ".join(f"{k_} {v:.5g}" for k_, v in score_rows[-1].items()
                                                  if k_ not in ("target", "set")))
        if is_fill and not a.no_gbm:
            from sklearn.ensemble import HistGradientBoostingClassifier
            rng = np.random.default_rng(0)
            sub = rng.choice(len(Fi), min(len(Fi), 1_500_000), replace=False)
            for name in ("base", "base+hawkes"):
                cols = SETS[name]
                gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                    early_stopping=True, validation_fraction=0.1, random_state=0)
                gb.fit(Fi[cols].to_numpy(np.float32)[sub], yF[sub])
                p = gb.predict_proba(Ei[cols].to_numpy(np.float32))[:, 1]
                losses[f"GBM {name}"] = logloss(yE, p)
                score_rows.append({"target": tgt, "set": f"GBM {name}", "log_loss": losses[f"GBM {name}"].mean(),
                                   "auc": auc(yE, p)})
                print(f"  {'GBM ' + name:>18}: log_loss {losses[f'GBM {name}'].mean():.5g}, auc {score_rows[-1]['auc']:.5g}")
        if tgt == "save_10" and not a.no_gbm:
            from sklearn.ensemble import HistGradientBoostingRegressor
            rng = np.random.default_rng(0)
            sub = rng.choice(len(Fi), min(len(Fi), 1_500_000), replace=False)
            for name in ("base", "base+hawkes"):
                cols = SETS[name]
                gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                   early_stopping=True, validation_fraction=0.1, random_state=0)
                gb.fit(Fi[cols].to_numpy(np.float32)[sub], yF[sub])
                p = gb.predict(Ei[cols].to_numpy(np.float32))
                preds[f"GBM {name}"] = p
                losses[f"GBM {name}"] = (yE - p) ** 2
                score_rows.append({"target": tgt, "set": f"GBM {name}", "mse": losses[f"GBM {name}"].mean(),
                                   "r2_oos_%": 100 * (1 - losses[f"GBM {name}"].mean() / ((yE - yF.mean()) ** 2).mean())})
                print(f"  {'GBM ' + name:>18}: mse {score_rows[-1]['mse']:.5g}, r2_oos_% {score_rows[-1]['r2_oos_%']:.5g}")
        pairs = COMPARE + ([("GBM base+hawkes", "GBM base"), ("GBM base", "base+hawkes")]
                           if f"GBM base" in losses else [])
        lag = NW_LAG["fill" if is_fill else "mo"]
        print(f"  comparisons (gain = loss of B minus loss of A; positive = A forecasts better; NW lag {lag} s):")
        for A_, B_ in pairs:
            c, per_day = comparison(Ei, losses[A_], losses[B_], lag)
            comp_rows.append({"target": tgt, "A": A_, "B": B_, **c})
            day_rows += [{"target": tgt, "A": A_, "B": B_, "day": dd, "gain": v} for dd, v in per_day.items()]
            print(f"    {A_} vs {B_}: gain {c['gain']:+.3g} ({c['gain_pct']:+.3f}% of B's loss), NW t {c['nw_t']:.2f}, "
                  f"days resampled [{c['day_ci_lo']:+.3g}, {c['day_ci_hi']:+.3g}], same sign on "
                  f"{c['same_sign_days']} of {c['days']} days")
        if tgt == "save_10":
            print(f"  post-or-cross rule (bps per order, versus always crossing now; always posting: {yE.mean():+.4f}, "
                  f"perfect foresight: {np.maximum(yE, 0).mean():+.4f}):")
            real = {nm: np.where(pr > 0, yE, 0.0) for nm, pr in preds.items()}
            for nm, r in real.items():
                score_rows.append({"target": "rule_10", "set": nm, "saving_bps": r.mean(),
                                   "share_posted": float((preds[nm] > 0).mean())})
                print(f"    {nm:>18}: saving {r.mean():+.4f} bps, posts {100 * (preds[nm] > 0).mean():.1f}% of the time")
            for A_, B_ in [x for x in pairs if x[0] in real and x[1] in real]:
                c, per_day = comparison(Ei, -real[A_], -real[B_], lag)
                comp_rows.append({"target": "rule_10", "A": A_, "B": B_, **c})
                day_rows += [{"target": "rule_10", "A": A_, "B": B_, "day": dd, "gain": v} for dd, v in per_day.items()]
                print(f"    rule {A_} minus rule {B_}: {c['gain']:+.4f} bps per order, NW t {c['nw_t']:.2f}, days resampled "
                      f"[{c['day_ci_lo']:+.4f}, {c['day_ci_hi']:+.4f}], same sign on {c['same_sign_days']} of {c['days']} days")

    stem = f"binance_fill{a.tag}"
    pd.DataFrame(score_rows).to_csv(out / f"{stem}_scores.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / f"{stem}_comparisons.csv", index=False)
    pd.DataFrame(day_rows).to_csv(out / f"{stem}_by_day.csv", index=False)
    pd.DataFrame(coef_rows).to_csv(out / f"{stem}_coefficients.csv", index=False)
    C = pd.DataFrame(coef_rows)
    if len(C):
        print("\nlargest Hawkes coefficients (per SD, base+hawkes):")
        sel = C[(C.set == "base+hawkes") & C.feature.str.startswith("hk_")]
        print(sel.pivot(index="feature", columns="target", values="coef_per_sd").round(3).to_string())
    print(f"\nFiles: {out / (stem + '_comparisons.csv')} (+ _scores, _by_day, _coefficients)")


if __name__ == "__main__":
    main()
