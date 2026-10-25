r"""
hawkes_gof.py  -  tracker task 2.2: goodness of fit and robustness of the Hawkes models.

1. Time-rescaling test. If a model is right, the compensator increments between consecutive events
   of each side, tau_n = Lambda_i(t_n) - Lambda_i(t_{n-1}), are independent Exp(1) draws.
   Reported per model and side, on training and validation days:
     mean and variance (both 1 if correct), KS distance to Exp(1) (0 = perfect; with millions of
     events every p-value is ~0, so the distance itself is what to compare), lag-1 autocorrelation
     (0 if independent), share of residuals beyond the Exp(1) 99% quantile (1% if correct).
   Q-Q plot of residual quantiles against Exp(1).
2. Robustness refits of the sum-of-exponentials model:
     block_5min   baseline constant per 5 minutes instead of 30 -> does the 10 s component shrink?
                  (if yes, part of it was intraday seasonality inside the 30-minute blocks)
     merge_1ms    same-side orders within 1 ms of the previous one merged -> is the 1 ms component
     merge_5ms    within 5 ms                                                 order splitting?
     slow_100s    an extra 100 s time scale -> is there excitation slower than 10 s?
     midpoint     (IEX only) midpoint trades included with tick-rule signs (task 1.1 robustness)
   For each: gain over a Poisson model with the same baseline (train, validation), branching matrix,
   spectral radius, and the self-excitation weight at each time scale.

Run from the project folder (fit_summary / JSON files from task 2.1 are used as starting points):
    python src\hawkes\hawkes_gof.py --market iex
    python src\hawkes\hawkes_gof.py --market binance --variants base block_5min merge_1ms
Outputs:
    results\hawkes\<market>_gof.csv, <market>_robustness.csv
    results\figures\hawkes_<market>_qq.png
"""
import argparse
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
VARIANTS = {
    "base":       dict(block=1800.0, merge_ms=0.0, betas=H.SUMEXP_BETAS, midpoint=False),
    "block_5min": dict(block=300.0, merge_ms=0.0, betas=H.SUMEXP_BETAS, midpoint=False),
    "merge_1ms":  dict(block=1800.0, merge_ms=1.0, betas=H.SUMEXP_BETAS, midpoint=False),
    "merge_5ms":  dict(block=1800.0, merge_ms=5.0, betas=H.SUMEXP_BETAS, midpoint=False),
    "slow_100s":  dict(block=1800.0, merge_ms=0.0, betas=H.SUMEXP_BETAS + [0.01], midpoint=False),
    "midpoint":   dict(block=1800.0, merge_ms=0.0, betas=H.SUMEXP_BETAS, midpoint=True),
}
SIDES = ["buy", "sell"]


# ------------------------------------------------------------------ residuals ----
def residuals(ds, res, mu_list):
    """Time-rescaled waiting times per side: [buy array, sell array]."""
    betas = np.asarray(res["betas"], float)
    A = res["alpha"]
    out = [[], []]
    for di, (t, d) in enumerate(zip(ds.t, ds.dim)):
        if len(t) == 0:
            continue
        kern = np.zeros((2, len(t)))
        for j in (0, 1):
            m = (d == j).astype(float)
            Nj = np.cumsum(m) - m                              # events of type j strictly before
            for k, b in enumerate(betas):
                if A[0, j, k] <= 0 and A[1, j, k] <= 0:
                    continue
                C = Nj - H.excitation(t, m, b) / b             # integrated kernel up to t (left limit)
                for i in (0, 1):
                    if A[i, j, k] > 0:
                        kern[i] += A[i, j, k] * C
        bidx = np.clip(((t - ds.lo) // ds.block).astype(int), 0, ds.nb - 1)
        for i in (0, 1):
            mu = mu_list[i][di]
            cum = np.concatenate(([0.0], np.cumsum(mu * ds.block)))
            Lam = cum[bidx] + mu[bidx] * (t - (ds.lo + bidx * ds.block)) + kern[i]
            Li = Lam[d == i]
            if len(Li):
                out[i].append(np.diff(np.concatenate(([0.0], Li))))
    return [np.concatenate(x) if x else np.array([]) for x in out]


def gof_stats(r):
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return {}
    q99 = -np.log(0.01)
    return {"n": len(r), "mean (1)": r.mean(), "variance (1)": r.var(),
            "KS distance": stats.kstest(r, "expon").statistic,
            "lag-1 autocorr (0)": float(np.corrcoef(r[:-1], r[1:])[0, 1]),
            "share > Exp q99 (1%)": 100 * float((r > q99).mean())}


# ------------------------------------------------------------------ helpers ----
def load_json(market, model):
    p = ROOT / "results" / "hawkes" / f"{market}_{model}.json"
    if not p.exists():
        return None
    with open(p) as f:
        j = json.load(f)
    return {"betas": j["betas_per_second"], "alpha": np.array(j["alpha[i][j][k]"], float)}


def scale_columns(res):
    cols = {}
    for k, b in enumerate(res["betas"]):
        lab = f"{1 / b:g}s"
        cols[f"buy<-buy {lab}"] = res["alpha"][0, 0, k]
        cols[f"sell<-sell {lab}"] = res["alpha"][1, 1, k]
    return cols


def warm_for(betas, base):
    """Starting alpha for a kernel grid, taken from a fitted base model where the decays match."""
    if base is None:
        return None
    a = np.full((2, 2, len(betas)), 0.02)
    for k, b in enumerate(betas):
        if b in base["betas"]:
            a[:, :, k] = np.maximum(base["alpha"][:, :, base["betas"].index(b)], 1e-4)
    return {"alpha": a}


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Hawkes goodness of fit and robustness (task 2.2)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--max-days", type=int, default=None)
    ap.add_argument("--variants", nargs="*", default=None, help=f"subset of {list(VARIANTS)} (default: all)")
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    variants = a.variants or [v for v in VARIANTS if not (v == "midpoint" and a.market != "iex")]
    t0 = time.time()
    print(f"[numba {'on' if H.HAVE_NUMBA else 'off - pip install numba makes this much faster'}]")

    # ---------------- 1. goodness of fit of the three models ----------------
    train, val = H.load_sets(cfg, a.market, max_days=a.max_days)
    print(f"{a.market}: {len(train.days)} train days ({train.n_events:,} events), "
          f"{len(val.days) if val else 0} validation days ({val.n_events if val else 0:,})")
    prev_exp, prev_sum = load_json(a.market, "exp"), load_json(a.market, "sumexp")
    models = {"poisson": H.fit_model(train, val, [], "poisson")}
    if prev_exp:
        exp_betas = prev_exp["betas"]
    else:
        best = max((H.fit_model(train, val, [b], "exp", with_se=False) for b in H.EXP_GRID),
                   key=lambda r: r["loglik_train"])
        exp_betas = best["betas"]
    models["exp"] = H.fit_model(train, val, exp_betas, "exp", warm=prev_exp)
    models["sumexp"] = H.fit_model(train, val, H.SUMEXP_BETAS, "sumexp", warm=prev_sum)
    print(f"  base fits done ({time.time() - t0:,.0f}s)")

    gof_rows, qq = [], {}
    for name, r in models.items():
        for split, ds, mus in (("train", train, r["mu"]), ("validation", val, r.get("mu_val"))):
            if ds is None or not mus:
                continue
            res_sides = residuals(ds, r, mus)
            for i, x in enumerate(res_sides):
                gof_rows.append({"model": name, "data": split, "side": SIDES[i], **gof_stats(x)})
            if split == ("validation" if val else "train"):
                qq[name] = np.concatenate(res_sides)
    gof = pd.DataFrame(gof_rows)
    print(f"  residuals done ({time.time() - t0:,.0f}s)")

    # ---------------- 2. robustness of the sum-of-exponentials model ----------------
    rob_rows = []
    for v in variants:
        spec = VARIANTS[v]
        if v == "base":
            tr, va, pois, sx = train, val, models["poisson"], models["sumexp"]
        else:
            tr, va = H.load_sets(cfg, a.market, include_midpoint=spec["midpoint"], max_days=a.max_days,
                                 block=spec["block"], merge_ms=spec["merge_ms"])
            pois = H.fit_model(tr, va, [], "poisson")
            sx = H.fit_model(tr, va, spec["betas"], "sumexp", warm=warm_for(spec["betas"], models["sumexp"]),
                             with_se=False)
        A = sx["branching"]
        nv = va.n_events if va else 0
        rob_rows.append({
            "variant": v, "events_train": tr.n_events,
            "gain_vs_poisson_train": (sx["loglik_train"] - pois["loglik_train"]) / tr.n_events,
            "gain_vs_poisson_val": ((sx["loglik_val"] - pois["loglik_val"]) / nv) if nv else np.nan,
            "buy<-buy": A[0, 0], "buy<-sell": A[0, 1], "sell<-buy": A[1, 0], "sell<-sell": A[1, 1],
            "spectral_radius": sx["spectral_radius"], **scale_columns(sx)})
        print(f"  variant {v:<11} done ({time.time() - t0:,.0f}s)")
    rob = pd.DataFrame(rob_rows)

    # ---------------- output ----------------
    out, figs = ROOT / "results" / "hawkes", ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    gof.to_csv(out / f"{a.market}_gof.csv", index=False)
    rob.to_csv(out / f"{a.market}_robustness.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print(f"\n================ goodness of fit: {a.market} (time-rescaled residuals, ideal values in brackets) ======")
    print(gof.round(4).to_string(index=False))
    print(f"\n================ robustness of the sum-of-exponentials model: {a.market} ================")
    main_cols = ["variant", "events_train", "gain_vs_poisson_train", "gain_vs_poisson_val",
                 "buy<-buy", "buy<-sell", "sell<-buy", "sell<-sell", "spectral_radius"]
    print(rob[main_cols].round(4).to_string(index=False))
    print("\nself-excitation weight by time scale:")
    print(rob[["variant"] + [c for c in rob.columns if c.startswith(("buy<-buy ", "sell<-sell "))]]
          .round(4).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = 1 - np.logspace(-5, -0.0005, 300)[::-1]
        theo = -np.log(1 - p)
        fig, ax = plt.subplots(figsize=(5.8, 5.2))
        colors = {"poisson": "#999999", "exp": "#d2691e", "sumexp": "#1f6f8b"}
        for name, x in qq.items():
            if len(x):
                ax.plot(theo, np.quantile(x, p), color=colors[name], lw=1.8, label=name)
        ax.plot(theo, theo, "k--", lw=1, label="perfect fit")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Exp(1) quantile"); ax.set_ylabel("residual quantile")
        ax.set_title(f"{'AAPL (IEX)' if a.market == 'iex' else 'BTCUSDT'}: time-rescaled residuals"
                     f" ({'validation' if val else 'training'} days)")
        ax.legend(); fig.tight_layout(); fig.savefig(figs / f"hawkes_{a.market}_qq.png", dpi=150)
    except ImportError:
        pass
    print(f"\nTotal time {time.time() - t0:,.0f}s. Files in {out} and {figs}")


if __name__ == "__main__":
    main()
