r"""
iex_cross_section.py  -  tracker task 2.5: the Hawkes analysis for several IEX symbols side by side.

For every symbol (default AAPL NVDA INTC SPY AMZN), on its training and validation days:
  1. trade signs     task 1.1 check (writes <SYM>_sign_check.csv, needed for the Hawkes events):
                     share of trades taking displayed liquidity, at the midpoint, accuracy of the signs
  2. Hawkes fit      task 2.1: Poisson and sum-of-exponentials models (5 time scales, 30-min baseline);
                     gain per event on training and validation days, branching matrix, endogeneity,
                     where the self-excitation acts (time-scale shares)
  3. goodness of fit task 2.2 time-rescaling test on validation days (KS distance, variance, autocorrelation)
  4. prediction      task 3.2 out-of-sample test: does the Hawkes signal improve forecasts of mid returns and
                     net order flow over 1/5/10 s beyond the standard features?
No RL. The AAPL files of Phases 1-3 are not overwritten: results are written per symbol
(results\hawkes\iex_<SYM>_sumexp.json, results\signal\iex_<SYM>_signal_eval.csv) and in one table.

Run from the project folder after run_extract_more.py has extracted the symbols:
    python src\hawkes\iex_cross_section.py
    python src\hawkes\iex_cross_section.py --symbols NVDA SPY
Outputs: results\hawkes\iex_cross_section.csv, results\figures\iex_cross_section.png, per-symbol files.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "hawkes", "signal"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
import hawkes_mle as H  # noqa: E402
import hawkes_gof as G  # noqa: E402
import hawkes_signal as S  # noqa: E402
import validate_iex_signs as V  # noqa: E402

ROOT = ev.ROOT
SCALES = ["1ms", "10ms", "100ms", "1s", "10s"]


def sym_cfg(cfg, sym):
    c = copy.deepcopy(cfg)
    c.setdefault("iex", {})["symbol"] = sym
    return c


def sign_step(cfg, sym, force):
    folders = V.pick_days(cfg["paths"]["iex_extracted"], sym, cfg, None, False)
    rows = []
    for f in folders:
        out = ROOT / "data" / "processed" / "iex" / f.name / f"{sym}_sign_check.csv"
        row, _, _, detail = V.analyse_day(f, sym)
        rows.append(row)
        if force or not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            detail.to_csv(out, index=False)
    d = pd.DataFrame(rows)
    w = d["trades"] / d["trades"].sum()
    return {"days": len(d), "trades_per_day": d["trades"].mean(),
            "takes_displayed_liquidity_%": (d["liquidity_taken_labelled_pct"] * w).sum(),
            "at_midpoint_%": (d["at_midpoint_pct"] * w).sum(),
            "sign_accuracy_%": (d["acc_extractor"] * w).sum()}


def hawkes_step(cfg, sym):
    train, val = H.load_sets(cfg, "iex")
    warm = None
    jp = ROOT / "results" / "hawkes" / "iex_sumexp.json"
    if jp.exists():
        warm = {"alpha": np.array(json.load(open(jp))["alpha[i][j][k]"], float)}
    pois = H.fit_model(train, val, [], "poisson")
    sx = H.fit_model(train, val, H.SUMEXP_BETAS, "sumexp", warm=warm)
    out = ROOT / "results" / "hawkes" / f"iex_{sym}_sumexp.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(H.to_json(sx, train, val), f, indent=2)
    A, a = sx["branching"], sx["alpha"]
    self_k = a[0, 0] + a[1, 1]
    nv = val.n_events if val else 0
    row = {"orders_per_day": train.n_events / len(train.days),
           "gain_vs_poisson_train": (sx["loglik_train"] - pois["loglik_train"]) / train.n_events,
           "gain_vs_poisson_val": (sx["loglik_val"] - pois["loglik_val"]) / nv if nv else np.nan,
           "buy<-buy": A[0, 0], "buy<-sell": A[0, 1], "sell<-buy": A[1, 0], "sell<-sell": A[1, 1],
           "endogeneity": sx["spectral_radius"],
           **{f"self_share_{s}": v for s, v in zip(SCALES, self_k / max(self_k.sum(), 1e-12))}}
    if nv:                                                  # goodness of fit on validation days
        r = np.concatenate(G.residuals(val, sx, sx["mu_val"]))
        g = G.gof_stats(r)
        row.update({"gof_KS_val": g.get("KS distance"), "gof_variance_val": g.get("variance (1)"),
                    "gof_lag1_autocorr_val": g.get("lag-1 autocorr (0)")})
    return row, out


def signal_step(cfg, sym, json_path):
    model = S.HawkesModel.from_json(json_path, "iex")
    fit = pd.concat([S.day_features(cfg, "iex", d, model) for d in ev.days(cfg, "iex", ("train",))])
    test = pd.concat([S.day_features(cfg, "iex", d, model) for d in ev.days(cfg, "iex", ("validation",))])
    res, _ = S.evaluate(fit, test, "iex")
    res["market"] = f"{sym} (IEX)"
    res.to_csv(ROOT / "results" / "signal" / f"iex_{sym}_signal_eval.csv", index=False)
    row = {"median_spread_bps": float(np.nanmedian(test["spread_bps"])),
           "median_spread_ticks": float(np.nanmedian(test["spread_bps"] * test["mid"] / 1e4 / 0.01))}
    for _, r in res.iterrows():
        tag = ("ret" if r["target"].startswith("mid") else "flow") + f"_{int(r['horizon_s'])}s"
        row[f"R2_base_{tag}"] = r["R2_oos_baseline_%"]
        row[f"R2_gain_{tag}"] = r["R2_oos_both_%"] - r["R2_oos_baseline_%"]
        row[f"DM_t_{tag}"] = r["DM_t_both_vs_baseline"]
    return row


def main():
    ap = argparse.ArgumentParser(description="Hawkes cross-section of IEX symbols (task 2.5)")
    ap.add_argument("--symbols", nargs="*", default=["AAPL", "NVDA", "INTC", "SPY", "AMZN"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--force-signs", action="store_true", help="rewrite existing <SYM>_sign_check.csv files")
    a = ap.parse_args()
    base_cfg = ev.load_config(a.config)
    t0 = time.time()
    print(f"[numba {'on' if H.HAVE_NUMBA else 'off - pip install numba makes this much faster'}]")
    for d in ("hawkes", "signal", "figures"):
        (ROOT / "results" / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for sym in a.symbols:
        cfg = sym_cfg(base_cfg, sym)
        if not ev.days(cfg, "iex", ("train", "validation")):
            print(f"{sym}: no extracted days found - skipped")
            continue
        print(f"\n===== {sym} =====")
        row = {"symbol": sym}
        row.update(sign_step(cfg, sym, a.force_signs))
        print(f"  signs done ({time.time() - t0:,.0f}s): {row['trades_per_day']:,.0f} trades/day, "
              f"{row['takes_displayed_liquidity_%']:.1f}% take displayed liquidity, "
              f"{row['at_midpoint_%']:.1f}% at the midpoint, sign accuracy {row['sign_accuracy_%']:.1f}%")
        h, jp = hawkes_step(cfg, sym)
        row.update(h)
        print(f"  Hawkes done ({time.time() - t0:,.0f}s): {h['orders_per_day']:,.0f} signed orders/day, "
              f"endogeneity {h['endogeneity']:.3f}, gain vs Poisson {h['gain_vs_poisson_train']:.3f} / "
              f"{h['gain_vs_poisson_val']:.3f} (train / val)")
        row.update(signal_step(cfg, sym, jp))
        print(f"  prediction done ({time.time() - t0:,.0f}s): R2 gain for 1-s returns {row.get('R2_gain_ret_1s', np.nan):+.3f} "
              f"points (DM t {row.get('DM_t_ret_1s', np.nan):.2f})")
        rows.append(row)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "hawkes" / "iex_cross_section.csv", index=False)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = lambda cols, title: print(f"\n{title}\n" + df[["symbol"] + [c for c in cols if c in df]].round(3).to_string(index=False))
    show(["days", "trades_per_day", "orders_per_day", "takes_displayed_liquidity_%", "at_midpoint_%", "sign_accuracy_%",
          "median_spread_ticks", "median_spread_bps"], "================ data and trade signs ================")
    show(["endogeneity", "buy<-buy", "sell<-sell", "buy<-sell", "sell<-buy", "gain_vs_poisson_train", "gain_vs_poisson_val",
          "gof_KS_val", "gof_variance_val", "gof_lag1_autocorr_val"], "================ Hawkes model ================")
    show([f"self_share_{s}" for s in SCALES], "================ where self-excitation acts (share by time scale) ================")
    show([f"{p}_{t}" for t in ("ret_1s", "ret_5s", "ret_10s") for p in ("R2_base", "R2_gain", "DM_t")],
         "================ does the Hawkes signal improve price forecasts? (R2 in %, gain = both - baseline) ================")
    show([f"{p}_{t}" for t in ("flow_1s", "flow_5s", "flow_10s") for p in ("R2_base", "R2_gain", "DM_t")],
         "================ ... and order-flow forecasts? ================")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        x = np.arange(len(df))
        ax[0].bar(x, df["endogeneity"], color="#1f6f8b")
        ax[0].set_title("Endogeneity (share of orders triggered by orders)")
        ax[0].set_ylim(0, 1)
        bottom = np.zeros(len(df))
        for s, c in zip(SCALES, ["#08306b", "#2171b5", "#6baed6", "#fd8d3c", "#d94801"]):
            ax[1].bar(x, df[f"self_share_{s}"], bottom=bottom, color=c, label=s)
            bottom += df[f"self_share_{s}"].to_numpy()
        ax[1].set_title("Self-excitation by time scale")
        ax[1].legend(fontsize=7, ncol=5, loc="lower center")
        w = 0.27
        for i, h in enumerate((1, 5, 10)):
            col = f"R2_gain_ret_{h}s"
            if col in df:
                ax[2].bar(x + (i - 1) * w, df[col], w, label=f"{h} s")
        ax[2].axhline(0, color="k", lw=0.8)
        ax[2].set_title("Price-forecast R² gain from Hawkes (points)")
        ax[2].legend(fontsize=8)
        for a_ in ax:
            a_.set_xticks(x)
            a_.set_xticklabels(df["symbol"])
        fig.suptitle("IEX cross-section (training / validation days, July 2026)")
        fig.tight_layout()
        fig.savefig(ROOT / "results" / "figures" / "iex_cross_section.png", dpi=150)
    except ImportError:
        pass
    print(f"\nTotal time {time.time() - t0:,.0f}s. Table: {ROOT / 'results' / 'hawkes' / 'iex_cross_section.csv'}")


if __name__ == "__main__":
    main()
