r"""
validate_iex_signs.py  -  tracker task 1.1 (a gate): how reliable are the IEX buy/sell labels?

IEX DEEP has no aggressor flag, so iex_extract.py inferred each trade's side (quote rule, tick
rule as fallback). This script measures how good that is, using a near-ground-truth label:

  LIQUIDITY-TAKEN label: compare the displayed best quotes just before the trade with the book
  update that carries the trade's own timestamp. A buy removes size at the ask (the ask shrinks
  or moves up) at the trade price; a sell removes size at the bid. Trades against hidden or
  midpoint liquidity leave the displayed book unchanged and get no label (reported separately).

It reports, per day and overall:
  - message order: does IEX send a trade before or after its book update? (the extractor assumed
    "trade first"; if it is "update first" the extractor compared trades with post-trade quotes)
  - accuracy and coverage of: the extractor's label, the quote rule with pre-trade quotes, the
    quote rule with post-trade quotes, the tick rule, and Lee-Ready (pre-trade quotes + tick rule)
  - share of trades inside the spread / at the midpoint (likely hidden or midpoint executions)
  - price response: mean mid-price move (bps) after buys and after sells, for each label method,
    0.1 s to 30 s later. Good labels separate buys and sells clearly.

Only training and validation days are used (test days stay untouched until the final evaluation).

Run from the project folder:
    python src\data\validate_iex_signs.py
    python src\data\validate_iex_signs.py --days 20260701 20260702
Outputs:
    results\eda\iex_sign_validation_by_day.csv
    results\eda\iex_sign_price_response.csv
    results\figures\iex_sign_price_response.png
    data\processed\iex\<date>\AAPL_sign_check.csv     (every trade with every label, for later use)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:                       # Python < 3.11
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]
TICK = 10_000
FLAG_CROSS = 0x08
HORIZONS = [0.1, 1, 5, 10, 30]
METHODS = ["extractor", "quote_pre", "quote_post", "tick", "lee_ready", "liquidity_taken"]


# ------------------------------------------------------------------ inputs ----
def load_config(path):
    if tomllib is None or not Path(path).exists():
        sys.exit(f"Could not read {path} (needs Python 3.11+ and config.toml in the project folder).")
    with open(path, "rb") as f:
        return tomllib.load(f)


def pick_days(extracted, symbol, cfg, days, include_test):
    folders = sorted(p for p in Path(extracted).iterdir() if p.is_dir() and re.fullmatch(r"\d{8}", p.name))
    folders = [p for p in folders if (p / f"{symbol}_book.csv").exists() and (p / f"{symbol}_trades.csv").exists()]
    if days:
        folders = [p for p in folders if p.name in set(days)]
    if not include_test:
        test = cfg.get("split", {}).get("iex", {}).get("test")
        if test:
            lo, hi = (d.replace("-", "") for d in test)
            dropped = [p.name for p in folders if lo <= p.name <= hi]
            folders = [p for p in folders if not (lo <= p.name <= hi)]
            if dropped:
                print(f"Skipping test days {dropped[0]}..{dropped[-1]} (kept untouched until Phase 7).")
    return folders


def to_ticks(x):
    return np.round(pd.to_numeric(x, errors="coerce").to_numpy(float) * TICK)


def read_ts(series, path):
    s = series.astype(str)
    if s.str.contains("E", case=False).any():
        sys.exit(f"{path}: ts_ns looks like 1.78E+18 - the file was saved by Excel and the timestamps "
                 f"are destroyed. Re-run iex_extract.py for that day.")
    return pd.to_numeric(s, errors="coerce").to_numpy("int64")


def read_book(path):
    b = pd.read_csv(path, usecols=["ts_ns", "bid_price_1", "bid_size_1", "ask_price_1", "ask_size_1"], dtype=str)
    b = b.dropna()
    T = read_ts(b["ts_ns"], path)
    bp, ap = to_ticks(b["bid_price_1"]), to_ticks(b["ask_price_1"])
    bs = pd.to_numeric(b["bid_size_1"]).to_numpy(float)
    as_ = pd.to_numeric(b["ask_size_1"]).to_numpy(float)
    order = np.argsort(T, kind="mergesort")
    return T[order], bp[order], bs[order], ap[order], as_[order]


def read_trades(path):
    t = pd.read_csv(path, dtype=str)
    out = pd.DataFrame({
        "ts_ns": read_ts(t["ts_ns"], path),
        "price": to_ticks(t["price"]),
        "size": pd.to_numeric(t["size"]).to_numpy(float),
        "flags": pd.to_numeric(t["sale_flags"]).to_numpy("int64"),
        "side_extractor": pd.to_numeric(t["side"]).to_numpy("int64"),
        "rec_bid": to_ticks(t["bid"]),
        "rec_ask": to_ticks(t["ask"]),
    })
    return out.sort_values("ts_ns", kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------------ labels ----
def quote_rule(p, b, a):
    ok = ~(np.isnan(b) | np.isnan(a)) & (b < a)
    s = np.zeros(len(p), dtype=np.int64)
    s[ok & (2 * p > b + a)] = 1
    s[ok & (2 * p < b + a)] = -1
    return s


def tick_rule(p):
    s = np.zeros(len(p), dtype=np.int64)
    last_p, last_s = None, 0
    for i, x in enumerate(p):
        if last_p is not None:
            if x > last_p:
                last_s = 1
            elif x < last_p:
                last_s = -1
        s[i] = last_s
        last_p = x
    return s


def analyse_day(folder, symbol):
    T, bp, bs, ap, as_ = read_book(folder / f"{symbol}_book.csv")
    tr = read_trades(folder / f"{symbol}_trades.csv")
    tr = tr[(tr["flags"] & FLAG_CROSS) == 0].reset_index(drop=True)      # auction prints have no aggressor
    tt, p = tr["ts_ns"].to_numpy(), tr["price"].to_numpy()

    i0 = np.searchsorted(T, tt, side="left") - 1         # last book state strictly before the trade
    i1 = np.searchsorted(T, tt, side="right") - 1        # last book state at the trade's timestamp
    has_pre = i0 >= 0
    j0 = np.where(has_pre, i0, 0)
    j1 = np.where(i1 >= 0, i1, 0)
    same = has_pre & (i1 > i0) & (T[j1] == tt)           # a book update carries the trade's timestamp

    b0, a0, bs0, as0 = (np.where(has_pre, x[j0], np.nan) for x in (bp, ap, bs, as_))
    b1, a1, bs1, as1 = (np.where(same, x[j1], np.nan) for x in (bp, ap, bs, as_))

    with np.errstate(invalid="ignore"):
        took_ask = same & (p >= a0) & ((a1 > a0) | ((a1 == a0) & (as1 < as0)))
        took_bid = same & (p <= b0) & ((b1 < b0) | ((b1 == b0) & (bs1 < bs0)))
    lt = np.where(took_ask & ~took_bid, 1, np.where(took_bid & ~took_ask, -1, 0))

    post_b, post_a = np.where(same, b1, b0), np.where(same, a1, a0)
    tick = tick_rule(p)
    q_pre = quote_rule(p, b0, a0)
    lab = {
        "extractor": tr["side_extractor"].to_numpy(),
        "quote_pre": q_pre,
        "quote_post": quote_rule(p, post_b, post_a),
        "tick": tick,
        "lee_ready": np.where(q_pre != 0, q_pre, tick),
        "liquidity_taken": lt,
    }

    # message order: were the extractor's recorded quotes the pre-trade or the post-trade ones?
    changed = same & ((b0 != b1) | (a0 != a1))
    rb, ra = tr["rec_bid"].to_numpy(), tr["rec_ask"].to_numpy()
    eq_pre = changed & (rb == b0) & (ra == a0)
    eq_post = changed & (rb == b1) & (ra == a1)

    n = len(tr)
    has_lt = lt != 0
    row = {"date": folder.name, "trades": n,
           "book_update_at_trade_time_pct": 100 * same.mean() if n else np.nan,
           "liquidity_taken_labelled_pct": 100 * has_lt.mean() if n else np.nan,
           "inside_spread_pct": 100 * np.nanmean((p > b0) & (p < a0)) if n else np.nan,
           "at_midpoint_pct": 100 * np.nanmean(2 * p == b0 + a0) if n else np.nan,
           "order_checked": int((eq_pre | eq_post).sum()),
           "trade_before_update_pct": 100 * eq_pre.sum() / max(1, (eq_pre | eq_post).sum())}
    counts = {}
    for m in METHODS[:-1]:
        s = lab[m]
        both = has_lt & (s != 0)
        counts[m] = (int((s[both] == lt[both]).sum()), int(both.sum()), int(has_lt.sum()))
        row[f"acc_{m}"] = 100 * counts[m][0] / max(1, counts[m][1])
        row[f"cov_{m}"] = 100 * counts[m][1] / max(1, counts[m][2])

    # price response after each label
    mid = (bp + ap) / 2
    m0 = np.where(has_pre, mid[j0], np.nan)
    resp = []
    for h in HORIZONS:
        k = np.searchsorted(T, tt + int(h * 1e9), side="right") - 1
        mv = (mid[np.maximum(k, 0)] - m0) / m0 * 1e4
        for m in METHODS:
            s = lab[m]
            for side in (1, -1):
                sel = (s == side) & ~np.isnan(mv)
                resp.append((m, h, side, float(mv[sel].sum()), int(sel.sum())))

    detail = pd.DataFrame({"ts_ns": tt, "price": p / TICK, "size": tr["size"],
                           "bid_before": b0 / TICK, "ask_before": a0 / TICK, **{f"side_{m}": lab[m] for m in METHODS}})
    return row, counts, resp, detail


# ------------------------------------------------------------------ report ----
def main():
    ap_ = argparse.ArgumentParser(description="Validate IEX trade-sign labels (task 1.1).")
    ap_.add_argument("--config", default=str(ROOT / "config.toml"))
    ap_.add_argument("--days", nargs="*", help="YYYYMMDD folders to use (default: all train + validation days)")
    ap_.add_argument("--include-test", action="store_true", help="also use test days (not recommended)")
    ap_.add_argument("--detail-only", action="store_true",
                     help="only write the per-day <SYM>_sign_check.csv files (e.g. for test days); "
                          "leave the task 1.1 summary tables and figures unchanged")
    a = ap_.parse_args()

    cfg = load_config(a.config)
    symbol = cfg.get("iex", {}).get("symbol", "AAPL")
    extracted = cfg["paths"]["iex_extracted"]
    folders = pick_days(extracted, symbol, cfg, a.days, a.include_test)
    if not folders:
        sys.exit(f"No extracted days found in {extracted}")

    rows, tot, resp_all = [], {}, []
    for f in folders:
        row, counts, resp, detail = analyse_day(f, symbol)
        rows.append(row)
        resp_all += resp
        for m, (c, n, d) in counts.items():
            tc, tn, td = tot.get(m, (0, 0, 0))
            tot[m] = (tc + c, tn + n, td + d)
        out = ROOT / "data" / "processed" / "iex" / f.name
        out.mkdir(parents=True, exist_ok=True)
        detail.to_csv(out / f"{symbol}_sign_check.csv", index=False)
        print(f"  {f.name}: {row['trades']:,} trades | trade before update {row['trade_before_update_pct']:.1f}% "
              f"| liquidity-taken label on {row['liquidity_taken_labelled_pct']:.1f}% "
              f"| extractor accuracy {row['acc_extractor']:.1f}%")

    if a.detail_only:
        print(f"\n{len(rows)} day(s): sign files written; summary tables left unchanged (--detail-only)")
        return
    eda, figs = ROOT / "results" / "eda", ROOT / "results" / "figures"
    eda.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    by_day = pd.DataFrame(rows)
    by_day.round(2).to_csv(eda / "iex_sign_validation_by_day.csv", index=False)

    r = pd.DataFrame(resp_all, columns=["method", "horizon_s", "side", "sum_bps", "n"])
    r = r.groupby(["method", "horizon_s", "side"], as_index=False)[["sum_bps", "n"]].sum()
    r["mean_bps"] = r["sum_bps"] / r["n"].where(r["n"] > 0)
    piv = r.pivot_table(index=["method", "horizon_s"], columns="side", values="mean_bps").rename(
        columns={1: "after_buys_bps", -1: "after_sells_bps"}).reset_index()
    piv["buy_minus_sell_bps"] = piv["after_buys_bps"] - piv["after_sells_bps"]
    piv.round(4).to_csv(eda / "iex_sign_price_response.csv", index=False)

    # ---- summary ----
    n_order = by_day["order_checked"].sum()
    tbu = (by_day["trade_before_update_pct"] * by_day["order_checked"]).sum() / max(1, n_order)
    w = by_day["trades"] / by_day["trades"].sum()
    print("\n================ IEX trade-sign validation ================")
    print(f"days: {len(by_day)}   trades (excluding auction prints): {by_day['trades'].sum():,}")
    print(f"trades with a book update at the same timestamp : {(by_day['book_update_at_trade_time_pct'] * w).sum():.1f}%")
    print(f"labelled by liquidity taken (displayed book)     : {(by_day['liquidity_taken_labelled_pct'] * w).sum():.1f}%")
    print(f"inside the spread / exactly at the midpoint      : {(by_day['inside_spread_pct'] * w).sum():.1f}% / "
          f"{(by_day['at_midpoint_pct'] * w).sum():.1f}%")
    print(f"message order (n={n_order:,}): trade BEFORE its book update in {tbu:.1f}% of checkable cases")
    print("\naccuracy against the liquidity-taken label (coverage = share of those trades the method labels):")
    for m in METHODS[:-1]:
        c, n, d = tot[m]
        print(f"   {m:<12} accuracy {100 * c / max(1, n):5.1f}%   coverage {100 * n / max(1, d):5.1f}%")
    print("\nprice response, buys minus sells (bps):")
    sub = piv.pivot(index="method", columns="horizon_s", values="buy_minus_sell_bps").reindex(METHODS)
    print(sub.round(3).to_string())

    acc = 100 * tot["extractor"][0] / max(1, tot["extractor"][1])
    print("\nVERDICT")
    if n_order:
        print("  - " + ("IEX sends the trade before its book update: the extractor's ordering assumption holds."
                        if tbu >= 90 else
                        "IEX sends the book update before the trade: the extractor compared trades with post-trade "
                        "quotes. Re-label with pre-trade quotes (quote_pre / lee_ready / liquidity_taken)."
                        if tbu <= 10 else
                        "Message order is mixed; prefer the liquidity-taken label where it exists."))
    print(f"  - extractor labels agree with the liquidity-taken label on {acc:.1f}% of comparable trades "
          + ("-> gate 1.1 PASSES." if acc >= 90 else "-> below 90%: switch the Hawkes events to the best method above."))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for m in METHODS:
            d = piv[piv["method"] == m].sort_values("horizon_s")
            ax.plot(d["horizon_s"], d["buy_minus_sell_bps"], marker="o", label=m)
        ax.set_xscale("log")
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xlabel("seconds after the trade")
        ax.set_ylabel("mid move after buys minus after sells (bps)")
        ax.set_title(f"{symbol} on IEX: price response by trade-sign method")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figs / "iex_sign_price_response.png", dpi=150)
        print(f"\nFigure: {figs / 'iex_sign_price_response.png'}")
    except ImportError:
        print("\n(matplotlib not installed: figure skipped)")
    print(f"Tables: {eda / 'iex_sign_validation_by_day.csv'}, {eda / 'iex_sign_price_response.csv'}")


if __name__ == "__main__":
    main()
