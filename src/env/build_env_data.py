r"""
build_env_data.py  -  tracker task 1.3: the order book on a 1-second grid, joined with the signal
                      features of task 3.1, one compressed file per day for the execution environment.

For every second of the session (the grid of hawkes_signal.py) it stores
    bid_px, bid_sz, ask_px, ask_sz      top 10 levels (best first) from the last book update <= t
    fresh                               1 if that update is at most 5 s old (Binance; always 1 for IEX)
    mkt_buy_vol, mkt_sell_vol           market buy / sell volume in the second ending at t, (t-1, t]
    mkt_buy_n, mkt_sell_n               number of market buy / sell orders in that second
                                        (fills of passive limit orders and the size of the market's
                                         reaction to the agent are computed from these)
    feature columns                     everything in data\processed\signal\<market>\<date>.csv.gz
                                        (mid, spread, queue imbalance, OFI, trade-flow imbalance,
                                         past returns, lambda_buy/sell, hawkes_imb, hawkes_net_h, ...)
Binance: the book beyond the 10 recorded levels, rebuilt from diff-depth by binance_deep_book.py, is
appended as 13 extra levels (depth buckets out to 30 bps from the best price). Seconds where the rebuilt
book is not reliable (warm-up after a gap in the stream) are marked not fresh.
Days without a usable book (Binance exclude_book_days) are skipped.

Run from the project folder, after hawkes_signal.py:
    python src\env\build_env_data.py --market iex
    python src\env\build_env_data.py --market binance
Output: data\processed\env\<market>\<date>.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import events as ev  # noqa: E402

ROOT = ev.ROOT
LEVELS = 10
STALE_SEC = 5.0


def iex_levels(cfg, day):
    sym = cfg.get("iex", {}).get("symbol", "AAPL")
    p = Path(cfg["paths"]["iex_extracted"]) / day.replace("-", "") / f"{sym}_book.csv"
    cols = ["t_sec"] + [f"{s}_{q}_{k}" for k in range(1, LEVELS + 1) for s in ("bid", "ask") for q in ("price", "size")]
    b = pd.read_csv(p, usecols=cols)
    b = b.sort_values("t_sec", kind="mergesort")
    t = b["t_sec"].to_numpy(float)
    get = lambda s, q: b[[f"{s}_{q}_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    return t, get("bid", "price"), get("bid", "size"), get("ask", "price"), get("ask", "size")


def binance_levels(cfg, day):
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    base = Path(cfg["paths"]["binance_local"])
    f = base / "data" / "depth10" / f"{sym}_depth10_{day}.csv"
    f = f if f.exists() else f.with_name(f.name + ".gz")
    cols = ["last_update_id"] + [f"{s}_{q}_{k}" for k in range(1, LEVELS + 1) for s in ("bid", "ask") for q in ("price", "qty")]
    b = pd.read_csv(f, usecols=cols, dtype=str, on_bad_lines="skip").apply(pd.to_numeric, errors="coerce").dropna()
    xt = pd.read_csv(base / "processed" / day / f"{sym}_depth10_exchange_time.csv.gz",
                     usecols=["last_update_id", "exchange_time_ns"]).drop_duplicates("last_update_id")
    tmap = pd.Series(xt["exchange_time_ns"].to_numpy("int64"), index=xt["last_update_id"].to_numpy("int64"))
    T = tmap.reindex(b["last_update_id"].to_numpy("int64")).to_numpy()
    ok = ~np.isnan(T)
    b, T = b[ok], T[ok]
    o = np.argsort(T, kind="mergesort")
    b = b.iloc[o]
    t = (T[o] - pd.Timestamp(day, tz="UTC").value) / 1e9
    get = lambda s, q: b[[f"{s}_{q}_{k}" for k in range(1, LEVELS + 1)]].to_numpy(float)
    return t, get("bid", "price"), get("bid", "qty"), get("ask", "price"), get("ask", "qty")


def binance_deep(cfg, day, grid):
    """Extra levels beyond level 10 on the grid (from binance_deep_book.py), or None if not built."""
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    f = Path(cfg["paths"]["binance_local"]) / "processed" / day / f"{sym}_deep_book.npz"
    if not f.exists():
        return None
    z = np.load(f)
    s = np.clip(np.floor(grid).astype(int), 0, len(z["ok"]) - 1)
    return z["bid_px"][s], z["bid_sz"][s], z["ask_px"][s], z["ask_sz"][s], z["ok"][s] == 1


def market_flow(cfg, market, day, grid):
    """Market buy / sell volume and order counts per grid second (t-1, t]."""
    e = ev.events(cfg, market, day)
    t = e["t_sec"].to_numpy(float)
    side = e["side"].to_numpy(int)
    size = e["size"].to_numpy(float)
    edges = np.r_[grid[0] - 1.0, grid]
    out = {}
    for nm, sd in (("buy", 1), ("sell", -1)):
        m = side == sd
        j = np.searchsorted(edges, t[m], side="left") - 1          # (edges[j], edges[j+1]] -> second j
        ok = (j >= 0) & (j < len(grid))
        out[f"mkt_{nm}_vol"] = np.bincount(j[ok], weights=size[m][ok], minlength=len(grid)).astype(np.float32)
        out[f"mkt_{nm}_n"] = np.bincount(j[ok], minlength=len(grid)).astype(np.float32)
    return out


def build_day(cfg, market, day, out_dir):
    sig = ROOT / "data" / "processed" / "signal" / market / f"{day}.csv.gz"
    if not sig.exists():
        print(f"  {day}: no signal file - run hawkes_signal.py first")
        return False
    f = pd.read_csv(sig)
    if "mid" not in f.columns:
        print(f"  {day}: signal file has no book features (book excluded) - skipped")
        return False
    grid = f["t_sec"].to_numpy(float)
    t, bp, bs, ap, asz = iex_levels(cfg, day) if market == "iex" else binance_levels(cfg, day)
    i = np.searchsorted(t, grid, side="right") - 1
    ok = i >= 0
    ii = np.maximum(i, 0)
    fresh = ok & ((grid - t[ii]) <= STALE_SEC) if market == "binance" else ok
    clean = lambda a: np.where(ok[:, None], np.nan_to_num(a[ii], nan=0.0), 0.0).astype(np.float32)
    feats = {c: f[c].to_numpy(np.float32) for c in f.columns if c not in ("date",)}
    bid_px, ask_px = np.where(ok[:, None], bp[ii], np.nan), np.where(ok[:, None], ap[ii], np.nan)
    bid_sz, ask_sz = clean(bs), clean(asz)
    note = ""
    if market == "binance":
        deep = binance_deep(cfg, day, grid)
        if deep is None:
            note = " (no deep book - run binance_deep_book.py; orders beyond 10 levels get the flat penalty)"
            k = 13
            deep = (np.repeat(bid_px[:, -1:], k, 1), np.zeros((len(grid), k)), np.repeat(ask_px[:, -1:], k, 1),
                    np.zeros((len(grid), k)), np.ones(len(grid), bool))
        dbp, dbs, dap, das, dok = deep
        bid_px, ask_px = np.hstack([bid_px, dbp]), np.hstack([ask_px, dap])
        bid_sz = np.hstack([bid_sz, np.where(ok[:, None], dbs, 0).astype(np.float32)])
        ask_sz = np.hstack([ask_sz, np.where(ok[:, None], das, 0).astype(np.float32)])
        fresh = fresh & dok
        note = note or f" (deep book ok {100 * dok.mean():.1f}% of seconds)"
    flow = market_flow(cfg, market, day, grid)
    np.savez_compressed(out_dir / f"{day}.npz", bid_px=bid_px.astype(np.float64), bid_sz=bid_sz,
                        ask_px=ask_px.astype(np.float64), ask_sz=ask_sz, fresh=fresh.astype(np.int8), **flow, **feats)
    print(f"  {day} done{note}")
    return True


def main():
    ap = argparse.ArgumentParser(description="1-second book + features for the execution environment (task 1.3)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="*", default=["train", "validation"], choices=["train", "validation", "test", "test2", "test3", "test4"])
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    days = ev.days(cfg, a.market, sets=tuple(a.sets), need_book=True)
    out = ROOT / "data" / "processed" / "env" / a.market
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in days:
        if build_day(cfg, a.market, d, out):
            n += 1
    print(f"{n} day files in {out}")


if __name__ == "__main__":
    main()
