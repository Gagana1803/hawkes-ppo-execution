r"""
events.py  -  one place that loads Hawkes events and best quotes for both markets.
Used by stylized_facts.py (task 1.2) and later by the Hawkes fit (Phase 2), so every phase
reads exactly the same data.

  IEX AAPL  (decision from task 1.1)
    events: trades signed with the pre-trade quote rule (side_quote_pre in AAPL_sign_check.csv);
            midpoint trades are unsigned and left out unless include_midpoint=True, in which case
            they get the tick-rule sign (robustness check). Prints at the same timestamp and side
            are merged into one market order. t_sec = seconds since 09:30 ET.
    book:   best bid/ask from <extracted>/<YYYYMMDD>/AAPL_book.csv
  Binance BTCUSDT
    events: <binance_local>/processed/<YYYY-MM-DD>/BTCUSDT_hawkes_events.csv (exact aggressor side).
            t_sec = seconds since 00:00 UTC.
    book:   best bid/ask from data/depth10, timed on Binance's clock with
            BTCUSDT_depth10_exchange_time.csv.gz when present. Days in exclude_book_days are skipped.

Every function returns plain numpy arrays / DataFrames sorted by time.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import tomllib
except ImportError:
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUDE_BOOK = ["2026-10-05", "2026-10-07"]


def load_config(path=None):
    path = Path(path or ROOT / "config.toml")
    with open(path, "rb") as f:
        return tomllib.load(f)


# ------------------------------------------------------------------ days ----
def _in_sets(day_iso, split, sets):
    for s in sets:
        rng = split.get(s)
        if rng and rng[0] <= day_iso <= rng[1]:
            return True
    return False


def days(cfg, market, sets=("train", "validation"), need_book=False):
    """ISO dates (YYYY-MM-DD) available for a market and belonging to the given split sets."""
    split = cfg.get("split", {}).get(market, {})
    if market == "iex":
        root = Path(cfg["paths"]["iex_extracted"])
        sym = cfg.get("iex", {}).get("symbol", "AAPL")
        found = [f"{p.name[:4]}-{p.name[4:6]}-{p.name[6:]}" for p in root.iterdir()
                 if p.is_dir() and re.fullmatch(r"\d{8}", p.name) and (p / f"{sym}_book.csv").exists()]
    else:
        root = Path(cfg["paths"]["binance_local"]) / "processed"
        sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
        found = [p.name for p in root.iterdir()
                 if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name)
                 and (p / f"{sym}_hawkes_events.csv").exists()]
        if need_book:
            excl = set(cfg.get("binance", {}).get("exclude_book_days", DEFAULT_EXCLUDE_BOOK))
            found = [d for d in found if d not in excl]
    return sorted(d for d in found if _in_sets(d, split, sets))


# ------------------------------------------------------------------ IEX ----
def _iex_dir(cfg, day):
    return Path(cfg["paths"]["iex_extracted"]) / day.replace("-", "")


def _ts(series):
    return pd.to_numeric(series.astype(str), errors="coerce").to_numpy("int64")


def iex_book(cfg, day):
    """(ts_ns, t_sec, bid, ask) from the extracted book file."""
    sym = cfg.get("iex", {}).get("symbol", "AAPL")
    b = pd.read_csv(_iex_dir(cfg, day) / f"{sym}_book.csv",
                    usecols=["ts_ns", "t_sec", "bid_price_1", "ask_price_1"], dtype=str).dropna()
    T = _ts(b["ts_ns"])
    o = np.argsort(T, kind="mergesort")
    return (T[o], b["t_sec"].astype(float).to_numpy()[o],
            b["bid_price_1"].astype(float).to_numpy()[o], b["ask_price_1"].astype(float).to_numpy()[o])


def _merge_orders(ts, side, size):
    """Prints with the same timestamp and side = one market order."""
    if len(ts) == 0:
        return ts, side, size, np.zeros(0, dtype=int)
    new = np.ones(len(ts), dtype=bool)
    new[1:] = (ts[1:] != ts[:-1]) | (side[1:] != side[:-1])
    start = np.flatnonzero(new)
    return ts[start], side[start], np.add.reduceat(size, start), np.diff(np.append(start, len(ts)))


def iex_events(cfg, day, include_midpoint=False):
    """DataFrame ts_ns, t_sec, side (+1/-1), size, n_prints for one IEX day."""
    sym = cfg.get("iex", {}).get("symbol", "AAPL")
    sc = ROOT / "data" / "processed" / "iex" / day.replace("-", "") / f"{sym}_sign_check.csv"
    if not sc.exists():
        raise FileNotFoundError(f"{sc} missing - run validate_iex_signs.py first (task 1.1).")
    t = pd.read_csv(sc, dtype={"ts_ns": str})
    ts = _ts(t["ts_ns"])
    side = t["side_quote_pre"].to_numpy("int64")
    if include_midpoint:
        side = np.where(side == 0, t["side_tick"].to_numpy("int64"), side)
    keep = side != 0
    o = np.argsort(ts[keep], kind="mergesort")
    ts, side, size = ts[keep][o], side[keep][o], t["size"].to_numpy(float)[keep][o]
    ts, side, size, n = _merge_orders(ts, side, size)
    # t_sec from the book file's own clock (seconds since 09:30 ET)
    bk = pd.read_csv(_iex_dir(cfg, day) / f"{sym}_book.csv", usecols=["ts_ns", "t_sec"], nrows=1, dtype=str)
    off_ns = round(float(bk["t_sec"].iloc[0]) * 1e9) - int(bk["ts_ns"].iloc[0])
    return pd.DataFrame({"ts_ns": ts, "t_sec": (ts + off_ns) / 1e9, "side": side, "size": size, "n_prints": n})


# ------------------------------------------------------------------ Binance ----
def binance_events(cfg, day):
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    p = Path(cfg["paths"]["binance_local"]) / "processed" / day / f"{sym}_hawkes_events.csv"
    e = pd.read_csv(p, dtype={"ts_ns": str})
    e["ts_ns"] = _ts(e["ts_ns"])
    return e.sort_values("ts_ns", kind="mergesort").reset_index(drop=True)


def binance_book(cfg, day):
    """(ts_ns on Binance's clock, t_sec since 00:00 UTC, bid, ask); gap periods are not filled."""
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    base = Path(cfg["paths"]["binance_local"])
    f = base / "data" / "depth10" / f"{sym}_depth10_{day}.csv"
    f = f if f.exists() else f.with_name(f.name + ".gz")
    xt = base / "processed" / day / f"{sym}_depth10_exchange_time.csv.gz"
    cols = ["receive_time_utc", "last_update_id", "bid_price_1", "ask_price_1"]
    b = pd.read_csv(f, usecols=cols, dtype=str, on_bad_lines="skip").dropna()
    lid = pd.to_numeric(b["last_update_id"], errors="coerce").to_numpy()
    bid = pd.to_numeric(b["bid_price_1"], errors="coerce").to_numpy()
    ask = pd.to_numeric(b["ask_price_1"], errors="coerce").to_numpy()
    ok = ~(np.isnan(lid) | np.isnan(bid) | np.isnan(ask))
    b, lid, bid, ask = b[ok], lid[ok].astype("int64"), bid[ok], ask[ok]
    if xt.exists():
        x = pd.read_csv(xt, usecols=["last_update_id", "exchange_time_ns"]).drop_duplicates("last_update_id")
        m = pd.Series(x["exchange_time_ns"].to_numpy("int64"), index=x["last_update_id"].to_numpy("int64"))
        T = m.reindex(lid).to_numpy()
        ok = ~np.isnan(T)
        T, bid, ask = T[ok].astype("int64"), bid[ok], ask[ok]
    else:
        r = pd.to_datetime(b["receive_time_utc"], format="ISO8601", utc=True, errors="coerce")
        ok = r.notna().to_numpy()
        r = r[ok]
        try:
            r = r.dt.as_unit("ns")
        except AttributeError:
            pass
        T, bid, ask = r.astype("int64").to_numpy(), bid[ok], ask[ok]
    o = np.argsort(T, kind="mergesort")
    midnight = int(pd.Timestamp(day, tz="UTC").value)
    T = T[o]
    return T, (T - midnight) / 1e9, bid[o], ask[o]


def binance_gaps(cfg, day):
    """List of (start_ns, end_ns) recording gaps for a day."""
    sym = cfg.get("binance", {}).get("symbol", "BTCUSDT")
    p = Path(cfg["paths"]["binance_local"]) / "processed" / day / f"{sym}_book_gaps.csv"
    if not p.exists():
        return []
    g = pd.read_csv(p)
    return list(zip(g["start_ns"].astype("int64"), g["end_ns"].astype("int64")))


# ------------------------------------------------------------------ common ----
def session(market):
    """(start, end) of the analysed session in t_sec."""
    return (0.0, 23_400.0) if market == "iex" else (0.0, 86_400.0)


def events(cfg, market, day, **kw):
    return iex_events(cfg, day, **kw) if market == "iex" else binance_events(cfg, day)


def book(cfg, market, day):
    return iex_book(cfg, day) if market == "iex" else binance_book(cfg, day)
