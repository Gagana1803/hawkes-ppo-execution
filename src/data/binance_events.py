#!/usr/bin/env python3
r"""
binance_events.py  -  tracker task 0.5, runs on the EC2 server next to the collector

For each UTC day (default: 2026-10-06 up to yesterday):
  1. downloads Binance spot aggTrades for BTCUSDT from the public archive (data.binance.vision)
     and checks the SHA-256 checksum; days already downloaded are not fetched again
  2. writes the Hawkes input in the same columns as the IEX events file:
        processed/<date>/BTCUSDT_hawkes_events.csv   ts_ns, t_sec, side, size, n_prints, vwap
     side +1 = buyer-initiated, -1 = seller-initiated, taken exactly from Binance's is_buyer_maker
     flag; aggTrades with the same timestamp and side (one market order sweeping several prices)
     are merged into one event; t_sec = seconds since 00:00 UTC
  3. checks your recorded book for that day (read only, the collector is not touched):
        processed/<date>/BTCUSDT_book_gaps.csv       every gap > 1 s in the depth10 recording
     plus network delay (receive time minus Binance event time, from the diff-depth file) and
     whether trade prices and sides agree with the recorded best bid/ask
  4. adds one row per day to processed/daily_summary.csv (feeds the data inventory, task 0.2)

Usage on the server:
    python3 binance_events.py                                  # 2026-10-06 .. yesterday
    python3 binance_events.py --start 2026-10-06 --end 2026-10-10
    python3 binance_events.py --force                          # redo days already processed
Needs: pandas, numpy   (~/binance_lob/venv/bin/pip install pandas numpy)
Memory: a busy day can need ~0.75 GB, more than a 1 GB server has free next to the collector.
Best run on the PC after copying the data down:
    python binance_events.py --base "D:\hawkes + RL\Binance data"
(expects data\depth10 and data\diffdepth inside that folder; .csv or .csv.gz both work)
"""
import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SYMBOL = "BTCUSDT"
BASE = Path("/home/ubuntu/binance_lob")
DATA = BASE / "data"                         # the collector's folder (read only)
ARCHIVE = BASE / "archive" / "aggTrades"     # downloaded zips
OUT = BASE / "processed"
URL = "https://data.binance.vision/data/spot/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip"
GAP_SEC = 1.0
CHUNK = 200_000                              # rows per read, keeps memory low


# ------------------------------------------------------------------ download ----
def _get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "research-download"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_day(day):
    """Return the local zip path, or None if the archive has no file for this day yet."""
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    url = URL.format(s=SYMBOL, d=day)
    zpath = ARCHIVE / url.rsplit("/", 1)[1]
    cpath = zpath.with_name(zpath.name + ".CHECKSUM")

    if zpath.exists() and cpath.exists():
        if cpath.read_text().split()[0] == sha256(zpath):
            return zpath
        print(f"  {day}: local file failed its checksum, downloading again")
    elif zpath.exists():
        print(f"  {day}: using existing {zpath.name} (no checksum file to verify against)")
        return zpath

    try:
        checksum = _get(url + ".CHECKSUM").decode()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            print(f"  {day}: not in the archive yet (Binance publishes each day with a short delay)")
            return None
        raise
    for attempt in range(3):
        try:
            data = _get(url, timeout=600)
            tmp = zpath.with_suffix(".part")
            tmp.write_bytes(data)
            if sha256(tmp) != checksum.split()[0]:
                raise ValueError("checksum mismatch")
            tmp.replace(zpath)
            cpath.write_text(checksum)
            print(f"  {day}: downloaded {zpath.name} ({len(data) / 1e6:,.1f} MB, checksum OK)")
            return zpath
        except Exception as e:
            print(f"  {day}: download attempt {attempt + 1} failed: {e}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{day}: could not download {url}")


# ------------------------------------------------------------------ trades -> events ----
def to_ns(values):
    """Binance archive timestamps are ms, us or ns depending on the period; detect by size."""
    v = values.astype("int64")
    med = int(np.median(v))
    if med > 10**17:
        return v, "ns"
    if med > 10**14:
        return v * 1_000, "us"
    return v * 1_000_000, "ms"


def read_aggtrades(zpath):
    """Read only the 5 columns needed, with compact types (the server has ~1 GB of RAM)."""
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as f:
            first = f.readline().decode().strip()
        has_header = not first.split(",")[0].strip().isdigit()
        cols = {k: [] for k in ("agg_id", "price", "qty", "time", "is_buyer_maker")}
        with z.open(name) as f:
            for c in pd.read_csv(f, header=None, skiprows=1 if has_header else 0, usecols=[0, 1, 2, 5, 6],
                                 dtype={0: "int64", 1: "float64", 2: "float64", 5: "int64"},
                                 true_values=["True", "true"], false_values=["False", "false"],
                                 chunksize=500_000):
                c.columns = list(cols)
                ibm = c["is_buyer_maker"]
                if ibm.dtype != bool:
                    ibm = ibm.astype(str).str.strip().str.lower() == "true"
                for k in ("agg_id", "price", "qty", "time"):
                    cols[k].append(c[k].to_numpy())
                cols["is_buyer_maker"].append(ibm.to_numpy(dtype=bool))
                del c
    df = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    del cols
    df["ts_ns"], unit = to_ns(df["time"])
    df = df.drop(columns="time")
    if not (np.diff(df["ts_ns"].to_numpy()) >= 0).all():      # the archive is normally in order already
        df = df.sort_values(["ts_ns", "agg_id"], kind="mergesort").reset_index(drop=True)
    return df, unit


def make_events(tr, midnight_ns):
    ts = tr["ts_ns"].to_numpy()
    side = np.where(tr["is_buyer_maker"].to_numpy(), -1, 1)
    qty = tr["qty"].to_numpy(dtype=float)
    pq = qty * tr["price"].to_numpy(dtype=float)
    new = np.ones(len(ts), dtype=bool)
    new[1:] = (ts[1:] != ts[:-1]) | (side[1:] != side[:-1])
    start = np.flatnonzero(new)
    size = np.add.reduceat(qty, start)
    ev = pd.DataFrame({
        "ts_ns": ts[start],
        "t_sec": (ts[start] - midnight_ns) / 1e9,
        "side": side[start],
        "size": size,
        "n_prints": np.diff(np.append(start, len(ts))),
        "vwap": np.add.reduceat(pq, start) / size,
    })
    return ev


# ------------------------------------------------------------------ book checks ----
def iso_to_ns(s):
    """ISO timestamps -> int64 ns. Returns (values for the good rows, mask of good rows).
    A damaged row (e.g. a line cut by an interrupted write) becomes NaT and is dropped."""
    x = pd.to_datetime(s, format="ISO8601", utc=True, errors="coerce")
    ok = x.notna().to_numpy()
    x = x[ok]
    try:
        x = x.dt.as_unit("ns")          # pandas 2+ may parse to microseconds; force nanoseconds
    except AttributeError:
        pass                            # older pandas always uses nanoseconds
    return x.astype("int64").to_numpy(), ok


def find(path):
    """The collector writes .csv; files compressed later are .csv.gz. pandas reads both."""
    gz = path.with_name(path.name + ".gz")
    return path if path.exists() else gz


def book_checks(day, midnight_ns, tr, out_dir):
    res = {}
    d10 = find(DATA / "depth10" / f"{SYMBOL}_depth10_{day}.csv")
    dd = find(DATA / "diffdepth" / f"{SYMBOL}_diffdepth_{day}.csv")

    lat_ns = None
    if dd.exists():
        parts, bad = [], 0
        for x in pd.read_csv(dd, usecols=["receive_time_utc", "event_time_ms"], on_bad_lines="skip",
                             dtype=str, chunksize=CHUNK):
            n0 = len(x)
            x = x.dropna()
            rt, ok = iso_to_ns(x["receive_time_utc"])
            ev = pd.to_numeric(x["event_time_ms"], errors="coerce").to_numpy()[ok]
            good = ~np.isnan(ev)
            bad += n0 - int(good.sum())
            parts.append(((rt[good] - ev[good].astype("int64") * 1_000_000) / 1e6).astype("float32"))
        res["diffdepth_bad_rows"] = bad
        lat = np.concatenate(parts) if parts else np.array([0.0])
        lat_ns = int(np.median(lat) * 1e6)
        res.update(latency_ms_median=round(float(np.median(lat)), 1),
                   latency_ms_p99=round(float(np.percentile(lat, 99)), 1))
    else:
        res["note"] = "no diff-depth file"

    if not d10.exists():
        res["note"] = (res.get("note", "") + "; no depth10 file").strip("; ")
        return res
    ts, bids, asks, bad = [], [], [], 0
    for b in pd.read_csv(d10, usecols=["receive_time_utc", "bid_price_1", "ask_price_1"], on_bad_lines="skip",
                         dtype=str, chunksize=CHUNK):
        n0 = len(b)
        b = b.dropna()
        rt, ok = iso_to_ns(b["receive_time_utc"])
        bp = pd.to_numeric(b["bid_price_1"], errors="coerce").to_numpy()[ok]
        ap = pd.to_numeric(b["ask_price_1"], errors="coerce").to_numpy()[ok]
        good = ~(np.isnan(bp) | np.isnan(ap))
        bad += n0 - int(good.sum())
        ts.append(rt[good]); bids.append(bp[good]); asks.append(ap[good])
    res["depth10_bad_rows"] = bad
    t, bid, ask = np.concatenate(ts), np.concatenate(bids), np.concatenate(asks)
    order = np.argsort(t, kind="mergesort")
    t, bid, ask = t[order], bid[order], ask[order]

    # gaps, including a missing start or end of the day
    edges = np.concatenate(([midnight_ns], t, [midnight_ns + 86_400 * 10**9]))
    d = np.diff(edges)
    g = np.flatnonzero(d > GAP_SEC * 1e9)
    gaps = pd.DataFrame({"start_ns": edges[g], "end_ns": edges[g + 1], "seconds": d[g] / 1e9})
    gaps.to_csv(out_dir / f"{SYMBOL}_book_gaps.csv", index=False)
    res.update(book_rows=len(t), book_gaps=len(gaps), book_gap_seconds=round(float(gaps["seconds"].sum()), 1),
               book_hours_covered=round((86_400 - gaps["seconds"].sum()) / 3600, 2))

    # trades vs recorded best quotes: book time on Binance's clock = receive time - median delay
    tb = t - (lat_ns or 0)
    tt = tr["ts_ns"]
    idx = np.searchsorted(tb, tt, side="right") - 1
    ok = (idx >= 0)
    ok[ok] &= (tt[ok] - tb[idx[ok]]) <= GAP_SEC * 1e9          # a quote at most 1 s old
    res["trades_in_book_gaps_pct"] = round(100 * (1 - ok.mean()), 2)
    if ok.any():
        p = tr["price"][ok]
        bb, aa = bid[idx[ok]], ask[idx[ok]]
        s = np.where(tr["is_buyer_maker"][ok], -1, 1)
        res["trades_within_quotes_pct"] = round(100 * float(((p >= bb - 1e-9) & (p <= aa + 1e-9)).mean()), 2)
        at_side = ((s == 1) & (p >= aa - 1e-9)) | ((s == -1) & (p <= bb + 1e-9))
        res["side_matches_quote_pct"] = round(100 * float(at_side.mean()), 2)
    return res


# ------------------------------------------------------------------ driver ----
def process_day(day, force=False):
    out_dir = OUT / day
    ev_path = out_dir / f"{SYMBOL}_hawkes_events.csv"
    if ev_path.exists() and not force:
        print(f"  {day}: already processed (use --force to redo)")
        return None
    zpath = download_day(day)
    if zpath is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    midnight_ns = int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()) * 10**9

    tr, unit = read_aggtrades(zpath)
    outside = int(((tr["ts_ns"] < midnight_ns) | (tr["ts_ns"] >= midnight_ns + 86_400 * 10**9)).sum())
    ev = make_events(tr, midnight_ns)
    ev.to_csv(ev_path, index=False, float_format="%.8f")

    row = dict(date=day, archive_time_unit=unit, aggtrades=len(tr), trades_outside_day=outside,
               hawkes_events=len(ev), buy_events=int((ev["side"] == 1).sum()),
               sell_events=int((ev["side"] == -1).sum()),
               btc_volume=round(float(tr["qty"].sum()), 4))
    trades = {"ts_ns": tr["ts_ns"].to_numpy(), "price": tr["price"].to_numpy(),
              "is_buyer_maker": tr["is_buyer_maker"].to_numpy()}
    del tr, ev                                            # free memory before loading the book
    row.update(book_checks(day, midnight_ns, trades, out_dir))
    print(f"  {day}: {row['aggtrades']:,} aggTrades -> {row['hawkes_events']:,} events "
          f"(buy {row['buy_events']:,} / sell {row['sell_events']:,}); "
          f"book covers {row.get('book_hours_covered', '?')} h, "
          f"delay {row.get('latency_ms_median', '?')} ms, "
          f"side matches quote {row.get('side_matches_quote_pct', '?')}%")
    return row


def update_summary(rows):
    if not rows:
        return
    path = OUT / "daily_summary.csv"
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        new = pd.concat([old[~old["date"].isin(new["date"])], new], ignore_index=True)
    new.sort_values("date").to_csv(path, index=False)
    print(f"\nSummary table: {path}")


def set_base(base):
    global BASE, DATA, ARCHIVE, OUT
    BASE = Path(base)
    DATA = BASE / "data"
    ARCHIVE = BASE / "archive" / "aggTrades"
    OUT = BASE / "processed"


def main():
    yesterday = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()
    ap = argparse.ArgumentParser(description="Binance aggTrades -> Hawkes events + book checks")
    ap.add_argument("--start", default="2026-10-06")
    ap.add_argument("--end", default=yesterday)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--base", default=str(BASE),
                    help=r'folder holding data/depth10 and data/diffdepth, e.g. "D:\hawkes + RL\Binance data" on the PC')
    a = ap.parse_args()
    set_base(a.base)
    print(f"Data folder: {DATA}")
    d, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if end > date.fromisoformat(yesterday):
        print(f"End date moved to {yesterday}: today is still being recorded.")
        end = date.fromisoformat(yesterday)
    rows = []
    while d <= end:
        try:
            r = process_day(d.isoformat(), a.force)
            if r:
                rows.append(r)
        except Exception as e:
            print(f"  {d}: FAILED - {e}", file=sys.stderr)
        d += timedelta(days=1)
    update_summary(rows)


if __name__ == "__main__":
    main()
