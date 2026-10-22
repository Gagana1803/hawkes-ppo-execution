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
MAX_DELAY_SEC = 6 * 3600      # a snapshot cannot arrive before its event, or more than 6 h after it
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
    """Give every depth10 snapshot Binance's own time, then check gaps and trade/quote agreement.

    Exchange time of a snapshot: its last_update_id is matched to the diff-depth message whose
    update range [first_update_id, final_update_id] contains it; that message's event_time_ms is
    Binance's clock. This stays correct even when the collector falls behind and receives data
    late. Snapshots with no matching message fall back to receive time minus the median delay.
    Writes <date>/BTCUSDT_depth10_exchange_time.csv.gz and <date>/BTCUSDT_book_gaps.csv.
    """
    res = {}
    d10 = find(DATA / "depth10" / f"{SYMBOL}_depth10_{day}.csv")
    dd = find(DATA / "diffdepth" / f"{SYMBOL}_diffdepth_{day}.csv")

    # ---- diff-depth: Binance event times and update-id ranges ----
    lat_ns, U, u, E = 0, None, None, None
    if dd.exists():
        Us, us, Es, lats, bad = [], [], [], [], 0
        for x in pd.read_csv(dd, usecols=["receive_time_utc", "event_time_ms", "first_update_id", "final_update_id"],
                             on_bad_lines="skip", dtype=str, chunksize=CHUNK):
            n0 = len(x)
            x = x.dropna()
            rt, ok = iso_to_ns(x["receive_time_utc"])
            ev = pd.to_numeric(x["event_time_ms"], errors="coerce").to_numpy()[ok]
            fu = pd.to_numeric(x["first_update_id"], errors="coerce").to_numpy()[ok]
            lu = pd.to_numeric(x["final_update_id"], errors="coerce").to_numpy()[ok]
            good = ~(np.isnan(ev) | np.isnan(fu) | np.isnan(lu))
            bad += n0 - int(good.sum())
            e_ns = ev[good].astype("int64") * 1_000_000
            Us.append(fu[good].astype("int64")); us.append(lu[good].astype("int64")); Es.append(e_ns)
            lats.append(((rt[good] - e_ns) / 1e6).astype("float32"))
        res["diffdepth_bad_rows"] = bad
        if lats and sum(len(v) for v in lats):
            U, u, E = np.concatenate(Us), np.concatenate(us), np.concatenate(Es)
            lat = np.concatenate(lats)
            order = np.argsort(u, kind="mergesort")
            U, u, E, lat_by_u = U[order], u[order], E[order], lat[order]
            lat_ns = int(np.median(lat) * 1e6)
            late = lat_by_u > 1000
            res.update(latency_ms_median=round(float(np.median(lat)), 1),
                       latency_ms_p99=round(float(np.percentile(lat, 99)), 1),
                       latency_ms_max=round(float(lat.max()), 1),
                       minutes_delay_over_1s=int(len(np.unique(E[late] // 60_000_000_000))))
    else:
        res["note"] = "no diff-depth file"

    if not d10.exists():
        res["note"] = (res.get("note", "") + "; no depth10 file").strip("; ")
        return res

    # ---- depth10 snapshots ----
    ts, ids, bids, asks, bad = [], [], [], [], 0
    for b in pd.read_csv(d10, usecols=["receive_time_utc", "last_update_id", "bid_price_1", "ask_price_1"],
                         on_bad_lines="skip", dtype=str, chunksize=CHUNK):
        n0 = len(b)
        b = b.dropna()
        rt, ok = iso_to_ns(b["receive_time_utc"])
        li = pd.to_numeric(b["last_update_id"], errors="coerce").to_numpy()[ok]
        bp = pd.to_numeric(b["bid_price_1"], errors="coerce").to_numpy()[ok]
        ap = pd.to_numeric(b["ask_price_1"], errors="coerce").to_numpy()[ok]
        good = ~(np.isnan(li) | np.isnan(bp) | np.isnan(ap))
        bad += n0 - int(good.sum())
        ts.append(rt[good]); ids.append(li[good].astype("int64")); bids.append(bp[good]); asks.append(ap[good])
    res["depth10_bad_rows"] = bad
    rt, lid, bid, ask = (np.concatenate(v) for v in (ts, ids, bids, asks))

    # exchange time from update ids, else receive time minus median delay
    tb = rt - lat_ns
    from_ids = np.zeros(len(lid), dtype=bool)
    if u is not None and len(u):
        j = np.searchsorted(u, lid, side="left")
        inside = j < len(u)
        inside[inside] &= U[j[inside]] <= lid[inside]
        delay = np.full(len(lid), -1, dtype=np.int64)
        delay[inside] = rt[inside] - E[j[inside]]
        inside &= (delay >= 0) & (delay <= MAX_DELAY_SEC * 10**9)    # physically possible match only
        tb[inside] = E[j[inside]]
        from_ids = inside
    res["book_time_from_ids_pct"] = round(100 * float(from_ids.mean()), 2) if len(lid) else 0.0
    pd.DataFrame({"last_update_id": lid, "exchange_time_ns": tb, "receive_time_ns": rt,
                  "time_source": np.where(from_ids, "update_id", "receive_minus_median_delay")}).to_csv(
        out_dir / f"{SYMBOL}_depth10_exchange_time.csv.gz", index=False, compression="gzip")

    order = np.argsort(tb, kind="mergesort")
    tb, bid, ask = tb[order], bid[order], ask[order]

    # gaps on Binance's clock, including a missing start or end of the day
    edges = np.concatenate(([midnight_ns], tb, [midnight_ns + 86_400 * 10**9]))
    d = np.diff(edges)
    g = np.flatnonzero(d > GAP_SEC * 1e9)
    gaps = pd.DataFrame({"start_ns": edges[g], "end_ns": edges[g + 1], "seconds": d[g] / 1e9})
    gaps.to_csv(out_dir / f"{SYMBOL}_book_gaps.csv", index=False)
    res.update(book_rows=len(tb), book_gaps=len(gaps), book_gap_seconds=round(float(gaps["seconds"].sum()), 1),
               book_hours_covered=round((86_400 - gaps["seconds"].sum()) / 3600, 2))

    # trades vs the latest snapshot at most 1 s old
    tt = tr["ts_ns"]
    idx = np.searchsorted(tb, tt, side="right") - 1
    ok = idx >= 0
    ok[ok] &= (tt[ok] - tb[idx[ok]]) <= GAP_SEC * 1e9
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
          f"delay {row.get('latency_ms_median', '?')} ms (max {row.get('latency_ms_max', '?')}), "
          f"book time from ids {row.get('book_time_from_ids_pct', '?')}%, "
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
