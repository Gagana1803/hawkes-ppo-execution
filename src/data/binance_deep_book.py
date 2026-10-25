r"""
binance_deep_book.py  -  the BTCUSDT order book beyond the 10 recorded levels, rebuilt from the
                         diff-depth stream (tracker task 1.3b, needed by the execution environment).

Why: depth10 covers only 10 ticks (0.10 USDT, about 0.01 bps). A parent order of a few times that depth
walks far past it, and the environment then had to assume a flat 50 bps penalty, which ended up being
most of the BTC execution cost. The diff-depth stream (btcusdt@depth@100ms) sends every change at every
price level, so the full book can be rebuilt.

How
  * Messages are applied in update-id order on a tick array (0.01 USDT). The book is carried over from one
    day to the next (state saved at the end of each day), because the stream is continuous.
  * A gap in the update ids (U != previous u + 1, e.g. a reconnect) means changes were missed: the book
    is reset to empty and rebuilt; it counts as reliable again WARMUP seconds after a reset. Levels that
    are never touched after a reset are missing, so depth is if anything understated (conservative).
  * Crossing levels (a bid at or above the best ask, or the reverse) are stale and removed.
  * Validation: at about one depth10 snapshot per second, the rebuilt top 10 levels (prices and
    quantities) are compared with the snapshot whose update id falls in the message just applied
    (U <= id <= u; normally id = u). The match rate is reported (outside warm-up periods).
  * Output, every second on Binance's clock (state after all messages with event time <= t): beyond the
    rebuilt 10th level, the depth in price buckets measured from the best price on that side,
    OFFSETS_BPS = 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30 bps: total quantity and its average price
    (empty bucket: quantity 0, price = bucket edge). build_env_data.py appends these as extra levels.

Run on the PC (needs numba), after binance_events.py; days are processed in date order:
    python src\data\binance_deep_book.py --base "D:\hawkes + RL\Binance_LOB"
    python src\data\binance_deep_book.py --base "..." --start 2026-10-22 --end 2026-10-31
Outputs:
    <base>\processed\<date>\BTCUSDT_deep_book.npz        per-second buckets + ok flag
    <base>\processed\<date>\BTCUSDT_book_state_end.npz   book at the end of the day (input for next day)
    <base>\processed\deep_book_summary.csv               one row per day
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    sys.exit("numba is needed:  pip install numba")

SYMBOL = "BTCUSDT"
TICK = 0.01
OFFSETS_BPS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30], float)
WARMUP_SEC = 600
RANGE = 0.25                 # tick array covers mid x (1 +- RANGE); updates further away are ignored
CHUNK = 50_000
SNAP_EVERY = 10              # validate every 10th depth10 snapshot (about once a second)

# state vector indices
BB, BA, LAST_U, RESET_NS, GP, GAPS, MSGS, SP, CMP, MATCH, OUTSIDE, STALE, EXACT = range(13)


# ------------------------------------------------------------------ numba kernel ----
@njit(cache=True)
def _scan_down(arr, i):
    while i >= 0 and arr[i] <= 0.0:
        i -= 1
    return i


@njit(cache=True)
def _scan_up(arr, i):
    n = len(arr)
    while i < n and arr[i] <= 0.0:
        i += 1
    return i if i < n else -1


@njit(cache=True)
def _top10(arr, best, down, idx, qty):
    """Fill idx/qty with the first 10 non-empty levels from best; returns how many were found."""
    n, i, c = len(arr), best, 0
    while c < 10 and 0 <= i < n:
        if arr[i] > 0.0:
            idx[c] = i
            qty[c] = arr[i]
            c += 1
        i = i - 1 if down else i + 1
    return c


@njit(cache=True)
def _buckets(arr, best, down, base, edges, out_px, out_sz):
    """Depth beyond the 10th level, bucketed by distance from the best price."""
    idx = np.zeros(10, np.int64)
    qty = np.zeros(10)
    c = _top10(arr, best, down, idx, qty)
    K = len(edges)
    sp = np.zeros(K)
    sq = np.zeros(K)
    bpx = (base + best) * 0.01                      # TICK
    for j in range(K):
        out_px[j] = bpx * (1 - edges[j]) if down else bpx * (1 + edges[j])
    if c < 10:
        return
    i = idx[9] - 1 if down else idx[9] + 1
    j = 0
    n = len(arr)
    while 0 <= i < n:
        px = (base + i) * 0.01                      # TICK
        frac = 1 - px / bpx if down else px / bpx - 1
        while j < K and frac > edges[j] + 1e-12:
            j += 1
        if j >= K:
            break
        q = arr[i]
        if q > 0.0:
            sq[j] += q
            sp[j] += q * px
        i = i - 1 if down else i + 1
    for j in range(K):
        out_sz[j] = sq[j]
        if sq[j] > 0:
            out_px[j] = sp[j] / sq[j]


@njit(cache=True)
def run_chunk(m_time, m_U, m_u, m_start, m_end, p_side, p_idx, p_qty, bid, ask, st, base,
              grid_ns, out_bpx, out_bsz, out_apx, out_asz, out_ok, edges, warm_ns,
              snap_u, snap_bi, snap_bq, snap_ai, snap_aq, final):
    n = len(bid)
    ng = len(grid_ns)
    ti = np.zeros(10, np.int64)
    tq = np.zeros(10)
    for k in range(len(m_time)):
        # emit every grid second before this message
        while st[GP] < ng and grid_ns[st[GP]] < m_time[k]:
            g = st[GP]
            ok = st[BB] >= 0 and st[BA] >= 0 and st[BA] > st[BB] and grid_ns[g] - st[RESET_NS] >= warm_ns \
                and st[LAST_U] > 0
            out_ok[g] = 1 if ok else 0
            if st[BB] >= 0:
                _buckets(bid, st[BB], True, base, edges, out_bpx[g], out_bsz[g])
            if st[BA] >= 0:
                _buckets(ask, st[BA], False, base, edges, out_apx[g], out_asz[g])
            st[GP] += 1
        if m_u[k] <= st[LAST_U]:
            st[STALE] += 1
            continue
        if st[LAST_U] == 0 or m_U[k] > st[LAST_U] + 1:        # first message or missed updates -> reset
            if st[LAST_U] != 0:
                st[GAPS] += 1
            bid[:] = 0.0
            ask[:] = 0.0
            st[BB] = -1
            st[BA] = -1
            st[RESET_NS] = m_time[k]
        st[LAST_U] = m_u[k]
        st[MSGS] += 1
        for p in range(m_start[k], m_end[k]):
            i = p_idx[p]
            if i < 0 or i >= n:
                st[OUTSIDE] += 1
                continue
            q = p_qty[p]
            if p_side[p] == 0:                                   # bid
                bid[i] = q
                if q > 0:
                    if i > st[BB]:
                        st[BB] = i
                    if st[BA] >= 0 and i >= st[BA]:              # stale asks at or below this bid
                        for a in range(st[BA], i + 1):
                            ask[a] = 0.0
                        st[BA] = _scan_up(ask, i + 1)
                elif i == st[BB]:
                    st[BB] = _scan_down(bid, i)
            else:                                                # ask
                ask[i] = q
                if q > 0:
                    if st[BA] < 0 or i < st[BA]:
                        st[BA] = i
                    if st[BB] >= 0 and i <= st[BB]:
                        for b in range(i, st[BB] + 1):
                            bid[b] = 0.0
                        st[BB] = _scan_down(bid, i - 1)
                elif i == st[BA]:
                    st[BA] = _scan_up(ask, i)
        # validation against the depth10 snapshot with this update id
        while st[SP] < len(snap_u) and snap_u[st[SP]] < m_U[k]:
            st[SP] += 1
        while st[SP] < len(snap_u) and snap_u[st[SP]] <= m_u[k]:
            s = st[SP]
            if m_time[k] - st[RESET_NS] >= warm_ns and st[BB] >= 0 and st[BA] >= 0:
                st[CMP] += 1
                if snap_u[s] == m_u[k]:
                    st[EXACT] += 1
                good = True
                c = _top10(bid, st[BB], True, ti, tq)
                for j in range(10):
                    if j >= c or ti[j] != snap_bi[s, j] or abs(tq[j] - snap_bq[s, j]) > 1e-9 + 1e-9 * tq[j]:
                        good = False
                        break
                if good:
                    c = _top10(ask, st[BA], False, ti, tq)
                    for j in range(10):
                        if j >= c or ti[j] != snap_ai[s, j] or abs(tq[j] - snap_aq[s, j]) > 1e-9 + 1e-9 * tq[j]:
                            good = False
                            break
                if good:
                    st[MATCH] += 1
            st[SP] += 1
    if final:
        while st[GP] < ng:
            g = st[GP]
            ok = st[BB] >= 0 and st[BA] >= 0 and st[BA] > st[BB] and grid_ns[g] - st[RESET_NS] >= warm_ns \
                and st[LAST_U] > 0
            out_ok[g] = 1 if ok else 0
            if st[BB] >= 0:
                _buckets(bid, st[BB], True, base, edges, out_bpx[g], out_bsz[g])
            if st[BA] >= 0:
                _buckets(ask, st[BA], False, base, edges, out_apx[g], out_asz[g])
            st[GP] += 1


# ------------------------------------------------------------------ parsing ----
def find(path):
    path = Path(path)
    return path if path.exists() else path.with_name(path.name + ".gz")


def parse_pairs(col):
    """'[["85000.01", "0.5"], ...]' strings -> (pairs per row, price array, qty array)."""
    s = col.fillna("").astype(str).str.replace(r'[\[\]"\s]', "", regex=True)
    ln = s.str.len().to_numpy()
    n = np.where(ln > 0, s.str.count(",").to_numpy() + 1, 0) // 2
    nonempty = s[ln > 0]
    if len(nonempty) == 0:
        return n, np.zeros(0), np.zeros(0)
    vals = np.fromstring(",".join(nonempty), sep=",")
    if len(vals) != 2 * n.sum():
        raise ValueError("could not parse the update lists")
    return n, vals[0::2], vals[1::2]


def parse_chunk(x, base):
    for c in ("event_time_ms", "first_update_id", "final_update_id"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=["event_time_ms", "first_update_id", "final_update_id"])
    x = x.sort_values("final_update_id", kind="mergesort")
    nb, pb, qb = parse_pairs(x["bid_updates_json"])
    na, pa, qa = parse_pairs(x["ask_updates_json"])
    nm = len(x)
    msg = np.r_[np.repeat(np.arange(nm), nb), np.repeat(np.arange(nm), na)]
    side = np.r_[np.zeros(nb.sum(), np.int8), np.ones(na.sum(), np.int8)]
    px = np.r_[pb, pa]
    qty = np.r_[qb, qa]
    o = np.argsort(msg, kind="mergesort")
    cnt = nb + na
    end = np.cumsum(cnt)
    return dict(m_time=x["event_time_ms"].to_numpy("int64") * 1_000_000,
                m_U=x["first_update_id"].to_numpy("int64"), m_u=x["final_update_id"].to_numpy("int64"),
                m_start=(end - cnt).astype(np.int64), m_end=end.astype(np.int64),
                p_side=side[o], p_idx=(np.rint(px[o] / TICK).astype(np.int64) - base), p_qty=qty[o].astype(float))


def load_snapshots(data, day, base):
    f = find(data / "depth10" / f"{SYMBOL}_depth10_{day}.csv")
    if not f.exists():
        return None, None
    cols = ["last_update_id"] + [f"{s}_{q}_{k}" for k in range(1, 11) for s in ("bid", "ask") for q in ("price", "qty")]
    b = pd.read_csv(f, usecols=cols, dtype=str, on_bad_lines="skip").apply(pd.to_numeric, errors="coerce").dropna()
    b = b.drop_duplicates("last_update_id").sort_values("last_update_id")
    mid0 = float(0.5 * (b["bid_price_1"].iloc[0] + b["ask_price_1"].iloc[0]))
    if base is None:
        return None, mid0
    s = b.iloc[::SNAP_EVERY]
    g = lambda side, q: s[[f"{side}_{q}_{k}" for k in range(1, 11)]].to_numpy(float)
    return dict(snap_u=s["last_update_id"].to_numpy("int64"),
                snap_bi=np.rint(g("bid", "price") / TICK).astype(np.int64) - base, snap_bq=g("bid", "qty"),
                snap_ai=np.rint(g("ask", "price") / TICK).astype(np.int64) - base, snap_aq=g("ask", "qty")), mid0


# ------------------------------------------------------------------ one day ----
def new_state():
    st = np.zeros(13, np.int64)
    st[BB] = st[BA] = -1
    return st


def load_state(proc, prev_day):
    f = proc / prev_day / f"{SYMBOL}_book_state_end.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return dict(base=int(z["base"]), bid_i=z["bid_i"], bid_q=z["bid_q"], ask_i=z["ask_i"], ask_q=z["ask_q"],
                st=z["st"].copy())


def process_day(data, proc, day, prev_day, force=False):
    out_f = proc / day / f"{SYMBOL}_deep_book.npz"
    if out_f.exists() and (proc / day / f"{SYMBOL}_book_state_end.npz").exists() and not force:
        print(f"  {day}: already done")
        return None
    dd = find(data / "diffdepth" / f"{SYMBOL}_diffdepth_{day}.csv")
    if not dd.exists():
        print(f"  {day}: no diff-depth file")
        return None
    t0 = time.time()
    _, mid0 = load_snapshots(data, day, None)
    prev = load_state(proc, prev_day) if prev_day else None
    if mid0 is None:
        mid0 = (prev["base"] + int(prev["bid_i"].max())) * TICK if prev is not None and len(prev["bid_i"]) else None
        if mid0 is None:
            print(f"  {day}: no depth10 file to place the price range")
            return None
    base = int(round(mid0 * (1 - RANGE) / TICK))
    n = int(round(2 * RANGE * mid0 / TICK))
    bid, ask = np.zeros(n), np.zeros(n)
    st = new_state()
    if prev is not None:                                        # carry the book over, re-based
        sh = prev["base"] - base
        for arr, ii, qq in ((bid, prev["bid_i"], prev["bid_q"]), (ask, prev["ask_i"], prev["ask_q"])):
            j = ii + sh
            k = (j >= 0) & (j < n)
            arr[j[k]] = qq[k]
        st[:len(prev["st"])] = prev["st"]
        for c in (GAPS, MSGS, SP, CMP, MATCH, OUTSIDE, STALE, GP, EXACT):
            st[c] = 0
        st[BB] = int(np.flatnonzero(bid).max()) if bid.any() else -1
        nz = np.flatnonzero(ask)
        st[BA] = int(nz.min()) if len(nz) else -1
    snaps, _ = load_snapshots(data, day, base)
    if snaps is None:
        snaps = dict(snap_u=np.zeros(0, np.int64), snap_bi=np.zeros((0, 10), np.int64), snap_bq=np.zeros((0, 10)),
                     snap_ai=np.zeros((0, 10), np.int64), snap_aq=np.zeros((0, 10)))
    midnight = pd.Timestamp(day, tz="UTC").value
    grid_ns = midnight + np.arange(86_400, dtype=np.int64) * 1_000_000_000
    K = len(OFFSETS_BPS)
    out = dict(bid_px=np.zeros((86_400, K)), bid_sz=np.zeros((86_400, K)),
               ask_px=np.zeros((86_400, K)), ask_sz=np.zeros((86_400, K)), ok=np.zeros(86_400, np.int8))
    edges = OFFSETS_BPS / 1e4
    cols = ["event_time_ms", "first_update_id", "final_update_id", "bid_updates_json", "ask_updates_json"]
    bad = 0
    for x in pd.read_csv(dd, usecols=cols, dtype=str, on_bad_lines="skip", chunksize=CHUNK):
        n0 = len(x)
        try:
            c = parse_chunk(x, base)
        except ValueError:                                        # damaged rows: parse one by one
            keep = []
            for r in range(len(x)):
                try:
                    parse_chunk(x.iloc[[r]].copy(), base)
                    keep.append(r)
                except ValueError:
                    pass
            c = parse_chunk(x.iloc[keep].copy(), base)
        bad += n0 - len(c["m_time"])
        run_chunk(c["m_time"], c["m_U"], c["m_u"], c["m_start"], c["m_end"], c["p_side"], c["p_idx"], c["p_qty"],
                  bid, ask, st, base, grid_ns, out["bid_px"], out["bid_sz"], out["ask_px"], out["ask_sz"], out["ok"],
                  edges, WARMUP_SEC * 1_000_000_000, snaps["snap_u"], snaps["snap_bi"], snaps["snap_bq"],
                  snaps["snap_ai"], snaps["snap_aq"], False)
    e = np.zeros(0, np.int64)
    run_chunk(e, e, e, e, e, np.zeros(0, np.int8), e, np.zeros(0), bid, ask, st, base, grid_ns,
              out["bid_px"], out["bid_sz"], out["ask_px"], out["ask_sz"], out["ok"], edges,
              WARMUP_SEC * 1_000_000_000, snaps["snap_u"], snaps["snap_bi"], snaps["snap_bq"],
              snaps["snap_ai"], snaps["snap_aq"], True)

    (proc / day).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_f, t_sec=np.arange(86_400, dtype=float), offsets_bps=OFFSETS_BPS,
                        bid_px=out["bid_px"], bid_sz=out["bid_sz"].astype(np.float32),
                        ask_px=out["ask_px"], ask_sz=out["ask_sz"].astype(np.float32), ok=out["ok"])
    bi, ai = np.flatnonzero(bid), np.flatnonzero(ask)
    np.savez_compressed(proc / day / f"{SYMBOL}_book_state_end.npz", base=base, st=st,
                        bid_i=bi, bid_q=bid[bi], ask_i=ai, ask_q=ask[ai])
    ok = out["ok"] == 1
    cum = lambda side, b: np.median(out[f"{side}_sz"][ok][:, :int(np.searchsorted(OFFSETS_BPS, b)) + 1].sum(axis=1)) \
        if ok.any() else np.nan
    row = dict(date=day, messages=int(st[MSGS]), bad_rows=bad, id_gaps_reset=int(st[GAPS]),
               carried_over=prev is not None, snapshots_compared=int(st[CMP]),
               top10_match_pct=round(100 * st[MATCH] / st[CMP], 3) if st[CMP] else np.nan,
               snapshot_id_equals_message_u_pct=round(100 * st[EXACT] / st[CMP], 2) if st[CMP] else np.nan,
               seconds_ok_pct=round(100 * ok.mean(), 2), updates_outside_range=int(st[OUTSIDE]),
               **{f"median_bid_depth_beyond10_to_{b:g}bps": round(float(cum("bid", b)), 3) for b in (1, 5, 10, 30)},
               **{f"median_ask_depth_beyond10_to_{b:g}bps": round(float(cum("ask", b)), 3) for b in (1, 5, 10, 30)},
               seconds=round(time.time() - t0, 1))
    print(f"  {day}: {row['messages']:,} messages, {row['id_gaps_reset']} gaps, top-10 match "
          f"{row['top10_match_pct']}% of {row['snapshots_compared']:,} snapshots, ok {row['seconds_ok_pct']}% of seconds, "
          f"bid depth beyond level 10 within 5 / 30 bps: {row['median_bid_depth_beyond10_to_5bps']} / "
          f"{row['median_bid_depth_beyond10_to_30bps']} ({row['seconds']}s)")
    return row


def main():
    ap = argparse.ArgumentParser(description="Rebuild the deep BTCUSDT book from diff-depth (task 1.3b)")
    ap.add_argument("--base", required=True, help=r'folder with data\depth10, data\diffdepth and processed\, e.g. "D:\hawkes + RL\Binance_LOB"')
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    base = Path(a.base)
    data, proc = base / "data", base / "processed"
    days = sorted({p.name.split("_")[-1].split(".")[0] for p in (data / "diffdepth").glob(f"{SYMBOL}_diffdepth_*.csv*")})
    all_days = days[:]
    days = [d for d in days if (a.start is None or d >= a.start) and (a.end is None or d <= a.end)]
    print(f"{len(days)} days with diff-depth files: {days[0] if days else '-'} .. {days[-1] if days else '-'}")
    rows = []
    for d in days:
        i = all_days.index(d)
        prev = all_days[i - 1] if i > 0 else None
        if prev and (pd.Timestamp(d) - pd.Timestamp(prev)).days != 1:
            prev = None
        r = process_day(data, proc, d, prev, a.force)
        if r:
            rows.append(r)
    if rows:
        f = proc / "deep_book_summary.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.DataFrame(rows)
        if len(old):
            old = old[~old["date"].isin(new["date"])]
        pd.concat([old, new]).sort_values("date").to_csv(f, index=False)
        print(f"summary: {f}")


if __name__ == "__main__":
    main()
