"""
iex_extract.py  -  IEX DEEP (.pcap/.pcapng, .gz/.zip)  ->  everything the Hawkes + RL project needs

One streaming pass per file (nothing is extracted to disk). For every symbol you ask for it
writes, into <out>/<YYYYMMDD>/ :

  <SYM>_book.csv            RL state + OFI. One row each time the top-N book changes (regular hours).
      ts_ns                 exchange timestamp, integer nanoseconds since epoch (UTC)   [keep as TEXT/int64!]
      t_sec                 seconds since 09:30:00 ET (negative = pre-market)
      ask_price_k, ask_size_k, bid_price_k, bid_size_k   k = 1..depth  (LOBSTER column order)
      mid, spread           dollars
      ofi                   order-flow imbalance accumulated since the previous row
                            (Cont-Kukanov-Stoikov 2014; >0 = buying pressure)
      n_bid_levels, n_ask_levels   live levels within the distance cutoff
      crossed               1 if best bid >= best ask (sanity flag, should be 0)

  <SYM>_trades.csv          every trade print, signed
      ts_ns, t_sec, price, size, trade_id, sale_flags,
      side                  +1 buyer-initiated, -1 seller-initiated, 0 unknown/auction cross
      method                q = quote rule, t = tick rule, 0 = none
      bid, ask              prevailing best quotes used by the quote rule

  <SYM>_hawkes_events.csv   THE INPUT TO THE HAWKES FIT: signed market-order events
      ts_ns, t_sec, side (+1 buy / -1 sell), size, n_prints, vwap
      (prints with the same side inside --merge-us microseconds are one market order)

  <SYM>_meta.csv            system events (open/close) and trading-status changes (halts)

Usage
    python iex_extract.py "D:\\hawkes + RL\\IEX data\\raw\\20260701_IEXTP1_DEEP1.0.pcap.gz" ^
           --symbols AAPL,MSFT --out "D:\\hawkes + RL\\IEX data\\extracted"
    python iex_extract.py "D:\\hawkes + RL\\IEX data\\raw" --symbols AAPL      # every DEEP file in a folder

Needs iex_deep_filter.py in the same folder (it holds the pcap/pcapng reader).
Do NOT open the output CSVs in Excel and save them: it rewrites ts_ns as 1.78291E+18 and destroys
the nanoseconds. Read them with pandas (dtype={"ts_ns": "int64"}).
"""

import argparse
import csv
import glob
import os
import re
import sys
import time
from array import array
from bisect import bisect_left, bisect_right, insort
from collections import Counter
from statistics import median

from iex_deep_filter import (DEEP_PROTOCOL_ID, IEXTP, LEVEL, LINK_NAMES, MLEN, STATUS, SYSEV,
                             T_BUY, T_SELL, T_STATUS, T_SYS, T_TRADE, TRADE, open_packets,
                             open_stream)

TICK = 10_000                 # IEX prices: integers with 4 implied decimals
FLAG_CROSS = 0x08             # sale-condition flag: single-price cross (auction) print
OPEN_ET_SEC = 34200           # 09:30:00 ET in seconds of day


# ------------------------------------------------------------------ order book ----
class SideBook:
    """One side of the book: sorted price list + size dict."""

    def __init__(self, is_bid):
        self.is_bid = is_bid
        self.prices = []
        self.sizes = {}

    def update(self, price, size):
        if size == 0:
            if price in self.sizes:
                del self.sizes[price]
                self.prices.pop(bisect_left(self.prices, price))
        else:
            if price not in self.sizes:
                insort(self.prices, price)
            self.sizes[price] = size

    def best(self):
        if not self.prices:
            return None
        return self.prices[-1] if self.is_bid else self.prices[0]

    def top(self, n, limit):
        out = []
        if self.is_bid:
            for p in reversed(self.prices):
                if p < limit or len(out) >= n:
                    break
                out.append((p, self.sizes[p]))
        else:
            for p in self.prices:
                if p > limit or len(out) >= n:
                    break
                out.append((p, self.sizes[p]))
        return out

    def count_within(self, limit):
        if self.is_bid:
            return len(self.prices) - bisect_left(self.prices, limit)
        return bisect_right(self.prices, limit)


# ------------------------------------------------------------------ session clock ----
class Clock:
    """Tracks exchange system events; gives ET time and the regular-hours window."""

    def __init__(self, full_day, fallback_off_h):
        self.full_day = full_day
        self.fallback_off = int(round(fallback_off_h * 3600))
        self.s_ts = self.r_ts = self.m_ts = None
        self.off = None                      # seconds to add to UTC to get ET

    def on_system(self, code, ts):
        if code == "S":
            self.s_ts = ts
            if self.off is None:
                self.off = 28800 - (ts // 10**9) % 86400
        elif code == "R":
            self.r_ts = ts
            self.off = OPEN_ET_SEC - (ts // 10**9) % 86400
        elif code == "M":
            self.m_ts = ts

    def t_sec(self, ts):
        """Seconds since 09:30:00 ET."""
        off = self.off if self.off is not None else self.fallback_off
        return ((ts + off * 10**9) % (86400 * 10**9)) / 1e9 - OPEN_ET_SEC

    def in_window(self, ts):
        if self.full_day:
            return True
        return self.r_ts is not None and ts >= self.r_ts and (self.m_ts is None or ts <= self.m_ts)

    def past_end(self, ts):
        return (not self.full_day) and self.m_ts is not None and ts > self.m_ts + 2 * 10**9


# ------------------------------------------------------------------ per-symbol state ----
class SymState:
    def __init__(self, sym, out_dir, clock, depth, max_dist_pct, all_events, merge_ns):
        self.sym, self.clock, self.depth = sym, clock, depth
        self.max_dist_pct, self.all_events, self.merge_ns = max_dist_pct, all_events, merge_ns
        self.bids, self.asks = SideBook(True), SideBook(False)
        self.prev = None                     # (bb, qb, ba, qa) of last completed two-sided event
        self.ofi_acc = 0
        self.started = False
        self.last_key = None
        self.pending = None                  # market order being aggregated
        self.last_px = None
        self.last_dir = 0
        self.seen_tid = set()
        self.c = Counter()
        self.spreads, self.nbs, self.nas = array("d"), array("i"), array("i")
        self.first_t = self.last_t = None

        self.f_book = open(os.path.join(out_dir, f"{sym}_book.csv"), "w", newline="")
        self.f_tr = open(os.path.join(out_dir, f"{sym}_trades.csv"), "w", newline="")
        self.f_ev = open(os.path.join(out_dir, f"{sym}_hawkes_events.csv"), "w", newline="")
        self.f_meta = open(os.path.join(out_dir, f"{sym}_meta.csv"), "w", newline="")
        self.w_book, self.w_tr = csv.writer(self.f_book), csv.writer(self.f_tr)
        self.w_ev, self.w_meta = csv.writer(self.f_ev), csv.writer(self.f_meta)
        cols = ["ts_ns", "t_sec"]
        for k in range(1, depth + 1):
            cols += [f"ask_price_{k}", f"ask_size_{k}", f"bid_price_{k}", f"bid_size_{k}"]
        cols += ["mid", "spread", "ofi", "n_bid_levels", "n_ask_levels", "crossed"]
        self.w_book.writerow(cols)
        self.w_tr.writerow(["ts_ns", "t_sec", "price", "size", "trade_id", "sale_flags",
                            "side", "method", "bid", "ask"])
        self.w_ev.writerow(["ts_ns", "t_sec", "side", "size", "n_prints", "vwap"])
        self.w_meta.writerow(["ts_ns", "kind", "a", "b"])

    # ---- limit-order book ----
    def on_level(self, is_bid, price, size, ts, complete):
        (self.bids if is_bid else self.asks).update(price, size)
        if not complete:
            return
        bb, ba = self.bids.best(), self.asks.best()
        if bb is None or ba is None:
            self.c["one_sided"] += 1
            return
        qb, qa = self.bids.sizes[bb], self.asks.sizes[ba]
        if self.prev is None:
            ofi = 0
        else:
            pbb, pqb, pba, pqa = self.prev
            e_b = qb if bb > pbb else (qb - pqb if bb == pbb else -pqb)
            e_a = -qa if ba < pba else (pqa - qa if ba == pba else pqa)
            ofi = e_b + e_a
        self.prev = (bb, qb, ba, qa)

        if not self.clock.in_window(ts):
            self.ofi_acc, self.started = 0, False
            return
        if not self.started:                 # do not count the jump from the pre-open book
            ofi, self.started = 0, True
        self.ofi_acc += ofi

        mid = (bb + ba) / 2
        if self.max_dist_pct > 0:
            reach = mid * self.max_dist_pct / 100
            bid_lim, ask_lim = bb - reach, ba + reach
        else:
            bid_lim, ask_lim = -1, float("inf")
        btop, atop = self.bids.top(self.depth, bid_lim), self.asks.top(self.depth, ask_lim)
        key = (tuple(atop), tuple(btop))
        if not self.all_events and key == self.last_key:
            return
        self.last_key = key

        nb, na = self.bids.count_within(bid_lim), self.asks.count_within(ask_lim)
        crossed = int(bb >= ba)
        t = self.clock.t_sec(ts)
        row = [ts, f"{t:.6f}"]
        for k in range(self.depth):
            ap, asz = (f"{atop[k][0] / TICK:.4f}", atop[k][1]) if k < len(atop) else ("", "")
            bp, bsz = (f"{btop[k][0] / TICK:.4f}", btop[k][1]) if k < len(btop) else ("", "")
            row += [ap, asz, bp, bsz]
        row += [f"{mid / TICK:.4f}", f"{(ba - bb) / TICK:.4f}", self.ofi_acc, nb, na, crossed]
        self.w_book.writerow(row)
        self.ofi_acc = 0
        self.c["book_rows"] += 1
        self.c["crossed"] += crossed
        if len(btop) == self.depth and len(atop) == self.depth:
            self.c["full_depth"] += 1
        if not crossed:
            self.spreads.append((ba - bb) / TICK)
        self.nbs.append(nb)
        self.nas.append(na)
        if self.first_t is None:
            self.first_t = t
        self.last_t = t

    # ---- trades ----
    def on_trade(self, ts, price, size, tid, flags):
        if tid in self.seen_tid:
            self.c["dup_trades"] += 1
            return
        self.seen_tid.add(tid)
        if not self.clock.in_window(ts):
            return
        self.c["trades"] += 1

        bb = ba = None
        if self.prev is not None and self.prev[0] < self.prev[2]:
            bb, ba = self.prev[0], self.prev[2]

        # tick rule (classic Lee-Ready fallback), from consecutive non-auction prints
        tick = 0
        if not (flags & FLAG_CROSS):
            if self.last_px is not None:
                if price > self.last_px:
                    self.last_dir = 1
                elif price < self.last_px:
                    self.last_dir = -1
            self.last_px = price
            tick = self.last_dir

        # quote rule: at/through the quotes, else relative to the mid
        quote = 0
        if bb is not None:
            if price >= ba:
                quote = 1
            elif price <= bb:
                quote = -1
            else:
                m2 = bb + ba                  # 2 * mid
                quote = 1 if 2 * price > m2 else (-1 if 2 * price < m2 else 0)

        if flags & FLAG_CROSS:
            side, method = 0, "0"
        elif quote != 0:
            side, method = quote, "q"
            if tick != 0:
                self.c["qt_both"] += 1
                self.c["qt_agree"] += int(tick == quote)
        elif tick != 0:
            side, method = tick, "t"
        else:
            side, method = 0, "0"
        self.c["side_" + method] += 1

        t = self.clock.t_sec(ts)
        self.w_tr.writerow([ts, f"{t:.6f}", f"{price / TICK:.4f}", size, tid, flags, side, method,
                            f"{bb / TICK:.4f}" if bb is not None else "",
                            f"{ba / TICK:.4f}" if ba is not None else ""])
        if side == 0:
            return
        p = self.pending                      # aggregate prints of one market order
        if p is not None and p[1] == side and ts - p[3] <= self.merge_ns:
            p[2] += size
            p[4] += 1
            p[5] += price * size
            p[3] = ts
        else:
            self.flush_event()
            self.pending = [ts, side, size, ts, 1, price * size]

    def flush_event(self):
        p = self.pending
        if p is None:
            return
        ts, side, size, _, n, pxsum = p
        self.w_ev.writerow([ts, f"{self.clock.t_sec(ts):.6f}", side, size, n,
                            f"{pxsum / size / TICK:.4f}"])
        self.c["events_buy" if side > 0 else "events_sell"] += 1
        self.pending = None

    # ---- misc ----
    def meta(self, ts, kind, a, b=""):
        self.w_meta.writerow([ts, kind, a, b])

    def close(self):
        self.flush_event()
        for f in (self.f_book, self.f_tr, self.f_ev, self.f_meta):
            f.close()

    def report(self):
        c = self.c
        print(f"\n  ---- {self.sym} ----")
        print(f"  book rows written          : {c['book_rows']:,}   (crossed: {c['crossed']:,}, should be 0)")
        if c["book_rows"]:
            print(f"  full {self.depth} levels both sides    : {c['full_depth'] / c['book_rows']:.1%}"
                  f"   | median levels bid {median(self.nbs):g}, ask {median(self.nas):g}")
            if self.spreads:
                print(f"  spread $ median / mean     : {median(self.spreads):.4f} / "
                      f"{sum(self.spreads) / len(self.spreads):.4f}")
            print(f"  book covers t_sec          : {self.first_t:.1f} .. {self.last_t:.1f}"
                  f"   (0 = 09:30 ET, 23400 = 16:00 ET)")
        tr = c["trades"]
        print(f"  trades in window           : {tr:,}   (duplicates dropped: {c['dup_trades']:,})")
        if tr:
            print(f"  signed by quote / tick rule: {c['side_q'] / tr:.1%} / {c['side_t'] / tr:.1%}"
                  f"   | unsigned (cross/unknown): {c['side_0'] / tr:.1%}")
            if c["qt_both"]:
                print(f"  quote vs tick rule agree   : {c['qt_agree'] / c['qt_both']:.1%}"
                      f"  (n={c['qt_both']:,})")
        nbuy, nsell = c["events_buy"], c["events_sell"]
        span = (self.last_t - self.first_t) if (self.first_t is not None and self.last_t) else 0
        print(f"  Hawkes events buy / sell   : {nbuy:,} / {nsell:,}"
              + (f"   (~{(nbuy + nsell) / span:.3f} per second)" if span > 0 else ""))
        if nbuy + nsell < 500:
            print("  NOTE: <500 events - a Hawkes fit will be noisy; use more days or a more liquid symbol.")


# ------------------------------------------------------------------ driver ----
def day_label(path):
    m = re.search(r"(20\d{6})", os.path.basename(path))
    return m.group(1) if m else "unknown_day"


def extract(path, symbols, out_root, depth=10, max_dist_pct=1.0, full_day=False, all_events=False,
            merge_us=0.0, max_packets=None, fallback_off_h=-4.0, progress_every=2_000_000):
    out_dir = os.path.join(out_root, day_label(path))
    os.makedirs(out_dir, exist_ok=True)
    keys = {s.upper().ljust(8).encode("ascii"): s.upper() for s in symbols}
    clock = Clock(full_day, fallback_off_h)
    states = {k: SymState(s, out_dir, clock, depth, max_dist_pct, all_events, int(merge_us * 1000))
              for k, s in keys.items()}

    print(f"\n=== {os.path.basename(path)}  ->  {out_dir}  | symbols: {', '.join(keys.values())}")
    f = open_stream(path)
    fmt, packets = open_packets(f)
    print(f"capture format: {fmt}")
    n_pkt, t0, finished, skipped = 0, time.time(), False, Counter()

    try:
        for lt, pkt in packets:
            n_pkt += 1
            if max_packets and n_pkt > max_packets:
                break
            if progress_every and n_pkt % progress_every == 0:
                print(f"  {n_pkt:,} packets | {time.time() - t0:,.0f}s", flush=True)

            link = LINK_NAMES.get(lt)
            if link is None:
                skipped["link_type"] += 1
                continue
            if link == "eth":
                etype, off = pkt[12:14], 14
                if etype == b"\x81\x00":
                    etype, off = pkt[16:18], 18
                if etype != b"\x08\x00":
                    continue
            else:
                if pkt[14:16] != b"\x08\x00":
                    continue
                off = 16
            if len(pkt) < off + 20 or pkt[off + 9] != 17:
                continue
            base = off + (pkt[off] & 0x0F) * 4 + 8
            if len(pkt) < base + 40:
                continue
            _, _, proto, _, _, plen, mcount, _, _, _ = IEXTP.unpack_from(pkt, base)
            if proto != DEEP_PROTOCOL_ID:
                skipped["not_deep"] += 1
                continue

            pos = base + 40
            end = min(len(pkt), pos + plen)
            for _ in range(mcount):
                if pos + 2 > end:
                    break
                (mlen,) = MLEN.unpack_from(pkt, pos)
                pos += 2
                if mlen == 0:
                    continue
                mt = pkt[pos]
                if mt == T_BUY or mt == T_SELL:
                    st = states.get(pkt[pos + 10:pos + 18])
                    if st is not None:
                        _, flags, ts, _, size, price = LEVEL.unpack_from(pkt, pos)
                        if clock.past_end(ts):
                            finished = True
                            break
                        st.on_level(mt == T_BUY, price, size, ts, flags & 1)
                elif mt == T_TRADE:
                    st = states.get(pkt[pos + 10:pos + 18])
                    if st is not None:
                        _, flags, ts, _, size, price, tid = TRADE.unpack_from(pkt, pos)
                        if clock.past_end(ts):
                            finished = True
                            break
                        st.on_trade(ts, price, size, tid, flags)
                elif mt == T_STATUS:
                    st = states.get(pkt[pos + 10:pos + 18])
                    if st is not None:
                        _, status, ts, _, reason = STATUS.unpack_from(pkt, pos)
                        st.meta(ts, "H", chr(status), reason.decode(errors="ignore").strip())
                elif mt == T_SYS:
                    _, code, ts = SYSEV.unpack_from(pkt, pos)
                    code = chr(code)
                    clock.on_system(code, ts)
                    for st in states.values():
                        st.meta(ts, "S", code)
                pos += mlen
            if finished:
                break
    except EOFError:
        print("\nWARNING: compressed file ended early (incomplete download?). Keeping what was read.")
    f.close()

    print(f"\nread {n_pkt:,} packets in {time.time() - t0:,.0f}s"
          + ("  (stopped after the 16:00 ET close)" if finished else ""))
    if clock.r_ts is None and not full_day:
        print("WARNING: no 09:30 'regular hours' event seen - nothing was written for the regular session. "
              "Was the file truncated before 09:30, or is it a partial download?")
    if clock.m_ts is None and not full_day:
        print("WARNING: no 16:00 close event seen - the file ends before the close (truncated?).")
    if skipped["not_deep"]:
        print("WARNING: some packets were not DEEP (protocol id != 0x8004). Is this a TOPS file?")
    for st in states.values():
        st.close()
        st.report()
    return states


def expand_inputs(items):
    files = []
    for it in items:
        if os.path.isdir(it):
            for pat in ("*DEEP*.pcap*", "*DEEP*.zip"):
                files += glob.glob(os.path.join(it, pat))
        elif any(ch in it for ch in "*?["):
            files += glob.glob(it)
        else:
            files.append(it)
    return sorted(set(files))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IEX DEEP -> Hawkes events + RL order-book snapshots.")
    ap.add_argument("inputs", nargs="+", help="DEEP file(s), glob(s) or a folder of them")
    ap.add_argument("--symbols", default="AAPL", help="comma-separated, e.g. AAPL,MSFT")
    ap.add_argument("--out", default=r"D:\hawkes + RL\IEX data\extracted")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--max-dist-pct", type=float, default=1.0,
                    help="ignore levels more than this %% of mid behind the best price on their side (0 = off)")
    ap.add_argument("--full-day", action="store_true",
                    help="also keep pre-market and after-hours (default: regular session 09:30-16:00 ET)")
    ap.add_argument("--all-events", action="store_true",
                    help="write a book row for every completed event (default: only when the top-N changes)")
    ap.add_argument("--merge-us", type=float, default=0.0,
                    help="merge same-side prints within this many microseconds into one market order")
    ap.add_argument("--max-packets", type=int, default=None, help="quick test on the first N packets")
    ap.add_argument("--utc-offset-hours", type=float, default=-4.0,
                    help="ET offset used only if the file has no clock events (default -4)")
    ap.add_argument("--force", action="store_true", help="redo days that already have output")
    a = ap.parse_args()

    syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    files = expand_inputs(a.inputs)
    if not files:
        sys.exit("No input files found.")
    for path in files:
        out_dir = os.path.join(a.out, day_label(path))
        if not a.force and all(os.path.exists(os.path.join(out_dir, f"{s}_hawkes_events.csv")) for s in syms):
            print(f"{os.path.basename(path)}: already extracted, skipping (use --force to redo)")
            continue
        extract(path, syms, a.out, a.depth, a.max_dist_pct, a.full_day, a.all_events, a.merge_us,
                a.max_packets, a.utc_offset_hours)
