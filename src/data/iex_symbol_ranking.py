"""
iex_symbol_ranking.py  -  which symbols trade most on IEX? Counts, for one IEX DEEP capture (one day),
the trades, shares and dollar value traded and the number of book updates of EVERY symbol.

    python iex_symbol_ranking.py "D:\\hawkes + RL\\IEX data\\raw\\20260715_IEXTP1_DEEP1.0.pcap.gz"

Keep it in the same folder as iex_deep_filter.py (D:\\hawkes + RL). It reads the whole file once
(similar time to one extraction). Output: iex_symbol_ranking_<date>.csv next to the capture, and the
top 30 symbols by number of trades on screen. The number of trades is what matters for the Hawkes model
(AAPL had about 22,000 signed market orders per regular session).
"""
import csv
import os
import re
import sys
import time
from collections import defaultdict

from iex_deep_filter import (DEEP_PROTOCOL_ID, IEXTP, LINK_NAMES, MLEN, TRADE, T_BUY, T_SELL, T_TRADE,
                             open_packets, open_stream)


def rank(path, progress_every=20_000_000):
    trades, shares, value, updates = defaultdict(int), defaultdict(int), defaultdict(float), defaultdict(int)
    f = open_stream(path)
    _, packets = open_packets(f)
    n, t0 = 0, time.time()
    try:
        for lt, pkt in packets:
            n += 1
            if progress_every and n % progress_every == 0:
                print(f"  {n:,} packets | {len(trades):,} symbols with trades | {time.time() - t0:,.0f}s", flush=True)
            link = LINK_NAMES.get(lt)
            if link is None:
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
                continue
            pos, end = base + 40, min(len(pkt), base + 40 + plen)
            for _ in range(mcount):
                if pos + 2 > end:
                    break
                (mlen,) = MLEN.unpack_from(pkt, pos)
                pos += 2
                if mlen == 0:
                    continue
                mt = pkt[pos]
                if mt == T_TRADE and mlen >= TRADE.size:
                    _, _, _, sym, size, price, _ = TRADE.unpack_from(pkt, pos)
                    s = sym.decode("ascii", "replace").strip()
                    trades[s] += 1
                    shares[s] += size
                    value[s] += size * price / 1e4
                elif mt == T_BUY or mt == T_SELL:
                    s = pkt[pos + 10:pos + 18].decode("ascii", "replace").strip()
                    updates[s] += 1
                pos += mlen
    except EOFError:
        print("WARNING: compressed file ended early (incomplete download?).")
    f.close()
    m = re.search(r"(20\d{6})", os.path.basename(path))
    out = os.path.join(os.path.dirname(os.path.abspath(path)), f"iex_symbol_ranking_{m.group(1) if m else 'day'}.csv")
    syms = sorted(set(trades) | set(updates), key=lambda s: -trades.get(s, 0))
    with open(out, "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["rank", "symbol", "trades", "shares", "dollar_value", "book_updates"])
        for i, s in enumerate(syms, 1):
            w.writerow([i, s, trades.get(s, 0), shares.get(s, 0), round(value.get(s, 0.0), 2), updates.get(s, 0)])
    print(f"\n{n:,} packets, {len(syms):,} symbols, {time.time() - t0:,.0f}s.  Top 30 by number of trades (whole day):")
    print(f"{'rank':>4}  {'symbol':<8}{'trades':>12}{'shares':>16}{'dollar value':>18}{'book updates':>15}")
    for i, s in enumerate(syms[:30], 1):
        print(f"{i:>4}  {s:<8}{trades[s]:>12,}{shares[s]:>16,}{value[s]:>18,.0f}{updates.get(s, 0):>15,}")
    print(f"\nFull list: {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python iex_symbol_ranking.py <IEX DEEP capture .pcap.gz>")
    rank(sys.argv[1])
