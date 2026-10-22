"""
iex_deep_filter.py

Stream-read an IEX DEEP historical file (.pcap / .pcapng, optionally .gz or .zip),
keep only the symbols you ask for, and write small CSVs. Nothing is extracted to
disk, so the multi-GB decompressed capture never exists.

Outputs (in OUT_DIR):
    levels.csv  price-level updates: ts_ns, symbol, side(B/S), price, size, event_complete
    trades.csv  trade reports:       ts_ns, symbol, price, size, trade_id, sale_flags
    meta.csv    system events, trading status (halts), security directory

Format notes (IEX DEEP 1.0 over IEX-TP, all little-endian):
    - price = signed 64-bit integer, 4 implied decimals (divide by 10_000)
    - timestamp = nanoseconds since the Unix epoch (UTC)
    - price-level size is the AGGREGATE size at that price; size 0 = level removed
    - DEEP has no order IDs and no aggressor side on trades
"""

import csv
import gzip
import os
import struct
import sys
import time
import zipfile
from collections import Counter

# ----------------------------------------------------------------- config ----
PATH = r"D:\hawkes + RL\IEX data\20260701_IEXTP1_DEEP1.0.pcap.gz"   # file exactly as downloaded
OUT_DIR = r"D:\hawkes + RL\IEX data\filtered20210701"
SYMBOLS = {"AAPL"}          # add others, e.g. {"AAPL", "MSFT", "AMZN", "GOOG", "INTC"}
MAX_PACKETS = None          # e.g. 2_000_000 for a quick test run; None = whole file
# ------------------------------------------------------------------------------

PCAP_MAGICS = {
    b"\xd4\xc3\xb2\xa1": "<", b"\x4d\x3c\xb2\xa1": "<",   # classic pcap, little-endian
    b"\xa1\xb2\xc3\xd4": ">", b"\xa1\xb2\x3c\x4d": ">",   # classic pcap, big-endian
}
PCAPNG_SHB = b"\x0a\x0d\x0d\x0a"          # pcapng Section Header Block type
IEXTP = struct.Struct("<BBHIIHHQQQ")      # 40-byte IEX-TP header
MLEN = struct.Struct("<H")                # 2-byte length prefix before each message
LEVEL = struct.Struct("<BBQ8sIq")         # '8' buy-side / '5' sell-side update, 30 bytes
TRADE = struct.Struct("<BBQ8sIqq")        # 'T' trade report, 38 bytes
STATUS = struct.Struct("<BBQ8s4s")        # 'H' trading status, 22 bytes
DIRECT = struct.Struct("<BBQ8sIqB")       # 'D' security directory, 31 bytes
SYSEV = struct.Struct("<BBQ")             # 'S' system event, 10 bytes

DEEP_PROTOCOL_ID = 0x8004
T_BUY, T_SELL, T_TRADE, T_STATUS, T_DIR, T_SYS = 56, 53, 84, 72, 68, 83  # '8','5','T','H','D','S'
LINK_NAMES = {1: "eth", 113: "sll"}       # supported link-layer types


def open_stream(path):
    """Open .pcap(ng) / .gz / .zip as a binary stream without extracting to disk."""
    with open(path, "rb") as f:
        head = f.read(4)
    if head[:2] == b"\x1f\x8b":
        return gzip.open(path, "rb")
    if head[:2] == b"PK":
        z = zipfile.ZipFile(path)
        return z.open(z.namelist()[0])
    return open(path, "rb", buffering=1 << 20)


def _iter_pcap(f, endian):
    """Classic pcap: yields (link_type, packet_bytes)."""
    hdr = f.read(20)
    network = struct.unpack(endian + "HHiIII", hdr)[5]
    rec = struct.Struct(endian + "IIII")
    while True:
        h = f.read(16)
        if len(h) < 16:
            return
        incl = rec.unpack(h)[2]
        pkt = f.read(incl)
        if len(pkt) < incl:
            return
        yield network, pkt


def _iter_pcapng(f):
    """pcapng: yields (link_type, packet_bytes) from Enhanced/Simple Packet Blocks."""
    # first block is the Section Header Block; its byte-order magic fixes endianness
    len_raw = f.read(4)
    bom = f.read(4)
    if bom == b"\x4d\x3c\x2b\x1a":
        endian = "<"
    elif bom == b"\x1a\x2b\x3c\x4d":
        endian = ">"
    else:
        raise ValueError(f"Bad pcapng byte-order magic {bom.hex()}")
    total = struct.unpack(endian + "I", len_raw)[0]
    f.read(total - 12)                       # skip rest of the SHB
    link_types = []
    while True:
        h = f.read(8)
        if len(h) < 8:
            return
        btype, blen = struct.unpack(endian + "II", h)
        body = f.read(blen - 8)
        if len(body) < blen - 8:
            return
        if btype == 0x00000006:                                   # Enhanced Packet Block
            iface, _, _, caplen, _ = struct.unpack_from(endian + "IIIII", body, 0)
            if iface < len(link_types):
                yield link_types[iface], body[20:20 + caplen]
        elif btype == 0x00000001:                                 # Interface Description Block
            link_types.append(struct.unpack_from(endian + "HH", body, 0)[0])
        elif btype == 0x00000003:                                 # Simple Packet Block
            orig = struct.unpack_from(endian + "I", body, 0)[0]
            if link_types:
                yield link_types[0], body[4:-4][:orig]
        elif btype == 0x0A0D0D0A:                                 # new section
            endian = "<" if body[:4] == b"\x4d\x3c\x2b\x1a" else ">"
            link_types = []
        # every other block type (name resolution, statistics, ...) is skipped


def open_packets(f):
    magic = f.read(4)
    if magic in PCAP_MAGICS:
        return "pcap", _iter_pcap(f, PCAP_MAGICS[magic])
    if magic == PCAPNG_SHB:
        return "pcapng", _iter_pcapng(f)
    raise ValueError(f"Unrecognised capture header {magic.hex()} (expected pcap or pcapng).")


def filter_deep(path, symbols, out_dir, max_packets=None, progress_every=1_000_000):
    os.makedirs(out_dir, exist_ok=True)
    syms = {s.upper().ljust(8).encode("ascii") for s in symbols}
    counts = Counter()
    first_ts = last_ts = None

    f = open_stream(path)
    fmt, packets = open_packets(f)
    print(f"Detected capture format: {fmt}")

    with open(os.path.join(out_dir, "levels.csv"), "w", newline="") as fl, \
         open(os.path.join(out_dir, "trades.csv"), "w", newline="") as ft, \
         open(os.path.join(out_dir, "meta.csv"), "w", newline="") as fm:
        lw, tw, mw = csv.writer(fl), csv.writer(ft), csv.writer(fm)
        lw.writerow(["ts_ns", "symbol", "side", "price", "size", "event_complete"])
        tw.writerow(["ts_ns", "symbol", "price", "size", "trade_id", "sale_flags"])
        mw.writerow(["ts_ns", "kind", "symbol", "a", "b"])

        n_pkt = 0
        t0 = time.time()
        try:
            for lt, pkt in packets:
                n_pkt += 1
                if max_packets and n_pkt > max_packets:
                    break
                if progress_every and n_pkt % progress_every == 0:
                    print(f"  {n_pkt:,} packets  |  kept {counts['level']:,} levels, "
                          f"{counts['trade']:,} trades  |  {time.time() - t0:,.0f}s", flush=True)

                # --- Ethernet / IPv4 / UDP -> IEX-TP payload ---
                link = LINK_NAMES.get(lt)
                if link is None:
                    counts["skipped_link_type"] += 1
                    continue
                if link == "eth":
                    etype, off = pkt[12:14], 14
                    if etype == b"\x81\x00":                # VLAN tag
                        etype, off = pkt[16:18], 18
                    if etype != b"\x08\x00":
                        counts["skipped_non_ip"] += 1
                        continue
                else:
                    if pkt[14:16] != b"\x08\x00":
                        counts["skipped_non_ip"] += 1
                        continue
                    off = 16
                if len(pkt) < off + 20 or pkt[off + 9] != 17:
                    counts["skipped_non_udp"] += 1
                    continue
                base = off + (pkt[off] & 0x0F) * 4 + 8
                if len(pkt) < base + 40:
                    counts["skipped_short"] += 1
                    continue

                _, _, proto, _, _, plen, mcount, _, _, _ = IEXTP.unpack_from(pkt, base)
                if proto != DEEP_PROTOCOL_ID:
                    counts["skipped_not_deep"] += 1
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
                    counts["messages_seen"] += 1

                    if mt == T_BUY or mt == T_SELL:
                        if pkt[pos + 10:pos + 18] in syms:
                            _, flags, ts, sym, size, price = LEVEL.unpack_from(pkt, pos)
                            lw.writerow((ts, sym.decode().strip(), "B" if mt == T_BUY else "S",
                                         f"{price / 10000:.4f}", size, flags & 1))
                            counts["level"] += 1
                            if first_ts is None:
                                first_ts = ts
                            last_ts = ts
                    elif mt == T_TRADE:
                        if pkt[pos + 10:pos + 18] in syms:
                            _, flags, ts, sym, size, price, tid = TRADE.unpack_from(pkt, pos)
                            tw.writerow((ts, sym.decode().strip(), f"{price / 10000:.4f}", size, tid, flags))
                            counts["trade"] += 1
                    elif mt == T_STATUS:
                        if pkt[pos + 10:pos + 18] in syms:
                            _, status, ts, sym, reason = STATUS.unpack_from(pkt, pos)
                            mw.writerow((ts, "H", sym.decode().strip(), chr(status),
                                         reason.decode(errors="ignore").strip()))
                            counts["status"] += 1
                    elif mt == T_DIR:
                        if pkt[pos + 10:pos + 18] in syms:
                            _, _, ts, sym, lot, poc, _ = DIRECT.unpack_from(pkt, pos)
                            mw.writerow((ts, "D", sym.decode().strip(), lot, f"{poc / 10000:.4f}"))
                            counts["directory"] += 1
                    elif mt == T_SYS:
                        _, code, ts = SYSEV.unpack_from(pkt, pos)
                        mw.writerow((ts, "S", "", chr(code), ""))
                        counts["system"] += 1
                    pos += mlen
        except EOFError:
            print("\nWARNING: the compressed file ended early (incomplete download?). "
                  "Keeping everything read up to that point.")

    f.close()
    print("\nDone.")
    print(f"  packets read      : {n_pkt:,}")
    print(f"  messages seen     : {counts['messages_seen']:,}")
    for k in ("level", "trade", "status", "directory", "system"):
        print(f"  kept {k:<10}   : {counts[k]:,}")
    for k in ("skipped_link_type", "skipped_non_ip", "skipped_non_udp", "skipped_short", "skipped_not_deep"):
        if counts[k]:
            print(f"  {k:<18}: {counts[k]:,}")
    if counts["skipped_not_deep"]:
        print("  WARNING: some packets were not DEEP (protocol id != 0x8004). Is this a TOPS file?")
    if first_ts:
        print(f"  first/last kept level update (ns since epoch): {first_ts} / {last_ts}")
    return counts


if __name__ == "__main__":
    # usage: python iex_deep_filter.py [file] [out_dir] [SYM1,SYM2,...]
    path = sys.argv[1] if len(sys.argv) > 1 else PATH
    out_dir = sys.argv[2] if len(sys.argv) > 2 else OUT_DIR
    symbols = set(sys.argv[3].upper().split(",")) if len(sys.argv) > 3 else SYMBOLS
    filter_deep(path, symbols, out_dir, max_packets=MAX_PACKETS)
