"""
count_packets.py  -  count the packets in an IEX DEEP capture (.pcap/.pcapng, .gz/.zip).

    python count_packets.py "D:\\hawkes + RL\\IEX data\\20260701_IEXTP1_DEEP1.0.pcap.gz"

It only reads packet headers, so it is faster than the full extraction, but it still has to
decompress the whole file (a few minutes for a full day).
Keep it in the same folder as iex_deep_filter.py.
"""
import sys
import time

from iex_deep_filter import open_packets, open_stream

PATH = r"D:\hawkes + RL\IEX data\20260701_IEXTP1_DEEP1.0.pcap.gz"


def count(path, every=5_000_000):
    f = open_stream(path)
    fmt, packets = open_packets(f)
    n, t0 = 0, time.time()
    try:
        for _ in packets:
            n += 1
            if every and n % every == 0:
                print(f"  {n:,} packets so far | {time.time() - t0:,.0f}s", flush=True)
    except EOFError:
        print("WARNING: compressed file ended early (incomplete download?).")
    f.close()
    print(f"\nformat: {fmt}")
    print(f"total packets in file: {n:,}")
    print(f"time taken: {time.time() - t0:,.0f}s")
    return n


if __name__ == "__main__":
    count(sys.argv[1] if len(sys.argv) > 1 else PATH)