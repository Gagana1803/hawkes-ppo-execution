"""
run_extract.py  -  edit the settings below, then press the Run (play) button in VS Code.
Keep this file in the same folder as iex_extract.py and iex_deep_filter.py.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iex_extract import extract

# ----------------------------- settings -----------------------------
FILES = [
    r"D:\hawkes + RL\IEX data\20260706_IEXTP1_DEEP1.0.pcap.gz",   # add more files to this list
]
SYMBOLS = ["AAPL"]                      # e.g. ["AAPL", "MSFT"]
OUT_ROOT = r"D:\hawkes + RL\IEX data\extracted"
MAX_PACKETS = None                      # None = whole file; e.g. 2_000_000 for a quick test
# --------------------------------------------------------------------

if __name__ == "__main__":
    for path in FILES:
        extract(path, SYMBOLS, OUT_ROOT, depth=10, max_dist_pct=1.0, max_packets=MAX_PACKETS)
