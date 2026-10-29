"""
binance_collector_multi.py  -  Binance spot market-data collector for ANY symbol (runs under systemd on EC2)

Same recorder as binance_collector.py, with the symbol and folder set on the command line, so extra symbols
(ETHUSDT, SOLUSDT, ...) can run as separate services next to the existing BTCUSDT collector, which is left
untouched. One process per symbol:
    python3 binance_collector_multi.py --symbol ETHUSDT
        -> /home/ubuntu/binance_lob/ethusdt/data/{depth10,diffdepth,aggtrades,snapshots,log}/ETHUSDT_*_<date>.csv
    python3 binance_collector_multi.py --symbol SOLUSDT --base /some/other/folder
Column layout of depth10 and diff-depth is identical to the BTC files, so the same processing scripts apply.

Same output as the original script for the two existing streams (same folders, same columns),
plus three additions needed for book reconstruction and the Hawkes model:

  data/depth10/      BTCUSDT_depth10_<date>.csv      top-10 snapshots every 100 ms      (unchanged)
  data/diffdepth/    BTCUSDT_diffdepth_<date>.csv    incremental updates every 100 ms   (unchanged)
  data/aggtrades/    BTCUSDT_aggtrades_<date>.csv    NEW: every aggregated trade, exact aggressor side
  data/snapshots/    BTCUSDT_snapshot_<date>.jsonl   NEW: full REST book (5000 levels per side), taken
                                                     at every diff-depth (re)connect, on every sequence
                                                     gap, and once an hour
  data/log/          BTCUSDT_events_<date>.csv       NEW: connects, disconnects and sequence gaps,
                                                     so gap periods can be excluded later

Book reconstruction rule (Binance spot): take a snapshot with lastUpdateId L, drop diff rows with
final_update_id <= L, start at the first row with first_update_id <= L+1 <= final_update_id, then
each next row must have first_update_id == previous final_update_id + 1. A break is logged here as
"seq_gap" and a fresh snapshot is taken automatically.

Needs: pip install websockets   (urllib is used for REST, no extra package)
"""

import argparse
import asyncio
import csv
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import websockets

_ap = argparse.ArgumentParser(description="Binance spot order-book / trade collector for one symbol")
_ap.add_argument("--symbol", required=True, help="e.g. ETHUSDT")
_ap.add_argument("--base", default=None, help="data folder (default /home/ubuntu/binance_lob/<symbol>/data)")
_args = _ap.parse_args()
SYMBOL = _args.symbol.upper()
BASE_DIR = Path(_args.base) if _args.base else Path("/home/ubuntu/binance_lob") / SYMBOL.lower() / "data"
WS_BASE = "wss://data-stream.binance.vision/ws/"
REST_DEPTH = f"https://data-api.binance.vision/api/v3/depth?symbol={SYMBOL}&limit=5000"
SNAPSHOT_EVERY_SEC = 3600
RECONNECT_DELAY_SEC = 5

DIRS = {k: BASE_DIR / k for k in ("depth10", "diffdepth", "aggtrades", "snapshots", "log")}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)


def utc_now():
    return datetime.now(timezone.utc)


class DailyCSV:
    """Append-only CSV that rotates at UTC midnight and writes the header once per file."""

    def __init__(self, directory, prefix, header):
        self.directory, self.prefix, self.header = directory, prefix, header
        self.date, self.file, self.writer = None, None, None

    def write(self, when, row):
        date = when.strftime("%Y-%m-%d")
        if date != self.date:
            self.close()
            path = self.directory / f"{self.prefix}_{date}.csv"
            new = not path.exists() or path.stat().st_size == 0
            self.file = open(path, "a", newline="", buffering=1)
            self.writer = csv.writer(self.file)
            if new:
                self.writer.writerow(self.header)
            self.date = date
        self.writer.writerow(row)

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


EVENTS = DailyCSV(DIRS["log"], f"{SYMBOL}_events", ["time_utc", "stream", "event", "detail"])


def log_event(stream, event, detail=""):
    now = utc_now()
    EVENTS.write(now, [now.isoformat(), stream, event, detail])
    print(f"{now.isoformat()} {stream} {event} {detail}", flush=True)


# ------------------------------------------------------------------ REST snapshot ----
_snapshot_lock = asyncio.Lock()


def _fetch_snapshot():
    req = urllib.request.Request(REST_DEPTH, headers={"User-Agent": "lob-collector"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


async def take_snapshot(reason):
    async with _snapshot_lock:
        try:
            data = await asyncio.to_thread(_fetch_snapshot)
        except Exception as e:
            log_event("snapshot", "error", f"{reason}: {e}")
            return
        now = utc_now()
        path = DIRS["snapshots"] / f"{SYMBOL}_snapshot_{now.strftime('%Y-%m-%d')}.jsonl"
        rec = {"receive_time_utc": now.isoformat(), "reason": reason,
               "lastUpdateId": data.get("lastUpdateId"), "bids": data.get("bids", []),
               "asks": data.get("asks", [])}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log_event("snapshot", "taken", f"{reason} lastUpdateId={rec['lastUpdateId']}")


async def hourly_snapshots():
    while True:
        await asyncio.sleep(SNAPSHOT_EVERY_SEC)
        await take_snapshot("hourly")


# ------------------------------------------------------------------ stream handlers ----
D10_HEADER = ["receive_time_utc", "last_update_id"]
for side in ("bid", "ask"):
    for k in range(1, 11):
        D10_HEADER += [f"{side}_price_{k}", f"{side}_qty_{k}"]
DEPTH10 = DailyCSV(DIRS["depth10"], f"{SYMBOL}_depth10", D10_HEADER)

DIFF = DailyCSV(DIRS["diffdepth"], f"{SYMBOL}_diffdepth",
                ["receive_time_utc", "event_time_ms", "symbol", "first_update_id",
                 "final_update_id", "bid_updates_json", "ask_updates_json"])

AGG = DailyCSV(DIRS["aggtrades"], f"{SYMBOL}_aggtrades",
               ["receive_time_utc", "event_time_ms", "trade_time_ms", "agg_trade_id", "price",
                "qty", "first_trade_id", "last_trade_id", "is_buyer_maker"])
# is_buyer_maker = true  -> the seller was the aggressor (sell market order)
# is_buyer_maker = false -> the buyer was the aggressor  (buy market order)


def handle_depth10(now, data):
    row = [now.isoformat(), data.get("lastUpdateId", "")]
    for side in ("bids", "asks"):
        levels = data.get(side, [])
        for i in range(10):
            row.extend(levels[i][:2] if i < len(levels) else ["", ""])
    DEPTH10.write(now, row)


class DiffState:
    last_u = None


def handle_diff(now, data, state):
    U, u = data.get("U"), data.get("u")
    if state.last_u is not None and U is not None and U != state.last_u + 1:
        log_event("diffdepth", "seq_gap", f"expected U={state.last_u + 1} got U={U}")
        asyncio.get_running_loop().create_task(take_snapshot("seq_gap"))
    if u is not None:
        state.last_u = u
    DIFF.write(now, [now.isoformat(), data.get("E", ""), data.get("s", ""), U if U is not None else "",
                     u if u is not None else "", json.dumps(data.get("b", [])),
                     json.dumps(data.get("a", []))])


def handle_agg(now, data):
    AGG.write(now, [now.isoformat(), data.get("E", ""), data.get("T", ""), data.get("a", ""),
                    data.get("p", ""), data.get("q", ""), data.get("f", ""), data.get("l", ""),
                    data.get("m", "")])


# ------------------------------------------------------------------ connection loop ----
async def run_stream(name, stream, on_message, on_connect=None):
    url = WS_BASE + stream
    while True:
        try:
            async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                log_event(name, "connected", stream)
                if on_connect:
                    await on_connect()
                async for message in ws:
                    on_message(utc_now(), json.loads(message))
            log_event(name, "disconnected", "server closed the connection")
        except Exception as e:
            log_event(name, "disconnected", repr(e))
        await asyncio.sleep(RECONNECT_DELAY_SEC)


async def main():
    diff_state = DiffState()

    async def diff_connected():
        diff_state.last_u = None              # sequence restarts on a new connection
        asyncio.get_running_loop().create_task(take_snapshot("connect"))

    await asyncio.gather(
        run_stream("depth10", f"{SYMBOL.lower()}@depth10@100ms", handle_depth10),
        run_stream("diffdepth", f"{SYMBOL.lower()}@depth@100ms",
                   lambda now, d: handle_diff(now, d, diff_state), diff_connected),
        run_stream("aggtrade", f"{SYMBOL.lower()}@aggTrade", handle_agg),
        hourly_snapshots(),
    )


if __name__ == "__main__":
    asyncio.run(main())
