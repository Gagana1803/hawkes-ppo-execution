"""tests/test_deep_book.py - checks binance_deep_book.py on a simulated order book with known answers:
two days of diff-depth messages and depth10 snapshots from a random book (with one gap in the update ids),
then the rebuilt top 10 must match every snapshot and the depth buckets must equal the true book.
Run from the project folder:  python tests\\test_deep_book.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "data"))
import binance_deep_book as D

rng = np.random.default_rng(7)
tmp = Path(tempfile.mkdtemp())
for f in ("diffdepth", "depth10"):
    (tmp / "data" / f).mkdir(parents=True)
proc = tmp / "processed"
ok_all = True
def check(name, cond, extra=""):
    global ok_all; ok_all &= bool(cond); print(f"[{'OK ' if cond else 'BAD'}] {name} {extra}")

book = {"b": {}, "a": {}}                         # true book: tick index -> qty
mid_tick = 8_500_000                               # 85,000.00 USDT
for k in range(1, 4000):                           # initial book +-40 bps
    book["b"][mid_tick - k] = round(float(rng.exponential(0.5)), 5)
    book["a"][mid_tick + k] = round(float(rng.exponential(0.5)), 5)
u = 1000
truth = {}                                          # (day, second) -> copy of the book
days = ["2026-10-06", "2026-10-07"]
for di, day in enumerate(days):
    midnight = pd.Timestamp(day, tz="UTC").value // 1_000_000
    diff_rows, snap_rows = [], []
    t_ms = midnight + 1000 * 1800                    # messages from 00:30 to 03:30 UTC, one per second
    for m in range(10_800):
        t_ms += 1000
        best_b, best_a = max(book["b"]), min(book["a"])
        ub, ua = ({}, {}) if (di or m) else (dict(book["b"]), dict(book["a"]))   # first message: whole book
        for _ in range(rng.integers(5, 30)):
            side = rng.integers(2)
            if side == 0:
                p = best_b - int(rng.geometric(0.01)) + 1 + (1 if rng.random() < 0.05 else 0)
                if p >= best_a: continue
                q = 0.0 if rng.random() < 0.3 else round(float(rng.exponential(0.5)), 5)
                ub[p] = q
            else:
                p = best_a + int(rng.geometric(0.01)) - 1 - (1 if rng.random() < 0.05 else 0)
                if p <= best_b: continue
                q = 0.0 if rng.random() < 0.3 else round(float(rng.exponential(0.5)), 5)
                ua[p] = q
        if not any(q > 0 for p, q in ub.items()) and len(book["b"]) < 50: ub = {}
        U, u = u + 1, u + rng.integers(1, 20)
        gap = di == 1 and m == 3000                  # one missed message on day 2
        for p, q in ub.items():
            if q > 0: book["b"][p] = q
            else: book["b"].pop(p, None)
        for p, q in ua.items():
            if q > 0: book["a"][p] = q
            else: book["a"].pop(p, None)
        if len(book["b"]) < 15 or len(book["a"]) < 15:
            raise RuntimeError("simulated book too thin")
        if not gap:
            diff_rows.append([pd.Timestamp(t_ms + 50, unit="ms", tz="UTC").isoformat(), t_ms, "BTCUSDT", U, u,
                              json.dumps([[f"{p / 100:.2f}", f"{q:.8f}"] for p, q in ub.items()]),
                              json.dumps([[f"{p / 100:.2f}", f"{q:.8f}"] for p, q in ua.items()])])
        bs, as_ = sorted(book["b"], reverse=True)[:10], sorted(book["a"])[:10]
        snap_rows.append([pd.Timestamp(t_ms + 60, unit="ms", tz="UTC").isoformat(), u]
                         + sum(([f"{p / 100:.2f}", f"{book['b'][p]:.8f}", f"{a / 100:.2f}", f"{book['a'][a]:.8f}"]
                                for p, a in zip(bs, as_)), []))
        sec = (t_ms - midnight) // 1000              # state after all messages with E <= this second
        if m % 97 == 0:
            truth[(day, sec)] = ({k: v for k, v in book["b"].items()}, {k: v for k, v in book["a"].items()})
    pd.DataFrame(diff_rows, columns=["receive_time_utc", "event_time_ms", "symbol", "first_update_id", "final_update_id",
                                     "bid_updates_json", "ask_updates_json"]).to_csv(
        tmp / "data" / "diffdepth" / f"BTCUSDT_diffdepth_{day}.csv", index=False)
    cols = ["receive_time_utc", "last_update_id"] + [f"{s}_{q}_{k}" for k in range(1, 11) for s in ("bid", "ask") for q in ("price", "qty")]
    pd.DataFrame(snap_rows, columns=cols).to_csv(tmp / "data" / "depth10" / f"BTCUSDT_depth10_{day}.csv", index=False)

rows = []
for i, day in enumerate(days):
    rows.append(D.process_day(tmp / "data", proc, day, days[i - 1] if i else None))
r1, r2 = rows
check("day 1: rebuilt top 10 matches every snapshot after warm-up", r1["top10_match_pct"] == 100.0,
      f"({r1['top10_match_pct']}% of {r1['snapshots_compared']})")
check("day 2: book carried over from day 1", r2["carried_over"])
check("day 2: the missing message is detected as a gap", r2["id_gaps_reset"] == 1)

def true_buckets(b, a):
    out = {}
    for side, lv, down in (("bid", b, True), ("ask", a, False)):
        ps = sorted(lv, reverse=down)
        best = ps[0] / 100
        sz = np.zeros(len(D.OFFSETS_BPS)); pq = np.zeros(len(D.OFFSETS_BPS))
        for p in ps[10:]:
            frac = (1 - p / 100 / best) if down else (p / 100 / best - 1)
            j = int(np.searchsorted(D.OFFSETS_BPS / 1e4 + 1e-12, frac))
            if j < len(sz):
                sz[j] += lv[p]; pq[j] += lv[p] * p / 100
        out[side] = (sz, pq)
    return out

GAP_SEC = 1800 + 3002                              # second of the first message after the missing one
bad, n_cmp, n_skip, n_after, over = 0, 0, 0, 0, 0
for day in days:
    z = np.load(proc / day / "BTCUSDT_deep_book.npz")
    for (d, sec), (b, a) in truth.items():
        if d != day:
            continue
        if not z["ok"][sec]:
            n_skip += 1
            continue
        tb = true_buckets(b, a)
        if day == days[1] and sec >= GAP_SEC:          # rebuilt after the gap: may miss untouched levels
            n_after += 1
            over += sum(np.any(z[f"{sd}_sz"][sec] > tb[sd][0] + 1e-4) for sd in ("bid", "ask"))
            continue
        n_cmp += 1
        for side in ("bid", "ask"):
            sz, pq = tb[side]
            got_sz = z[f"{side}_sz"][sec].astype(float)
            got_px = z[f"{side}_px"][sec]
            if not np.allclose(got_sz, sz, atol=1e-4):
                bad += 1
            elif np.any((sz > 0) & (np.abs(got_px - np.where(sz > 0, pq / np.maximum(sz, 1e-12), 0)) > 1e-6)):
                bad += 1
check("depth buckets equal the true book", n_cmp > 100 and bad == 0, f"({n_cmp} seconds compared, {bad} wrong)")
z2 = np.load(proc / days[1] / "BTCUSDT_deep_book.npz")
check("after the gap: flagged not ok during warm-up", z2["ok"][GAP_SEC + 1] == 0 and z2["ok"][GAP_SEC + 601] == 1)
check("after the gap: depth never overstated (conservative)", n_after > 20 and over == 0, f"({n_after} seconds)")
check("day 2: top 10 matches before the gap and after the warm-up", r2["top10_match_pct"] >= 99.0, f"({r2['top10_match_pct']}%)")
print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
