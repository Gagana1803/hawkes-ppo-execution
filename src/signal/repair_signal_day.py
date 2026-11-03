r"""
repair_signal_day.py  -  rebuild the 1-second signal file of ONE day without refitting anything.

Used when a signal file (data\processed\signal\<market>\<date>.csv.gz) is damaged, e.g. because a script was
interrupted while writing it. It recomputes exactly what hawkes_signal.py and hawkes_features_v2.py wrote,
from the SAVED models, so nothing is refitted and no other day changes:
    1. base signal columns     day_features() with results\hawkes\<market>_signal_model.json
    2. Hawkes features v2      day_v2() with the same model
    3. residualised forecasts  with the saved coefficients results\signal\<market>_v2_resid_coefs.json
(The condensed risk columns are added afterwards by risk_features.py, as for every other day.)

Check: every column that also exists in the environment file data\processed\env\<market>\<date>.npz (built
from the original signal file) is compared with the rebuilt values; the script reports the largest difference.

Run from the project folder:
    python src\signal\repair_signal_day.py --market binance --check            (find damaged files)
    python src\signal\repair_signal_day.py --market binance --day 2026-10-12   (rebuild one day)
"""
import argparse
import gzip
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "hawkes"))
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
from hawkes_signal import HawkesModel, day_features  # noqa: E402
from hawkes_features_v2 import day_v2  # noqa: E402

ROOT = ev.ROOT


def safe_replace(src, dst, tries=30):
    """os.replace that waits while Windows (e.g. a virus scanner looking at the new file) still holds it."""
    import gc
    import time as _time
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            gc.collect()
            _time.sleep(1.0)


def roundtrip(f):
    """The pipeline wrote each stage to CSV with 10 significant digits and read it back; do the same."""
    buf = io.StringIO()
    f.to_csv(buf, index=False, float_format="%.10g")
    buf.seek(0)
    return pd.read_csv(buf)


def main():
    ap = argparse.ArgumentParser(description="Rebuild one day's signal file from the saved models")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--day", default=None)
    ap.add_argument("--check", action="store_true", help="read every signal file completely and list damaged ones")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    m, d = a.market, a.day
    if a.check:
        bad = []
        for q in sorted((ROOT / "data" / "processed" / "signal" / m).glob("*.csv.gz")):
            try:
                n = len(pd.read_csv(q, usecols=[0]))
                print(f"  {q.name}: ok ({n:,} rows)")
            except Exception as err:                       # noqa: BLE001
                bad.append(q.name)
                print(f"  {q.name}: DAMAGED ({type(err).__name__})")
        print("damaged: " + (", ".join(bad) if bad else "none"))
        return
    if not d:
        sys.exit("give --day YYYY-MM-DD (or --check)")
    excl = set(cfg.get("binance", {}).get("exclude_book_days", ev.DEFAULT_EXCLUDE_BOOK)) if m == "binance" else set()
    model = HawkesModel.from_json(ROOT / "results" / "hawkes" / f"{m}_signal_model.json", m)

    f = day_features(cfg, m, d, model, d not in excl)
    f.insert(0, "date", d)
    f = roundtrip(f)
    f = day_v2(cfg, m, d, model, f)
    with open(ROOT / "results" / "signal" / f"{m}_v2_resid_coefs.json") as fo:
        coefs = json.load(fo)
    for dst, c in coefs.items():
        src = {"hk_net1_resid": "hawkes_net_1", "hk_net10_resid": "hawkes_net_10"}[dst]
        X = c["features"]
        if all(x in f for x in X):
            Z = (f[X].to_numpy(float) - np.asarray(c["mean"])) / np.asarray(c["sd"])
            f[dst] = f[src].to_numpy(float) - np.c_[np.ones(len(f)), Z] @ np.asarray(c["beta"])
        else:
            f[dst] = np.nan

    p = ROOT / "data" / "processed" / "env" / m / f"{d}.npz"
    if p.exists():
        z = np.load(p)
        worst, n = 0.0, 0
        for k in z.files:
            if k in f and len(z[k]) == len(f) and np.issubdtype(z[k].dtype, np.number):
                x, y = f[k].to_numpy(float), z[k].astype(float)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.any():
                    rel = np.max(np.abs(x[ok] - y[ok]) / (1 + np.abs(y[ok])))
                    worst, n = max(worst, rel), n + 1
        print(f"{d}: {len(f):,} seconds; {n} columns compared with the environment file, "
              f"largest relative difference {worst:.2e}")
        if n == 0 or worst > 1e-4:
            sys.exit("Rebuilt values do NOT match the environment file - signal file not replaced. Send me this output.")
    else:
        print(f"{d}: no environment file to compare with")

    out = ROOT / "data" / "processed" / "signal" / m / f"{d}.csv.gz"
    tmp = out.with_name(out.name + ".tmp")
    f.to_csv(tmp, index=False, compression="gzip", float_format="%.10g")
    with gzip.open(tmp, "rt") as fh:                       # the new file reads back completely
        n_rows = sum(1 for _ in fh) - 1
    if n_rows != len(f):
        sys.exit("the new file did not read back completely - old file kept")
    safe_replace(tmp, out)                                 # atomic: the old file is replaced only when complete
    print(f"written {out}")


if __name__ == "__main__":
    main()
