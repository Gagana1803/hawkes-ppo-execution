r"""
stylized_facts.py  -  tracker task 1.2: stylized facts of AAPL (IEX) and BTCUSDT (Binance) side by side.

Uses training + validation days only, through events.py (same data the Hawkes fit will use).

  1 spread           distribution of the best bid-ask spread, in ticks and basis points (1-second grid)
  2 intraday         events per 5 minutes across the session (seasonality the Hawkes fit must handle)
  3 inter-event      waiting times between market orders: coefficient of variation (Poisson = 1),
                     raw and after removing intraday seasonality (30-minute blocks)
  4 clustering       Fano factor (variance / mean of event counts) for 0.1 s to 60 s windows inside
                     30-minute blocks (Poisson = 1; > 1 means clustering, the motivation for Hawkes)
  5 order-flow sign  autocorrelation of buy/sell signs, lags 1-100 (long memory of order flow)
  6 returns          autocorrelation of 1-second mid returns (bid-ask bounce), of absolute 1-minute
                     returns (volatility clustering), excess kurtosis of 1-minute returns (fat tails)
  7 order size       median and tail of market-order sizes

Run from the project folder:
    python src\data\stylized_facts.py
    python src\data\stylized_facts.py --markets iex          # one market only
Outputs:
    results\eda\stylized_facts_summary.csv
    results\eda\intraday_activity.csv
    results\figures\sf_spread.png, sf_intraday.png, sf_interevent.png, sf_fano.png,
                    sf_sign_acf.png, sf_returns.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

ROOT = ev.ROOT
NAMES = {"iex": "AAPL (IEX)", "binance": "BTCUSDT (Binance)"}
TICK = {"iex": 0.01, "binance": 0.01}
BLOCK = 1800.0                      # 30-minute blocks treated as locally stationary
FANO_WINDOWS = [0.1, 1.0, 10.0, 60.0]
SIGN_LAGS = 100


def acf(x, nlags):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) <= nlags + 1:
        return None
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: nlags + 1]
    return a / a[0] if a[0] > 0 else None


class Acc:
    """Weighted running averages and pooled samples for one market."""

    def __init__(self, market):
        self.m = market
        lo, hi = ev.session(market)
        self.bins = np.arange(lo, hi + 1e-9, 300.0)
        self.intraday = np.zeros(len(self.bins) - 1)
        self.intraday_days = []
        self.n_days = self.n_book_days = 0
        self.n_events = self.n_buy = 0
        self.spread_bps, self.spread_ticks = [], []
        self.dur_raw, self.dur_norm = [], []
        self.fano = {w: [0.0, 0] for w in FANO_WINDOWS}
        self.sign_acf, self.sign_w = np.zeros(SIGN_LAGS + 1), 0
        self.r1_acf, self.r1_w = np.zeros(11), 0
        self.absr_acf, self.absr_w = np.zeros(31), 0
        self.r60 = []
        self.sizes = []

    # ---- events ----
    def add_events(self, e, gaps_tsec):
        t = e["t_sec"].to_numpy()
        s = e["side"].to_numpy()
        lo, hi = ev.session(self.m)
        keep = (t >= lo) & (t < hi)
        t, s, size = t[keep], s[keep], e["size"].to_numpy(float)[keep]
        if len(t) < 10:
            return
        self.n_days += 1
        self.n_events += len(t)
        self.n_buy += int((s == 1).sum())
        self.sizes.append(size)
        h = np.histogram(t, self.bins)[0]
        self.intraday += h
        self.intraday_days.append(h)

        d = np.diff(t)
        mid_t = (t[1:] + t[:-1]) / 2
        crosses_gap = np.zeros(len(d), dtype=bool)
        for g0, g1 in gaps_tsec:
            crosses_gap |= (t[:-1] < g1) & (t[1:] > g0)
        d, mid_t = d[~crosses_gap], mid_t[~crosses_gap]
        self.dur_raw.append(d)
        blk = (mid_t // BLOCK).astype(int)
        for b in np.unique(blk):
            db = d[blk == b]
            if len(db) >= 20 and db.mean() > 0:
                self.dur_norm.append(db / db.mean())

        for b0 in np.arange(lo, hi, BLOCK):
            tb = t[(t >= b0) & (t < b0 + BLOCK)]
            if len(tb) < 50 or any(g0 < b0 + BLOCK and g1 > b0 for g0, g1 in gaps_tsec):
                continue
            for w in FANO_WINDOWS:
                c = np.histogram(tb, np.arange(b0, b0 + BLOCK + 1e-9, w))[0]
                if c.mean() > 0:
                    self.fano[w][0] += c.var() / c.mean()
                    self.fano[w][1] += 1

        a = acf(s, SIGN_LAGS)
        if a is not None:
            self.sign_acf += a * len(s)
            self.sign_w += len(s)

    # ---- book ----
    def add_book(self, tsec, bid, ask, gaps_tsec):
        lo, hi = ev.session(self.m)
        grid = np.arange(lo + 1, hi, 1.0)
        i = np.searchsorted(tsec, grid, side="right") - 1
        ok = i >= 0
        if self.m == "binance":
            ok &= (grid - tsec[np.maximum(i, 0)]) <= 5.0          # no stale quotes across gaps
            for g0, g1 in gaps_tsec:
                ok &= ~((grid >= g0) & (grid <= g1))
        if ok.sum() < 100:
            return
        self.n_book_days += 1
        b = np.where(ok, bid[np.maximum(i, 0)], np.nan)
        a = np.where(ok, ask[np.maximum(i, 0)], np.nan)
        valid = ok & (a > b)
        mid = np.where(valid, (a + b) / 2, np.nan)
        sp = a[valid] - b[valid]
        self.spread_ticks.append(np.round(sp / TICK[self.m]))
        self.spread_bps.append(sp / mid[valid] * 1e4)

        lm = np.log(mid)
        r1 = np.diff(lm)
        x = acf(np.nan_to_num(r1 - np.nanmean(r1)), 10)
        if x is not None:
            self.r1_acf += x * np.isfinite(r1).sum()
            self.r1_w += np.isfinite(r1).sum()
        r60 = np.diff(lm[::60])
        r60 = r60[np.isfinite(r60)]
        if len(r60) > 40:
            self.r60.append(r60 / r60.std() if r60.std() > 0 else r60)
            y = acf(np.abs(r60), 30)
            if y is not None:
                self.absr_acf += y * len(r60)
                self.absr_w += len(r60)

    def median_intraday(self):
        """Median across days per 5-minute bucket, so one extreme day cannot dominate."""
        return np.median(np.vstack(self.intraday_days), axis=0) if self.intraday_days else self.intraday

    # ---- results ----
    def summary(self):
        cat = lambda v: np.concatenate(v) if v else np.array([np.nan])
        sb, st = cat(self.spread_bps), cat(self.spread_ticks)
        dr, dn = cat(self.dur_raw), cat(self.dur_norm)
        r60, sz = cat(self.r60), cat(self.sizes)
        per = self.median_intraday()
        inner = per[1:-1] if len(per) > 2 else per
        sign = self.sign_acf / max(1, self.sign_w)
        r1 = self.r1_acf / max(1, self.r1_w)
        ab = self.absr_acf / max(1, self.absr_w)
        k = (pd.Series(r60).kurt() if len(r60) > 10 else np.nan)
        return {
            "days (events)": self.n_days, "days (book)": self.n_book_days,
            "market orders, total": self.n_events,
            "market orders per day": self.n_events / max(1, self.n_days),
            "buy share %": 100 * self.n_buy / max(1, self.n_events),
            "spread median, ticks": np.nanmedian(st), "spread median, bps": np.nanmedian(sb),
            "spread p90, bps": np.nanpercentile(sb, 90),
            "intraday max/min 5-min activity (median day)": inner.max() / inner.min() if inner.min() > 0 else np.nan,
            "inter-event CV, raw (Poisson=1)": np.nanstd(dr) / np.nanmean(dr),
            "inter-event CV, deseasonalised": np.nanstd(dn) / np.nanmean(dn),
            **{f"Fano factor {w:g}s (Poisson=1)": self.fano[w][0] / max(1, self.fano[w][1]) for w in FANO_WINDOWS},
            "sign ACF lag 1": sign[1], "sign ACF lag 10": sign[10], "sign ACF lag 100": sign[100],
            "1s return ACF lag 1": r1[1], "|1min return| ACF lag 1": ab[1], "|1min return| ACF lag 10": ab[10],
            "1min return excess kurtosis": k,
            "order size median": np.nanmedian(sz), "order size p99": np.nanpercentile(sz, 99),
        }


def to_tsec_gaps(cfg, market, day):
    if market != "binance":
        return []
    midnight = int(pd.Timestamp(day, tz="UTC").value)
    return [((g0 - midnight) / 1e9, (g1 - midnight) / 1e9) for g0, g1 in ev.binance_gaps(cfg, day)]


def main():
    ap = argparse.ArgumentParser(description="Stylized facts (task 1.2)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--markets", nargs="*", default=["iex", "binance"], choices=["iex", "binance"])
    a = ap.parse_args()
    cfg = ev.load_config(a.config)

    accs = {}
    for m in a.markets:
        acc = Acc(m)
        ev_days = ev.days(cfg, m)
        bk_days = set(ev.days(cfg, m, need_book=True))
        if not ev_days:
            print(f"{NAMES[m]}: no train/validation days found - skipped")
            continue
        print(f"{NAMES[m]}: {len(ev_days)} days")
        for d in ev_days:
            gaps = to_tsec_gaps(cfg, m, d)
            acc.add_events(ev.events(cfg, m, d), gaps)
            if d in bk_days:
                T, tsec, bid, ask = ev.book(cfg, m, d)
                acc.add_book(tsec, bid, ask, gaps)
            print(f"   {d} done", flush=True)
        accs[m] = acc
    if not accs:
        sys.exit("Nothing to analyse.")

    eda, figs = ROOT / "results" / "eda", ROOT / "results" / "figures"
    eda.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame({NAMES[m]: acc.summary() for m, acc in accs.items()})
    summ.to_csv(eda / "stylized_facts_summary.csv")
    pd.set_option("display.width", 160)
    print("\n================ stylized facts (train + validation days) ================")
    print(summ.apply(lambda c: c.map(lambda v: f"{v:,.3f}" if isinstance(v, float) else f"{v:,}")).to_string())

    rows = []
    for m, acc in accs.items():
        mean, med = acc.intraday / max(1, acc.n_days), acc.median_intraday()
        rows += [{"market": NAMES[m], "bucket_start_t_sec": b, "mean_per_day": c, "median_per_day": d}
                 for b, c, d in zip(acc.bins[:-1], mean, med)]
    pd.DataFrame(rows).to_csv(eda / "intraday_activity.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped")
        return
    col = {"iex": "#1f6f8b", "binance": "#d2691e"}

    fig, axes = plt.subplots(1, len(accs), figsize=(6 * len(accs), 3.8), squeeze=False)
    for ax, (m, acc) in zip(axes[0], accs.items()):
        st = np.concatenate(acc.spread_ticks) if acc.spread_ticks else np.array([])
        st = st[st >= 1]
        cap = 30 if m == "iex" else 10
        k = np.clip(st, 1, cap).astype(int)
        share = np.bincount(k, minlength=cap + 1)[1:] / max(1, len(k)) * 100
        ax.bar(np.arange(1, cap + 1), share, color=col[m])
        ax.set_xlabel(f"spread (ticks of ${TICK[m]:.2f}; last bar = {cap}+)")
        ax.set_ylabel("% of time (1-second samples)")
        med_bps = np.nanmedian(np.concatenate(acc.spread_bps)) if acc.spread_bps else np.nan
        ax.set_title(f"{NAMES[m]}  (median {np.nanmedian(st):.0f} ticks = {med_bps:.3g} bps)")
    fig.suptitle("Best bid-ask spread"); fig.tight_layout(); fig.savefig(figs / "sf_spread.png", dpi=150)

    fig, axes = plt.subplots(1, len(accs), figsize=(6 * len(accs), 3.8), squeeze=False)
    for ax, (m, acc) in zip(axes[0], accs.items()):
        per = acc.median_intraday()
        x = acc.bins[:-1] / 3600 + (9.5 if m == "iex" else 0)
        ax.bar(x, per, width=300 / 3600, align="edge", color=col[m])
        ax.set_xlabel("hour (ET)" if m == "iex" else "hour (UTC)"); ax.set_ylabel("market orders per 5 min")
        ax.set_title(NAMES[m])
    fig.suptitle("Intraday activity (median across days)"); fig.tight_layout(); fig.savefig(figs / "sf_intraday.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = np.linspace(0, 10, 200)
    for m, acc in accs.items():
        dn = np.concatenate(acc.dur_norm) if acc.dur_norm else np.array([])
        if len(dn):
            dn = np.sort(dn)
            surv = 1 - np.arange(len(dn)) / len(dn)
            step = max(1, len(dn) // 5000)
            ax.plot(dn[::step], surv[::step], color=col[m], lw=1.6, label=NAMES[m])
    ax.plot(xs, np.exp(-xs), "k--", lw=1, label="Poisson (exponential)")
    ax.set_yscale("log"); ax.set_xlim(0, 10); ax.set_ylim(1e-5, 1)
    ax.set_xlabel("waiting time / local mean"); ax.set_ylabel("P(wait > x)")
    ax.legend(); ax.set_title("Waiting times between market orders"); fig.tight_layout()
    fig.savefig(figs / "sf_interevent.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m, acc in accs.items():
        ax.plot(FANO_WINDOWS, [acc.fano[w][0] / max(1, acc.fano[w][1]) for w in FANO_WINDOWS],
                "o-", color=col[m], label=NAMES[m])
    ax.axhline(1, color="k", ls="--", lw=1, label="Poisson")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("window (s)"); ax.set_ylabel("Fano factor")
    ax.legend(); ax.set_title("Clustering of market orders"); fig.tight_layout(); fig.savefig(figs / "sf_fano.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    lags = np.arange(1, SIGN_LAGS + 1)
    for m, acc in accs.items():
        s = acc.sign_acf[1:] / max(1, acc.sign_w)
        pos = s > 0
        ax.plot(lags[pos], s[pos], "o", ms=3, color=col[m], label=NAMES[m])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("lag (orders)"); ax.set_ylabel("autocorrelation")
    ax.legend(); ax.set_title("Order-flow sign autocorrelation"); fig.tight_layout(); fig.savefig(figs / "sf_sign_acf.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m, acc in accs.items():
        axes[0].plot(range(1, 11), (acc.r1_acf / max(1, acc.r1_w))[1:], "o-", color=col[m], label=NAMES[m])
        axes[1].plot(range(1, 31), (acc.absr_acf / max(1, acc.absr_w))[1:], "o-", ms=3, color=col[m], label=NAMES[m])
    for ax in axes:
        ax.axhline(0, color="grey", lw=0.8); ax.legend()
    axes[0].set_xlabel("lag (seconds)"); axes[0].set_title("ACF of 1-second mid returns")
    axes[1].set_xlabel("lag (minutes)"); axes[1].set_title("ACF of |1-minute returns|")
    fig.tight_layout(); fig.savefig(figs / "sf_returns.png", dpi=150)
    print(f"\nFigures in {figs}; tables in {eda}")


if __name__ == "__main__":
    main()
