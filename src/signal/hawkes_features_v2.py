r"""
hawkes_features_v2.py  -  tracker task 3.4: Hawkes feature set v2 (what only a Hawkes model can tell).

Adds columns to the 1-second signal files of hawkes_signal.py (data\processed\signal\<market>\<date>.csv.gz),
computed from the model saved by hawkes_signal.py (results\hawkes\<market>_signal_model.json, fitted on
training days only) and from orders STRICTLY BEFORE each second (no look-ahead):

  hk_eta_buy, hk_eta_sell     (1) endogenous share 1 - mu/lambda: cascade versus outside pressure
  hk_pend_buy, _sell, _net    (2) pending cascade: expected buy / sell orders still to be triggered by
                                  orders that already happened, (I - A)^-1 x(t)
  hk_fast_buy, hk_fast_sell   (3) burst age: share of the current excitation at 1-100 ms (new burst)
  hk_surp_buy, _sell, _net    (4) surprise: (orders observed - expected in the last 10 s) / sqrt(expected)
  hawkes_net_60, hk_tot_10, hk_tot_60
                              (5) expected net / total market orders over the next 10-60 s
  hk_net1_resid, hk_net10_resid
                              (6) Hawkes forecast minus what the standard features predict of it
                                  (least squares on training days only)
  hk_lam_tot, hk_activity     (7) total intensity, and relative to the baseline for this time of day
  hk_cross_buy, hk_cross_sell (8) share of each side's intensity triggered by the OTHER side
  hk_branch_local             (9) local branching ratio: c x spectral radius, with c re-estimated every
                                  5 minutes by maximum likelihood on the last 60 minutes (kernel shape fixed)
Non-Hawkes extras for the PPO+ control agent (same files):
  n_10, n_60                  number of market orders in the last 10 / 60 s
  rv_10, rv_60                realised volatility of 1-s mid returns over the last 10 / 60 s (bps)

Run from the project folder, after hawkes_signal.py (and before build_env_data.py):
    python src\signal\hawkes_features_v2.py --market binance
    python src\signal\hawkes_features_v2.py --market iex
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "hawkes"))
sys.path.insert(0, str(HERE))
import events as ev  # noqa: E402
import hawkes_mle as H  # noqa: E402
from hawkes_signal import HawkesModel  # noqa: E402

ROOT = ev.ROOT
W_SURPRISE = 10.0
LOCAL_WINDOW, LOCAL_EVERY, LOCAL_MIN = 3600.0, 300.0, 900.0
BASE = ["tfi_1", "tfi_10", "tfi_60", "ofi_1", "ofi_10", "ofi_60", "qimb", "ret_1", "ret_10", "spread_bps"]
V2_COLS = ["hk_eta_buy", "hk_eta_sell", "hk_pend_buy", "hk_pend_sell", "hk_pend_net", "hk_fast_buy", "hk_fast_sell",
           "hk_surp_buy", "hk_surp_sell", "hk_surp_net", "hawkes_net_60", "hk_tot_10", "hk_tot_60",
           "hk_net1_resid", "hk_net10_resid", "hk_lam_tot", "hk_activity", "hk_cross_buy", "hk_cross_sell",
           "hk_branch_local"]
PLUS_COLS = ["n_10", "n_60", "rv_10", "rv_60"]


def states_at(t, dim, betas, times):
    """Excitation states S[:, j*K+k] just before each of `times` (orders strictly before)."""
    K = len(betas)
    S = np.zeros((len(times), 2 * K))
    idx = np.searchsorted(t, times, side="left") - 1
    ok = idx >= 0
    ii = np.maximum(idx, 0)
    for j in (0, 1):
        m = (dim == j).astype(float)
        for k, b in enumerate(betas):
            s_after = H.excitation(t, m, b) + b * m
            S[:, j * K + k] = np.where(ok, s_after[ii] * np.exp(-b * (times - t[ii])), 0.0)
    return S


def compensator_states(t, dim, betas, times):
    """Integral of each kernel state from the start of the day to `times`: N_j(<t) - S_jk(t)/beta_k."""
    K = len(betas)
    S = states_at(t, dim, betas, times)
    C = np.zeros_like(S)
    for j in (0, 1):
        tj = t[dim == j]
        n = np.searchsorted(tj, times, side="left").astype(float)
        for k, b in enumerate(betas):
            C[:, j * K + k] = n - S[:, j * K + k] / b
    return S, C


def local_branching(t, dim, model, grid, rho):
    """c(t) x rho: excitation scaled by c, baselines (one per side) re-fitted on the last hour."""
    betas, K = model.betas, model.K
    a = [model.alpha[i].reshape(-1) for i in (0, 1)]
    S_ev = states_at(t, dim, betas, t)                         # states just before each order
    e_ev = [S_ev @ a[i] for i in (0, 1)]                       # excitation part of lambda at each order
    out = np.full(len(grid), np.nan)
    refresh = np.arange(grid[0], grid[-1] + LOCAL_EVERY, LOCAL_EVERY)
    start = t[0] if len(t) else grid[0]
    vals = []
    los = np.maximum(refresh - LOCAL_WINDOW, start)
    _, C_all = compensator_states(t, dim, betas, np.r_[los, refresh])   # one pass for all windows
    C_lo, C_hi = C_all[:len(refresh)], C_all[len(refresh):]
    for q, r in enumerate(refresh):
        lo = los[q]
        if r - lo < LOCAL_MIN:
            vals.append(np.nan)
            continue
        sel = (t >= lo) & (t < r)
        I = [float((C_hi[q] - C_lo[q]) @ a[i]) for i in (0, 1)]   # integrated excitation over the window
        L = r - lo
        ev_i = [e_ev[i][sel & (dim == i)] for i in (0, 1)]
        n_i = [len(x) for x in ev_i]
        if min(n_i) < 20:
            vals.append(np.nan)
            continue

        def nll(th):
            mb, ms, c = th
            ll = 0.0
            for mu, e, Ii in ((mb, ev_i[0], I[0]), (ms, ev_i[1], I[1])):
                ll += np.sum(np.log(mu + c * e + 1e-300)) - mu * L - c * Ii
            return -ll

        x0 = [max(n_i[0] / L * 0.4, 1e-4), max(n_i[1] / L * 0.4, 1e-4), 1.0]
        r_ = minimize(nll, x0, method="L-BFGS-B", bounds=[(1e-8, None), (1e-8, None), (0.0, 1.0 / max(rho, 1e-6))])
        vals.append(r_.x[2] * rho if r_.success else np.nan)
    vals = np.array(vals)
    idx = np.searchsorted(refresh, grid, side="right") - 1      # value last computed at or before each second
    out = vals[np.clip(idx, 0, len(vals) - 1)]
    return np.where(np.isfinite(out), out, rho)


def day_v2(cfg, market, day, model, f):
    lo, hi = ev.session(market)
    e = ev.events(cfg, market, day)
    t, s = e["t_sec"].to_numpy(float), e["side"].to_numpy()
    keep = (t >= lo) & (t < hi)
    o = np.argsort(t[keep], kind="mergesort")
    t, sgn = t[keep][o], s[keep][o]
    dim = np.where(sgn == 1, 0, 1)
    grid = f["t_sec"].to_numpy(float)
    betas, K = model.betas, model.K
    a0, a1 = model.alpha[0].reshape(-1), model.alpha[1].reshape(-1)
    A = model.alpha.sum(axis=2)
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    blk = np.clip(((grid - model.lo) // model.block).astype(int), 0, model.mu.shape[1] - 1)
    mu_b, mu_s = model.mu[0, blk], model.mu[1, blk]

    S, C = compensator_states(t, dim, betas, grid)
    S0, C0 = compensator_states(t, dim, betas, grid - W_SURPRISE)
    exc_b, exc_s = S @ a0, S @ a1
    lam_b, lam_s = mu_b + exc_b, mu_s + exc_s
    out = {}
    out["hk_eta_buy"] = exc_b / np.maximum(lam_b, 1e-12)
    out["hk_eta_sell"] = exc_s / np.maximum(lam_s, 1e-12)
    inv_beta = np.tile(1.0 / betas, 2)
    x = np.c_[S @ (a0 * inv_beta), S @ (a1 * inv_beta)]           # direct children still to come
    pend = x @ np.linalg.inv(np.eye(2) - A).T                     # including descendants
    out["hk_pend_buy"], out["hk_pend_sell"] = pend[:, 0], pend[:, 1]
    out["hk_pend_net"] = pend[:, 0] - pend[:, 1]
    fast = np.zeros(2 * K, bool)
    for j in (0, 1):
        fast[j * K: j * K + 3] = True                              # 1 ms, 10 ms, 100 ms
    for nm, a_, exc in (("buy", a0, exc_b), ("sell", a1, exc_s)):
        num = S[:, fast] @ a_[fast]
        out[f"hk_fast_{nm}"] = np.where(exc > 1e-9, num / np.maximum(exc, 1e-12), 0.0)
    for i, (nm, a_, mu) in enumerate((("buy", a0, mu_b), ("sell", a1, mu_s))):
        ti = t[dim == i]
        n = np.searchsorted(ti, grid, "left") - np.searchsorted(ti, grid - W_SURPRISE, "left")
        lam_int = mu * W_SURPRISE + (C - C0) @ a_
        out[f"hk_surp_{nm}"] = (n - lam_int) / np.sqrt(np.maximum(lam_int, 1e-6))
    out["hk_surp_net"] = out["hk_surp_buy"] - out["hk_surp_sell"]
    for h, kinds in ((10, ("tot",)), (60, ("net", "tot"))):
        net, tot = np.zeros(len(grid)), np.zeros(len(grid))
        for b in np.unique(blk):
            sel = blk == b
            Ys, y1 = model.expected_count_map(h, b)
            y = S[sel] @ Ys.T + y1
            net[sel] = (model.mu[0, b] - model.mu[1, b]) * h + y @ (a0 - a1)
            tot[sel] = (model.mu[0, b] + model.mu[1, b]) * h + y @ (a0 + a1)
        if "net" in kinds:
            out[f"hawkes_net_{h}"] = net
        out[f"hk_tot_{h}"] = tot
    out["hk_lam_tot"] = lam_b + lam_s
    out["hk_activity"] = (lam_b + lam_s) / np.maximum(mu_b + mu_s, 1e-12)
    for i, (nm, a_, lam) in enumerate((("buy", a0, lam_b), ("sell", a1, lam_s))):
        other = slice(K, 2 * K) if i == 0 else slice(0, K)
        out[f"hk_cross_{nm}"] = (S[:, other] @ a_[other]) / np.maximum(lam, 1e-12)
    out["hk_branch_local"] = local_branching(t, dim, model, grid, rho)
    # non-Hawkes extras for PPO+
    for w in (10, 60):
        out[f"n_{w}"] = np.searchsorted(t, grid, "left") - np.searchsorted(t, grid - w, "left")
    if "mid" in f:
        r1 = np.log(f["mid"].to_numpy(float)).astype(float)
        r1 = np.r_[np.nan, np.diff(r1)] * 1e4
        sq = pd.Series(r1 ** 2)
        for w in (10, 60):
            out[f"rv_{w}"] = np.sqrt(sq.rolling(w, min_periods=2).sum()).bfill().to_numpy()
    else:
        for w in (10, 60):
            out[f"rv_{w}"] = np.full(len(grid), np.nan)
    for k, v in out.items():
        f[k] = v
    return f


def main():
    ap = argparse.ArgumentParser(description="Hawkes feature set v2 (task 3.4)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--sets", nargs="*", default=["train", "validation", "test"])
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    t0 = time.time()
    mp = ROOT / "results" / "hawkes" / f"{a.market}_signal_model.json"
    if not mp.exists():
        sys.exit(f"{mp} missing - rerun hawkes_signal.py (the updated version saves the model it uses)")
    model = HawkesModel.from_json(mp, a.market)
    sig_dir = ROOT / "data" / "processed" / "signal" / a.market
    days = [d for d in ev.days(cfg, a.market, tuple(a.sets)) if (sig_dir / f"{d}.csv.gz").exists()]
    train = set(ev.days(cfg, a.market, ("train",)))
    print(f"{a.market}: {len(days)} days; model {mp.name}  [numba {'on' if H.HAVE_NUMBA else 'off'}]")
    frames = {}
    for d in days:
        f = pd.read_csv(sig_dir / f"{d}.csv.gz")
        frames[d] = day_v2(cfg, a.market, d, model, f)
        print(f"  {d}: v2 features done   [{time.time() - t0:,.0f}s]")
    # (6) residualised Hawkes forecast: regression on the standard features, training days only
    fit = pd.concat([frames[d] for d in days if d in train and "mid" in frames[d]])
    coefs = {}
    for src, dst in (("hawkes_net_1", "hk_net1_resid"), ("hawkes_net_10", "hk_net10_resid")):
        X = [c for c in BASE if c in fit]
        A_ = fit[X + [src]].dropna()
        mu_, sd_ = A_[X].mean(), A_[X].std().replace(0, 1)
        Xa = np.c_[np.ones(len(A_)), ((A_[X] - mu_) / sd_).to_numpy()]
        beta = np.linalg.lstsq(Xa, A_[src].to_numpy(), rcond=None)[0]
        coefs[dst] = {"features": X, "mean": mu_.tolist(), "sd": sd_.tolist(), "beta": beta.tolist()}
        for d in days:
            f = frames[d]
            if all(c in f for c in X):
                Xb = np.c_[np.ones(len(f)), ((f[X] - mu_) / sd_).to_numpy()]
                f[dst] = f[src].to_numpy() - Xb @ beta
            else:
                f[dst] = np.nan
    with open(ROOT / "results" / "signal" / f"{a.market}_v2_resid_coefs.json", "w") as fo:
        json.dump(coefs, fo, indent=2)
    for d in days:
        frames[d].to_csv(sig_dir / f"{d}.csv.gz", index=False, compression="gzip", float_format="%.10g")
    desc = pd.concat([frames[d] for d in days if d in train])[V2_COLS + PLUS_COLS].describe().T
    pd.set_option("display.width", 200)
    print("\nv2 features on training days:")
    print(desc[["mean", "std", "min", "50%", "max"]].round(4).to_string())
    print(f"\nDone in {time.time() - t0:,.0f}s. Columns added to {sig_dir}. Next: hawkes_gate_v2.py, then build_env_data.py")


if __name__ == "__main__":
    main()
