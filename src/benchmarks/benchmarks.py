r"""
benchmarks.py  -  tracker tasks 5.1 (TWAP) and 5.2 (Almgren-Chriss), with the order-size calibration.

Everything runs in the replay environment of task 4.1 (execution_env.py), so the benchmarks face exactly
the same fills, depletion / resilience and permanent impact as the PPO agents will.

Days
    calibration days  = training days (all parameters below are estimated here only)
    evaluation days   = validation days; for BTC, while no validation days are on the PC, the last 30% of
                        the training days (the same split hawkes_signal.py used, so the Hawkes features on
                        those days are out of sample)

1. Calibration (calibration days)
   sigma     volatility of the mid, bps per sqrt(second), from non-overlapping 60 s returns
   gamma     permanent impact: 5-minute mid return (bps) regressed on net signed market volume in the
             same 5 minutes (Kyle's lambda). perm_impact_bps given to the environment = gamma x Q.
             (It adds the same cost to every schedule, so an error here moves cost levels, not rankings.)
   eps, eta  temporary impact for Almgren-Chriss: the cost of one immediate market order of a fraction f
             of Q, walking the recorded book at many instants, fitted as cost_bps(f) = eps + eta * f over
             f <= 0.2 (the child-order sizes TWAP and AC use; larger f are reported, not fitted).
2. Almgren-Chriss schedule. Remaining inventory x_j = sinh(u (1 - j/N)) / sinh(u), with urgency
   u = kappa * T (u -> 0 is TWAP). In the environment's units u corresponds to the risk penalty
   phi = 2 eta (cosh(u / N) - 1) per step on (inventory / Q)^2, i.e. AC is the optimal static schedule
   for the environment's reward with that phi (under AC's linear-impact model). Reported for u in
   --urgency (default 1, 2, 4).
3. Order-size calibration (calibration days). For each size_mult: TWAP, AC and an immediate dump.
   Shortfall = drift (the market moving while we trade) + execution cost (fills vs the mid at that
   moment). Reported: what is at stake (TWAP execution cost minus the permanent part perm/2, which no
   schedule can avoid), the noise in a paired strategy comparison (std of AC - TWAP per episode), and the
   minimum detectable difference (5% test, 80% power) with the number of evaluation episodes.
4. Benchmarks on the evaluation days at --size-mult (default 2): all non-overlapping 10-minute windows.
   The episode list is saved and reused for the PPO agents in Phase 7, so every strategy is compared on
   identical episodes (paired tests).

Run from the project folder (after build_env_data.py):
    python src\benchmarks\benchmarks.py --market binance
    python src\benchmarks\benchmarks.py --market iex
Outputs (results\benchmarks\):
    <market>_calibration.json         parameters, Q, perm_impact_bps, urgency -> phi
    <market>_size_calibration.csv     step 3
    <market>_eval_episodes.csv        the fixed evaluation episodes (day, start)
    <market>_benchmark_episodes.csv   per strategy and episode: shortfall, drift, execution cost
    <market>_benchmark_summary.csv    step 4
    results\figures\bench_<market>.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "env"))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv  # noqa: E402

ROOT = ev.ROOT
FRACTIONS = np.array([1 / 60, 0.05, 0.1, 0.2, 0.35, 0.5])


# ------------------------------------------------------------------ data helpers ----
def env_folder(market):
    return ROOT / "data" / "processed" / "env" / market


def split_days(cfg, market, fit_share):
    have = {p.stem for p in env_folder(market).glob("*.npz")}
    tr = ev.days(cfg, market, ("train",))
    va = [d for d in ev.days(cfg, market, ("validation",)) if d in have]
    if va:
        return [d for d in tr if d in have], va, "validation days"
    cut = min(len(tr) - 1, max(1, int(round(len(tr) * fit_share))))
    return ([d for d in tr[:cut] if d in have], [d for d in tr[cut:] if d in have],
            f"pseudo-validation (last {100 - round(100 * fit_share)}% of training days; no validation days yet)")


def mid_of(d):
    return 0.5 * (d["bid_px"][:, 0] + d["ask_px"][:, 0])


def good_of(d):
    b, a = d["bid_px"][:, 0], d["ask_px"][:, 0]
    return (d["fresh"] == 1) & np.isfinite(b) & np.isfinite(a) & (a > b)


# ------------------------------------------------------------------ 1. calibration ----
def volatility(data, lag=60):
    r = []
    for d in data.values():
        m, g, t = mid_of(d), good_of(d), d["t_sec"]
        i = np.arange(0, len(m) - lag, lag)
        ok = g[i] & g[i + lag] & (np.abs(t[i + lag] - t[i] - lag) < 1e-6)
        r.append(np.log(m[i + lag][ok] / m[i][ok]) * 1e4)
    r = np.concatenate(r)
    return float(r.std() / np.sqrt(lag)), len(r)


def ols(x, y):
    X = np.column_stack([np.ones_like(x), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    cov = np.linalg.inv(X.T @ X) * (e @ e) / max(1, len(y) - 2)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, np.sqrt(np.diag(cov)), r2


def permanent_impact(cfg, market, data, window=300):
    """Kyle's lambda: bps of mid move per unit of net signed market volume over `window` seconds."""
    X, Y = [], []
    for day, d in data.items():
        e = ev.events(cfg, market, day)
        t = e["t_sec"].to_numpy(float)
        cum = np.r_[0.0, np.cumsum(e["side"].to_numpy(float) * e["size"].to_numpy(float))]
        m, g, tg = mid_of(d), good_of(d), d["t_sec"]
        i = np.arange(0, len(tg) - window, window)
        ok = g[i] & g[i + window] & (np.abs(tg[i + window] - tg[i] - window) < 1e-6)
        a, b = np.searchsorted(t, tg[i], "left"), np.searchsorted(t, tg[i + window], "left")
        X.append((cum[b] - cum[a])[ok])
        Y.append(np.log(m[i + window][ok] / m[i][ok]) * 1e4)
    x, y = np.concatenate(X), np.concatenate(Y)
    b, se, r2 = ols(x, y)
    return {"gamma_bps_per_unit": float(b[1]), "gamma_se": float(se[1]), "gamma_t": float(b[1] / se[1]),
            "r2": float(r2), "n_windows": int(len(y)), "window_sec": window}


def walk_cost(px, sz, mid, q, exhaust_bps):
    """Cost (bps of mid) of one sell market order of size q at each instant, fresh book (no depletion)."""
    prev = np.cumsum(sz, axis=1) - sz
    fill = np.clip(q - prev, 0.0, sz)
    pxz = np.where(np.isfinite(px), px, 0.0)
    cash = (fill * pxz).sum(axis=1)
    left = q - fill.sum(axis=1)
    worst = np.where(np.isfinite(px), px, np.nan)
    worst = worst[np.arange(len(px)), np.maximum(0, np.isfinite(px).sum(axis=1) - 1)]
    cash = cash + np.maximum(left, 0.0) * worst * (1 - exhaust_bps / 1e4)
    return (mid - cash / q) / mid * 1e4


def temporary_impact(env, every=60):
    rows = []
    for day in env.days:
        d = env.data[day]
        idx = env._starts[day][::every]
        if len(idx) == 0:
            continue
        px, sz, m = d["bid_px"][idx], d["bid_sz"][idx].astype(float), mid_of(d)[idx]
        rows.append(np.column_stack([walk_cost(px, sz, m, f * env.Q, env.exhaust_bps) for f in FRACTIONS]))
    c = np.vstack(rows)
    mean = c.mean(axis=0)
    fit = FRACTIONS <= 0.2 + 1e-9                  # child-order sizes TWAP / AC actually use
    b, _, r2 = ols(FRACTIONS[fit], mean[fit])
    return {"eps_bps": float(b[0]), "eta_bps": float(b[1]), "fit_r2": float(r2), "n_instants": int(len(c)),
            "cost_by_fraction": {f"{f:.4f}": float(v) for f, v in zip(FRACTIONS, mean)}}


# ------------------------------------------------------------------ 2. schedules ----
def ac_path(n_steps, u):
    """Remaining inventory (fraction of Q) after 0..N trades."""
    j = np.arange(n_steps + 1)
    if u <= 1e-9:
        return 1 - j / n_steps
    return np.sinh(u * (1 - j / n_steps)) / np.sinh(u)


def phi_for(u, n_steps, eta):
    return float(2 * max(eta, 1e-9) * (np.cosh(u / n_steps) - 1))


def strategies(n_steps, urgencies):
    s = {"TWAP": ac_path(n_steps, 0.0)}
    for u in urgencies:
        s[f"AC u={u:g}"] = ac_path(n_steps, u)
    s["dump"] = np.r_[1.0, np.zeros(n_steps)]
    return s


# ------------------------------------------------------------------ episodes ----
def episode_set(env, spacing):
    out = []
    for day in env.days:
        s = env._starts[day]
        nxt, j = -1, 0
        while True:
            j = np.searchsorted(s, nxt, "left")
            if j >= len(s):
                break
            out.append((day, int(s[j])))
            nxt = s[j] + spacing
    return out


def run_episode(env, path, day, start):
    env.reset(options={"day": day, "start": start})
    done = False
    while not done:
        k = env.k
        xk = path[k]
        a = (xk - path[k + 1]) / xk if xk > 1e-12 else 1.0
        _, _, done, _, info = env.step([a])
    m = mid_of(env.d)
    drift = sum(q / env.Q * (env.arrival_mid - m[env.i0 + k * env.decision]) / env.arrival_mid * 1e4
                for k, q, _ in env.fills)
    if env.side != "sell":
        drift = -drift
    s = info["shortfall_bps"]
    return {"shortfall_bps": s, "drift_bps": drift, "execution_bps": s - drift,
            "beyond_depth_share": info["beyond_depth_share"]}


def run_all(env, strats, episodes):
    rows = []
    for name, path in strats.items():
        for day, start in episodes:
            rows.append({"strategy": name, "day": day, "start": start, **run_episode(env, path, day, start)})
    return pd.DataFrame(rows)


def paired(df, a, b="TWAP"):
    x = df[df.strategy == a].set_index(["day", "start"])["shortfall_bps"]
    y = df[df.strategy == b].set_index(["day", "start"])["shortfall_bps"]
    dlt = (x - y).dropna()
    sd = dlt.std(ddof=1)
    return float(dlt.mean()), float(sd), float(dlt.mean() / (sd / np.sqrt(len(dlt)))) if sd > 0 else np.nan, len(dlt)


def summarise(df, strats_order, phi_ref, paths):
    rows = []
    for s in strats_order:
        x = df[df.strategy == s]
        pen = phi_ref * float((paths[s][1:] ** 2).sum())
        dm, dsd, dt, n = paired(df, s) if s != "TWAP" else (0.0, 0.0, np.nan, len(x))
        rows.append({"strategy": s, "episodes": len(x), "shortfall_mean": x.shortfall_bps.mean(),
                     "shortfall_std": x.shortfall_bps.std(), "shortfall_se": x.shortfall_bps.std() / np.sqrt(len(x)),
                     "execution_mean": x.execution_bps.mean(), "drift_mean": x.drift_bps.mean(),
                     "drift_std": x.drift_bps.std(), "beyond_depth_pct": 100 * x.beyond_depth_share.mean(),
                     "diff_vs_TWAP": dm, "diff_t": dt, "risk_penalty_at_phi_ref": pen,
                     "objective_at_phi_ref": x.shortfall_bps.mean() + pen})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="TWAP / Almgren-Chriss benchmarks and order-size calibration (tasks 5.1, 5.2)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--size-mult", type=float, default=2.0, help="order size for the benchmarks (x median depth)")
    ap.add_argument("--sizes", type=float, nargs="*", default=[0.5, 1, 2, 5, 10], help="sizes for the calibration")
    ap.add_argument("--urgency", type=float, nargs="*", default=[1, 2, 4], help="Almgren-Chriss urgency u = kappa*T")
    ap.add_argument("--urgency-ref", type=float, default=2.0, help="urgency whose phi is reported as the reference")
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--decision", type=int, default=10)
    ap.add_argument("--fit-share", type=float, default=0.7, help="BTC without validation days: share used for calibration")
    ap.add_argument("--max-calib-episodes", type=int, default=1500)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    t0 = time.time()
    out, figs = ROOT / "results" / "benchmarks", ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    calib, evald, label = split_days(cfg, a.market, a.fit_share)
    if not calib or not evald:
        sys.exit("not enough days with environment files - run build_env_data.py first")
    print(f"{a.market}: calibration on {len(calib)} days ({calib[0]}..{calib[-1]}), "
          f"evaluation on {len(evald)} days ({evald[0]}..{evald[-1]}) = {label}")

    # one environment per day set; order size and impact are changed in place (no reloading)
    kw = dict(use_hawkes=True, horizon=a.horizon, decision=a.decision)   # Hawkes features required -> same
    cenv = ExecutionEnv(a.market, calib, size_mult=1.0, **kw)          # valid episodes for both agents
    depth = cenv.Q                                                      # median displayed depth (size_mult 1)
    N = cenv.n_steps

    # ---------------- 1. calibration ----------------
    sigma, n_sig = volatility(cenv.data)
    perm = permanent_impact(cfg, a.market, cenv.data)
    # an insignificant or negative estimate is set to 0 (no permanent impact); it only shifts cost levels
    gamma = perm["gamma_bps_per_unit"] if (perm["gamma_t"] > 2 and perm["gamma_bps_per_unit"] > 0) else 0.0
    perm["gamma_used"] = gamma
    cenv.Q = a.size_mult * depth
    temp = temporary_impact(cenv)
    print(f"  calibration done ({time.time() - t0:,.0f}s)")
    phis = {f"{u:g}": phi_for(u, N, temp["eta_bps"]) for u in sorted(set(a.urgency + [a.urgency_ref]))}
    phi_ref = phis[f"{a.urgency_ref:g}"]

    # ---------------- 3. order-size calibration ----------------
    strats = strategies(N, a.urgency)
    cal_eps = episode_set(cenv, a.horizon)
    if len(cal_eps) > a.max_calib_episodes:
        keep = np.random.default_rng(0).choice(len(cal_eps), a.max_calib_episodes, replace=False)
        cal_eps = [cal_eps[i] for i in sorted(keep)]
    u_mid = sorted(a.urgency)[len(a.urgency) // 2]
    size_rows = []
    for m in a.sizes:
        cenv.Q = m * depth
        cenv.perm_bps = gamma * cenv.Q
        sub = {k: strats[k] for k in ("TWAP", f"AC u={u_mid:g}", "dump")}
        df = run_all(cenv, sub, cal_eps)
        tw = df[df.strategy == "TWAP"]
        dm, dsd, _, n = paired(df, f"AC u={u_mid:g}")
        dd, _, _, _ = paired(df, "dump")
        size_rows.append({"size_mult": m, "Q": cenv.Q, "perm_impact_bps": cenv.perm_bps, "episodes": n,
                          "TWAP_shortfall_mean": tw.shortfall_bps.mean(), "TWAP_shortfall_std": tw.shortfall_bps.std(),
                          "TWAP_execution_mean": tw.execution_bps.mean(), "TWAP_beyond_depth_pct": 100 * tw.beyond_depth_share.mean(),
                          "dump_minus_TWAP": dd, f"AC{u_mid:g}_minus_TWAP": dm, "paired_noise_std": dsd})
        print(f"  size x{m:g} done ({time.time() - t0:,.0f}s)")
    size = pd.DataFrame(size_rows)
    n_eval_guess = len(episode_set(cenv, a.horizon)) * len(evald) / max(1, len(calib))
    size["stake_bps"] = size["TWAP_execution_mean"] - size["perm_impact_bps"] / 2
    size["min_detectable_diff_bps"] = 2.8 * size["paired_noise_std"] / np.sqrt(max(1.0, n_eval_guess))
    size["stake_over_mdd"] = size["stake_bps"] / size["min_detectable_diff_bps"]

    # ---------------- 4. benchmarks on the evaluation days ----------------
    Q = a.size_mult * depth
    perm_bps = gamma * Q
    eenv = ExecutionEnv(a.market, evald, Q=Q, stats=cenv.stats, perm_impact_bps=perm_bps, **kw)
    eval_eps = episode_set(eenv, a.horizon)
    df = run_all(eenv, strats, eval_eps)
    summ = summarise(df, list(strats), phi_ref, strats)
    print(f"  evaluation done ({time.time() - t0:,.0f}s)")

    # ---------------- output ----------------
    calib_json = {
        "market": a.market, "calibration_days": calib, "evaluation_days": evald, "evaluation_label": label,
        "horizon_sec": a.horizon, "decision_sec": a.decision, "n_steps": N,
        "median_depth": depth, "size_mult": a.size_mult, "Q": Q, "perm_impact_bps": perm_bps,
        "sigma_bps_per_sqrt_sec": sigma, "sigma_bps_over_horizon": sigma * np.sqrt(a.horizon), "n_vol_returns": n_sig,
        "permanent_impact": perm, "temporary_impact": temp,
        "urgency_to_phi": phis, "urgency_ref": a.urgency_ref, "phi_ref": phi_ref,
        "feature_stats": cenv.stats,
    }
    with open(out / f"{a.market}_calibration.json", "w") as f:
        json.dump(calib_json, f, indent=2)
    size.to_csv(out / f"{a.market}_size_calibration.csv", index=False)
    pd.DataFrame(eval_eps, columns=["day", "start"]).to_csv(out / f"{a.market}_eval_episodes.csv", index=False)
    df.to_csv(out / f"{a.market}_benchmark_episodes.csv", index=False, float_format="%.6g")
    summ.to_csv(out / f"{a.market}_benchmark_summary.csv", index=False)

    unit = "shares" if a.market == "iex" else "BTC"
    print(f"\n================ calibration: {a.market} ================")
    print(f"median displayed depth (bid, 10 levels) {depth:,.4g} {unit}; order Q = {a.size_mult:g} x = {Q:,.4g} {unit}")
    print(f"volatility        {sigma:.3f} bps/sqrt(s)  = {sigma * np.sqrt(a.horizon):.2f} bps over {a.horizon} s")
    print(f"permanent impact  {perm['gamma_bps_per_unit']:.4g} bps per {unit} of net market volume "
          f"(t = {perm['gamma_t']:.1f}, R2 = {perm['r2']:.3f}, {perm['n_windows']} x 5-min windows)"
          f"  -> perm_impact_bps = {perm_bps:.3f} for Q" + ("" if gamma else " (not significant / negative -> set to 0)"))
    print(f"temporary impact  one market order of f x Q costs {temp['eps_bps']:.3f} + {temp['eta_bps']:.3f} f bps "
          f"(R2 {temp['fit_r2']:.3f}); by f: " + ", ".join(f"{float(k):.3g}: {v:.2f}" for k, v in temp["cost_by_fraction"].items()))
    print("AC urgency -> risk penalty phi per step: " + ", ".join(f"u={k}: {v:.4g}" for k, v in phis.items()))
    print(f"\n================ order-size calibration ({len(cal_eps)} episodes on calibration days) ================")
    print(size.round(4).to_string(index=False))
    print(f"\n================ benchmarks on {label}: {len(eval_eps)} episodes, size x{a.size_mult:g} ================")
    print(summ.round(4).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        tt = np.arange(N + 1) * a.decision / 60
        for name, p in strats.items():
            if name != "dump":
                ax[0].plot(tt, p, lw=2 if name == "TWAP" else 1.5, label=name)
        ax[0].set_xlabel("minutes"); ax[0].set_ylabel("inventory left (share of Q)")
        ax[0].set_title("Execution schedules"); ax[0].legend()
        ax[1].plot(size.size_mult, size.stake_bps, "o-", label="TWAP cost a schedule can change (at stake)")
        ax[1].plot(size.size_mult, size.min_detectable_diff_bps, "s--", label="min. detectable difference")
        ax[1].plot(size.size_mult, size.TWAP_shortfall_std, "^:", label="std of TWAP shortfall")
        ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("order size (x median depth)")
        ax[1].set_ylabel("bps"); ax[1].set_title("Order-size calibration"); ax[1].legend(fontsize=8)
        fig.suptitle("AAPL (IEX)" if a.market == "iex" else "BTCUSDT")
        fig.tight_layout(); fig.savefig(figs / f"bench_{a.market}.png", dpi=150)
    except ImportError:
        pass
    print(f"\nTotal time {time.time() - t0:,.0f}s. Files in {out}")


if __name__ == "__main__":
    main()
