r"""
adaptive_ac.py  -  step 2 of the risk work: what is a better VOLATILITY forecast worth in execution, with no
reinforcement learning (so no learning cost and nothing to tune)?

Almgren-Chriss with risk aversion lambda sells the remaining inventory x over the remaining n steps of tau s along
    x_{k+1} / x_k = sinh(kappa tau (n - 1)) / sinh(kappa tau n),   cosh(kappa tau) = 1 + lambda sigma^2 tau / (2 eta)
(eta: temporary impact of benchmarks.py; this is the 'AC risk-matched' benchmark of evaluate.py when sigma is
constant). The ADAPTIVE schedule re-solves this at every decision with the CURRENT volatility forecast for the
remaining time (certainty equivalent): it sells faster when the forecast says that holding inventory is risky.
The forecast for the remaining time R = n tau is the risk_horizons.py forecast of horizon 300 s if R >= 300 s,
60 s if R >= 60 s, else 10 s. No parameter is fitted here; every forecast is put on the calibration's volatility
level using its training-day mean, so the variants differ only in WHEN they expect high volatility.

Strategies (same episodes, market orders, the environment of every RL run)
    TWAP; AC constant (sigma from the calibration = 'AC risk-matched');
    AC adaptive with the forecast: base (standard features + trade counts + realised volatility),
    hawkes (base + Hawkes features), hshuf (Hawkes inputs shuffled in time: placebo),
    oracle (the realised future variance: look-ahead, an upper bound on the value of volatility information).
Reported for each lambda: objective = shortfall + lambda x realised inventory-P&L variance (what the schedule
minimises), shortfall, risk term, CVaR 95% of the shortfall and of the objective; paired comparisons with
bootstrap intervals (episodes and days) and the number of days with the same sign; the same comparisons in the
most volatile fifth of the episodes (by the base forecast at the start, i.e. known in advance).

Run from the project folder (after risk_horizons.py):
    python src\eval\adaptive_ac.py --market binance                       (validation days)
    python src\eval\adaptive_ac.py --market binance --lambdas 0.005 0.02 0.05
Output: results\tables\adaptive_ac_<market>_<split>_{summary,comparisons,episodes}.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "benchmarks", "eval"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv  # noqa: E402
import benchmarks as B  # noqa: E402
from evaluate import run_batched, schedule_policy, compare, cvar  # noqa: E402

ROOT = ev.ROOT
BATCH = 64
SOURCES = ("base", "hawkes", "hshuf", "oracle")
LABEL = {"base": "AC adaptive: standard forecast", "hawkes": "AC adaptive: Hawkes forecast",
         "hshuf": "AC adaptive: shuffled Hawkes", "oracle": "AC adaptive: oracle (look-ahead)"}


def horizon_for(remaining_sec):
    return 300 if remaining_sec >= 300 else (60 if remaining_sec >= 60 else 10)


def adaptive_policy(src, lam, eta, sigma2, scale):
    """Fractions of the remaining inventory: Almgren-Chriss re-solved each step with the current forecast."""
    def act(obs, envs):
        out = np.ones(len(envs))
        for j, e in enumerate(envs):
            n = e.n_steps - e.k
            if n <= 1:
                continue
            tau = float(e.decision)
            h = horizon_for(n * tau)
            i = e.i0 + e.k * e.decision
            if src == "const":
                v = sigma2
            else:
                col = f"rvo_{h}" if src == "oracle" else f"rvf_{src}_{h}"
                v = float(e.d[col][i]) * scale[src][h]
                if not np.isfinite(v) or v < 0:
                    v = sigma2
            kt = float(np.arccosh(1.0 + lam * v * tau / (2.0 * eta)))
            out[j] = 1.0 - (np.sinh(kt * (n - 1)) / np.sinh(kt * n) if kt > 1e-9 else (n - 1) / n)
        return out
    return act


def boot_cvar_diff(a, b, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = np.array([cvar(a[k]) - cvar(b[k]) for k in idx])
    return float(cvar(a) - cvar(b)), np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser(description="Volatility-adaptive Almgren-Chriss (step 2 of the risk work)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="validation", choices=["validation", "test2", "test3", "test4"])
    ap.add_argument("--lambdas", type=float, nargs="*", default=[0.005, 0.02, 0.05])
    ap.add_argument("--size-mult", type=float, default=2.0)
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    with open(ROOT / "results" / "benchmarks" / f"{a.market}_calibration.json") as f:
        cal = json.load(f)
    with open(ROOT / "results" / "signal" / f"{a.market}_risk_horizons.json") as f:
        rh = json.load(f)
    if a.split == "validation":
        days = cal["evaluation_days"]
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / f"{a.market}_eval_episodes.csv")
                        .itertuples(index=False, name=None))
    else:
        days = ev.days(cfg, a.market, (a.split,), need_book=True)   # episodes written by evaluate.py --split <split>
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / f"{a.market}_{a.split}_episodes.csv")
                        .itertuples(index=False, name=None))
    folder = ROOT / "data" / "processed" / "env" / a.market
    data = {d: dict(np.load(folder / f"{d}.npz")) for d in days}
    if "rvf_hawkes_10" not in next(iter(data.values())):
        sys.exit("forecast columns missing - run src\\signal\\risk_horizons.py first")
    pi = cal["permanent_impact"]
    gamma = pi.get("gamma_used", pi["gamma_bps_per_unit"])
    Q = a.size_mult * cal["median_depth"]
    sigma2 = cal["sigma_bps_per_sqrt_sec"] ** 2
    eta = max(cal["temporary_impact"]["eta_bps"], 1e-9)
    stats = {k: tuple(v) for k, v in cal["feature_stats"].items()}
    tm = rh["train_mean"]
    scale = {s: {int(h): sigma2 / (tm[h]["realised"] if s == "oracle" else tm[h][s]) for h in tm} for s in SOURCES}
    n_steps = cal["horizon_sec"] // cal["decision_sec"]
    print(f"{a.market}: {len(episodes)} episodes on {len(days)} days ({a.split}); Q = {Q:.3f}; sigma "
          f"{np.sqrt(sigma2):.3f} bps/sqrt(s); eta {eta:.3f} bps; forecast level factors "
          + ", ".join(f"{s} {scale[s][60]:.2f}" for s in SOURCES))

    rows, summ, comps = [], [], []
    for lam in a.lambdas:
        envs = [ExecutionEnv(a.market, days, data=data, horizon=cal["horizon_sec"], decision=cal["decision_sec"], Q=Q,
                             perm_impact_bps=gamma * Q, phi=0.0, feature_horizon=10, stats=stats, risk_lambda=lam)
                for _ in range(BATCH)]
        u = n_steps * float(np.arccosh(1 + lam * sigma2 * cal["decision_sec"] / (2 * eta)))
        res = {}
        r, _ = run_batched(envs, episodes, schedule_policy(B.strategies(n_steps, [1])["TWAP"]))
        res["TWAP"] = r
        r, _ = run_batched(envs, episodes, schedule_policy(B.ac_path(n_steps, u)))
        res["AC constant"] = r
        r, _ = run_batched(envs, episodes, adaptive_policy("const", lam, eta, sigma2, scale))
        gap = float(np.max(np.abs(r.objective_bps.to_numpy() - res["AC constant"].objective_bps.to_numpy())))
        for s in SOURCES:
            r, _ = run_batched(envs, episodes, adaptive_policy(s, lam, eta, sigma2, scale))
            res[LABEL[s]] = r
        day = res["TWAP"]["day"].to_numpy()
        # most volatile fifth of the episodes, by the base forecast at the start (known in advance)
        start_v = np.array([data[d]["rvf_base_300"][int(st)] for d, st in episodes], float)
        hi = start_v >= np.nanpercentile(start_v, 80)
        print(f"\n================ lambda {lam:g} per bps^2 (matched Almgren-Chriss urgency u = {u:.2f}; the adaptive "
              f"schedule with a constant forecast reproduces it to {gap:.1e} bps) ================")
        tw = res["TWAP"]
        for name, r in res.items():
            r = r.assign(strategy=name, lam=lam)
            rows.append(r)
            summ.append({"lambda": lam, "strategy": name, "objective": r.objective_bps.mean(),
                         "shortfall": r.shortfall_bps.mean(), "shortfall_std": r.shortfall_bps.std(),
                         "risk_term": (r.objective_bps - r.shortfall_bps).mean(),
                         "CVaR95_shortfall": cvar(r.shortfall_bps), "CVaR95_objective": cvar(r.objective_bps),
                         "obj_vs_TWAP": (r.objective_bps - tw.objective_bps).mean(),
                         "objective_top20%_vol": r.objective_bps[hi].mean()})
        S = pd.DataFrame([x for x in summ if x["lambda"] == lam]).drop(columns="lambda")
        pd.set_option("display.width", 220)
        print(S.round(4).to_string(index=False))
        pairs = [(LABEL["base"], "AC constant", "value of a standard volatility forecast"),
                 (LABEL["hawkes"], LABEL["base"], "value ADDED by Hawkes (the research question)"),
                 (LABEL["hawkes"], LABEL["hshuf"], "Hawkes against its placebo"),
                 (LABEL["oracle"], "AC constant", "upper bound: perfect volatility information"),
                 ("AC constant", "TWAP", "risk-matched schedule against TWAP")]
        print("comparisons on the objective (same episodes; negative = first cheaper):")
        for x, y, what in pairs:
            c = compare(res[x].objective_bps.to_numpy(), res[y].objective_bps.to_numpy(), day)
            dd = pd.Series(res[x].objective_bps.to_numpy() - res[y].objective_bps.to_numpy()).groupby(day).mean()
            same = int((np.sign(dd) == np.sign(c["diff"])).sum())
            ch = compare(res[x].objective_bps.to_numpy()[hi], res[y].objective_bps.to_numpy()[hi], day[hi])
            cv, cvi = boot_cvar_diff(res[x].shortfall_bps.to_numpy(), res[y].shortfall_bps.to_numpy())
            comps.append(dict(lam=lam, first=x, second=y, meaning=what, **c, days=len(dd), days_same_sign=same,
                              top20_diff=ch["diff"], top20_t=ch["t"], top20_ci_lo=ch["ci_lo"], top20_ci_hi=ch["ci_hi"],
                              cvar_shortfall_diff=cv, cvar_ci_lo=cvi[0], cvar_ci_hi=cvi[1]))
            print(f"  {x} minus {y} [{what}]: {c['diff']:+.4f} (t {c['t']:.2f}, 95% CI [{c['ci_lo']:+.4f}, "
                  f"{c['ci_hi']:+.4f}], days [{c['ci_day_lo']:+.4f}, {c['ci_day_hi']:+.4f}], same sign on {same} of "
                  f"{len(dd)} days); most volatile fifth {ch['diff']:+.4f} (t {ch['t']:.2f}); CVaR95 of the shortfall "
                  f"{cv:+.3f} [{cvi[0]:+.3f}, {cvi[1]:+.3f}]")
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"adaptive_ac_{a.market}_{a.split}"
    pd.DataFrame(summ).to_csv(out / f"{stem}_summary.csv", index=False)
    pd.DataFrame(comps).to_csv(out / f"{stem}_comparisons.csv", index=False)
    pd.concat(rows).to_csv(out / f"{stem}_episodes.csv", index=False, float_format="%.6g")
    print(f"\nFiles: {out / (stem + '_summary.csv')} (+ _comparisons, _episodes)")


if __name__ == "__main__":
    main()
