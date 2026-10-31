r"""
hawkes_rule.py  -  a transparent, rule-based use of the Hawkes signal for execution (no RL).

Question: does Hawkes information lower execution cost when it is used DIRECTLY, without a learning agent?
If a simple rule gains from it, the value is in the signal; if only RL gains, RL is needed to use it; if
neither gains, the signal is not worth money at this order size.

The rule (seller; buyer analogous): every decision, forecast the mid return over the next H seconds with a
linear model fitted on TRAINING days, then tilt the TWAP pace:
        m = clip(1 - kappa * z, 0, 4)          z = forecast / (its training-day standard deviation)
        sell  min(1, m / steps_left)  of the remaining inventory   (the same TWAP-relative scale as the agents)
A falling price forecast (z < 0) makes the rule sell faster now; a rising one makes it wait. kappa = 0 is TWAP.

Forecast feature sets (all with the same rule):
    base       the agents' standard features: spread, queue imbalance, OFI, TFI, return (look-back h)
    hawkes     base + the Hawkes features selected by the gate (results\signal\<market>_gate_v2_selected.json)
    plus       base + the same number of simple non-Hawkes features (PPO+ counterpart)
    shuffled   base + the Hawkes features shuffled in time within each day (fitted and used shuffled)
    hawkes_v1  base + the version-1 Hawkes features (hawkes_net_h, hawkes_imb)
kappa and H are chosen per feature set on TRAINING-day episodes only (grid search); the chosen rule is then
run once on the evaluation episodes. Deterministic: no seeds, so differences are not training noise.

Run from the project folder (after benchmarks.py; uses the same calibration, Q and evaluation episodes):
    python src\eval\hawkes_rule.py --market binance --decision 10
    python src\eval\hawkes_rule.py --market binance --decision 10 --size-mult 10
    python src\eval\hawkes_rule.py --market iex --decision 10
    python src\eval\hawkes_rule.py --market binance --decision 10 --split test      (Phase 7, once)
Outputs: results\tables\rule_<market>_x<size>_d<decision>_<split>_{tuning,summary,comparisons}.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "benchmarks", "eval", "agents"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv, feature_names  # noqa: E402
import benchmarks as B  # noqa: E402
import evaluate as E  # noqa: E402

ROOT = ev.ROOT
PLUS_POOL = ["ofi_60", "tfi_60", "rv_60", "n_60", "rv_10", "n_10"]
BATCH = 64


def load_cal(market):
    with open(ROOT / "results" / "benchmarks" / f"{market}_calibration.json") as f:
        c = json.load(f)
    pi = c["permanent_impact"]
    gamma = pi.get("gamma_used", pi["gamma_bps_per_unit"] if pi["gamma_t"] > 2 and pi["gamma_bps_per_unit"] > 0 else 0.0)
    return c, gamma


def load_days(market, days):
    folder = ROOT / "data" / "processed" / "env" / market
    return {d: dict(np.load(folder / f"{d}.npz")) for d in days if (folder / f"{d}.npz").exists()}


def shuffled_copy(data, cols):
    """The same per-day permutation as ExecutionEnv(shuffle_features=...)."""
    out = {}
    for d, arrs in data.items():
        arrs = dict(arrs)
        perm = np.random.default_rng(int(d.replace("-", ""))).permutation(len(arrs["t_sec"]))
        for c in cols:
            arrs[c] = arrs[c][perm]
        out[d] = arrs
    return out


def design(arrs, cols, stats):
    """Clipped, standardised feature matrix (missing -> 0, the training mean), as the agents see it."""
    X = np.empty((len(arrs["t_sec"]), len(cols)))
    for j, c in enumerate(cols):
        m, s, lo, hi = stats[c]
        x = np.clip(arrs[c].astype(float), lo, hi)
        X[:, j] = np.where(np.isfinite(x), (x - m) / s, 0.0)
    return X


def mid(arrs):
    return 0.5 * (arrs["bid_px"][:, 0].astype(float) + arrs["ask_px"][:, 0].astype(float))


class Forecaster:
    """OLS forecast of the H-second mid return (bps) from a feature set, fitted on training days."""

    def __init__(self, train, cols, stats, H, step=1):
        Xs, ys = [], []
        for arrs in train.values():
            m = mid(arrs)
            n = len(m)
            idx = np.arange(0, n - H, step)
            y = (m[idx + H] / m[idx] - 1) * 1e4
            ok = np.isfinite(y) & (arrs["fresh"][idx] == 1) & (arrs["fresh"][idx + H] == 1)
            Xs.append(design(arrs, cols, stats)[idx[ok]])
            ys.append(y[ok])
        X, y = np.vstack(Xs), np.concatenate(ys)
        lo, hi = np.percentile(y, [0.5, 99.5])                 # robust to a few extreme seconds
        y = np.clip(y, lo, hi)
        Xa = np.c_[np.ones(len(X)), X]
        self.beta = np.linalg.lstsq(Xa, y, rcond=None)[0]
        f = Xa @ self.beta
        self.sd = float(f.std()) or 1.0
        self.r2_train = float(1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2))
        self.cols, self.stats, self.H = cols, stats, H
        self._cache = {}

    def z(self, env, i):
        key = env.day                                            # one forecaster is used with one kind of
        if key not in self._cache:                               # environment (shuffled or not): cache per day
            self._cache[key] = np.c_[np.ones(len(env.d["t_sec"])), design(env.d, self.cols, self.stats)] @ self.beta / self.sd
        return self._cache[key][i]


def rule_policy(fc, kappa):
    def act(obs, envs):
        out = np.empty(len(envs))
        for j, e in enumerate(envs):
            z = fc.z(e, e.i0 + e.k * e.decision) if kappa else 0.0
            m = float(np.clip(1.0 - kappa * z, 0.0, 4.0))          # seller: falling forecast -> sell faster
            out[j] = min(1.0, m / (e.n_steps - e.k))
        return out
    return act


def run(envs, episodes, act):
    r, _ = E.run_batched(envs, episodes, act)
    return r


def main():
    ap = argparse.ArgumentParser(description="Rule-based execution with and without Hawkes information")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--decision", type=int, default=10)
    ap.add_argument("--size-mult", type=float, default=2.0)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--horizons", type=int, nargs="*", default=[10, 30, 60])
    ap.add_argument("--kappas", type=float, nargs="*", default=[0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--tune-episodes", type=int, default=600, help="training-day episodes used to choose kappa, H")
    a = ap.parse_args()
    t0 = time.time()
    cfg = ev.load_config()
    c, gamma = load_cal(a.market)
    fh = 1 if a.decision <= 2 else 10
    base_cols = feature_names(fh)[0]
    sel_p = ROOT / "results" / "signal" / f"{a.market}_gate_v2_selected.json"
    sel = json.load(open(sel_p))["selected"] if sel_p.exists() else []
    sets = {"base": base_cols}
    if sel:
        sets["hawkes"] = base_cols + sel
        sets["plus"] = base_cols + PLUS_POOL[:len(sel)]
        sets["shuffled"] = base_cols + sel
    sets["hawkes_v1"] = base_cols + feature_names(fh)[1]
    all_cols = sorted(set(sum(sets.values(), [])))

    train = load_days(a.market, c["calibration_days"])
    if a.split == "validation":
        days = c["evaluation_days"]
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / f"{a.market}_eval_episodes.csv")
                        .itertuples(index=False, name=None))
    else:
        days = [d for d in ev.days(cfg, a.market, ("test",), need_book=True)]
        tp = ROOT / "results" / "benchmarks" / f"{a.market}_test_episodes.csv"
        if not tp.exists():
            sys.exit("run evaluate.py --split test first: it fixes the test episodes that every strategy uses")
        episodes = list(pd.read_csv(tp).itertuples(index=False, name=None))
    evald = load_days(a.market, days)
    if not evald:
        sys.exit(f"no environment files for the {a.split} days")
    Q = a.size_mult * c["median_depth"]
    kw = dict(horizon=c["horizon_sec"], decision=a.decision, Q=Q, perm_impact_bps=gamma * Q, phi=0.0,
              feature_horizon=fh, extra_features=[x for x in all_cols if x not in base_cols])
    stats = ExecutionEnv(a.market, list(train), data=train, **kw).stats
    kw["stats"] = stats
    sh_cols = sel

    def envs_for(data, shuffled):
        k2 = dict(kw, shuffle_features=sh_cols if shuffled else [])
        return [ExecutionEnv(a.market, list(data), data=data, **k2) for _ in range(BATCH)]

    tr_envs, tr_envs_sh = envs_for(train, False), envs_for(train, True) if sel else None
    ev_envs, ev_envs_sh = envs_for(evald, False), envs_for(evald, True) if sel else None
    if episodes is None:
        episodes = B.episode_set(ev_envs[0], c["horizon_sec"])
    tune_eps = B.episode_set(tr_envs[0], c["horizon_sec"])
    tune_eps = tune_eps[:: max(1, len(tune_eps) // a.tune_episodes)][: a.tune_episodes]
    train_sh = shuffled_copy(train, sh_cols) if sel else None
    print(f"{a.market}: rule-based execution, Q = {a.size_mult:g} x {c['median_depth']:.4g}, decision {a.decision} s "
          f"({fh}-s features); tuning on {len(tune_eps)} training-day episodes, evaluation on {len(episodes)} "
          f"{a.split} episodes; Hawkes features {sel if sel else 'none selected'}")

    # ---------------- tuning on training days ----------------
    twap_tr = run(tr_envs, tune_eps, E.schedule_policy(np.linspace(1, 0, c["horizon_sec"] // a.decision + 1)))
    tw_tr = twap_tr.shortfall_bps.to_numpy()
    tune_rows, chosen, fcs = [], {}, {}
    for name, cols in sets.items():
        best = (0.0, None, 0.0)                                   # (diff vs TWAP, H, kappa); kappa 0 = TWAP
        for H in a.horizons:
            fc = Forecaster(train_sh if name == "shuffled" else train, cols, stats, H)
            fcs[(name, H)] = fc
            envs = tr_envs_sh if name == "shuffled" else tr_envs
            for kp in a.kappas:
                r = run(envs, tune_eps, rule_policy(fc, kp))
                d = float(np.mean(r.shortfall_bps.to_numpy() - tw_tr))
                tune_rows.append({"set": name, "H": H, "kappa": kp, "train_R2_%": 100 * fc.r2_train,
                                  "train_diff_vs_TWAP": d})
                if d < best[0]:
                    best = (d, H, kp)
        chosen[name] = best
        print(f"  {name:10s} tuned ({time.time() - t0:,.0f}s): best H = {best[1]}, kappa = {best[2]}, "
              f"training-day diff vs TWAP {best[0]:+.4f} bps")
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"rule_{a.market}_x{a.size_mult:g}_d{a.decision}_{a.split}"
    pd.DataFrame(tune_rows).to_csv(out / f"{stem}_tuning.csv", index=False)

    # ---------------- evaluation ----------------
    n_steps = c["horizon_sec"] // a.decision
    res = {"TWAP": run(ev_envs, episodes, E.schedule_policy(np.linspace(1, 0, n_steps + 1)))}
    for name, (_, H, kp) in chosen.items():
        if H is None:                                             # no kappa beat TWAP on training days
            res[f"rule {name}"] = res["TWAP"].copy()
            continue
        envs = ev_envs_sh if name == "shuffled" else ev_envs
        res[f"rule {name}"] = run(envs, episodes, rule_policy(fcs[(name, H)], kp))
    dayv = res["TWAP"]["day"].to_numpy()
    tw = res["TWAP"].shortfall_bps.to_numpy()
    rows = []
    for k, r in res.items():
        x = r.shortfall_bps.to_numpy()
        row = {"strategy": k, "episodes": len(x), "mean": x.mean(), "std": x.std(ddof=1), "CVaR95": E.cvar(x),
               "drift_vs_TWAP": (r.drift_bps - res["TWAP"].drift_bps).mean(),
               "execution_vs_TWAP": (r.execution_bps - res["TWAP"].execution_bps).mean()}
        if k.startswith("rule "):
            nm = k[5:]
            row.update({"H": chosen[nm][1], "kappa": chosen[nm][2]})
            row.update({f"vs_TWAP_{q}": v for q, v in E.compare(x, tw, dayv).items()})
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / f"{stem}_summary.csv", index=False)
    pairs = [("hawkes", "base"), ("hawkes", "plus"), ("hawkes", "shuffled"), ("plus", "base"), ("hawkes_v1", "base")]
    comp = []
    for x, y in pairs:
        if f"rule {x}" in res and f"rule {y}" in res:
            cc = E.compare(res[f"rule {x}"].shortfall_bps.to_numpy(), res[f"rule {y}"].shortfall_bps.to_numpy(), dayv)
            comp.append({"comparison": f"rule {x} minus rule {y}", **cc})
    comp = pd.DataFrame(comp)
    comp.to_csv(out / f"{stem}_comparisons.csv", index=False)
    byday = pd.DataFrame({k: r.shortfall_bps.to_numpy() - tw for k, r in res.items() if k != "TWAP"})
    byday["day"] = dayv
    byday = byday.groupby("day").mean()

    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    print(f"\n================ {a.market}: rule-based execution on {len(episodes)} {a.split} episodes "
          f"(shortfall in bps, lower = better) ================")
    show = ["strategy", "H", "kappa", "mean", "std", "CVaR95", "vs_TWAP_diff", "vs_TWAP_t", "vs_TWAP_p_wilcoxon",
            "vs_TWAP_ci_lo", "vs_TWAP_ci_hi", "vs_TWAP_ci_day_lo", "vs_TWAP_ci_day_hi", "drift_vs_TWAP", "execution_vs_TWAP"]
    print(summ[[s for s in show if s in summ]].round(4).to_string(index=False))
    print("\nrule comparisons on the same episodes (negative = first rule cheaper):")
    for _, r in comp.iterrows():
        print(f"  {r['comparison']}: {r['diff']:+.4f} bps, paired t {r['t']:.2f} (p {r['p_t']:.3f}), Wilcoxon p "
              f"{r['p_wilcoxon']:.3f}, 95% CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], days resampled "
              f"[{r['ci_day_lo']:+.4f}, {r['ci_day_hi']:+.4f}]")
    print("\nby day (difference to TWAP, bps):")
    print(byday.round(4).to_string())
    print(f"\nTime {time.time() - t0:,.0f}s. Files: {out / (stem + '_summary.csv')}, _comparisons.csv, _tuning.csv")


if __name__ == "__main__":
    main()
