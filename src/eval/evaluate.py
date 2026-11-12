r"""
evaluate.py  -  tracker tasks 7.1 (comparison of all strategies) and 7.2 (statistical significance).

Runs every strategy on exactly the same episodes and the same environment settings:
    benchmarks   TWAP, Almgren-Chriss (u = 1, 2, 4), immediate dump
    agents       the FINAL model of every training run in results\rl\<market>\<tag>\ (PPO, Hawkes-PPO,
                 all seeds). Settings (decision interval, features, Q, impact, feature scaling) are read
                 from each run's config.json, so the evaluation matches the training exactly.
Reported (implementation shortfall, bps of the arrival mid; lower is better):
    per strategy mean, std, median, CVaR 95% (mean of the worst 5% of episodes), difference to TWAP on the
    same episodes with paired t-test, Wilcoxon signed-rank test, 95% bootstrap intervals (episodes
    resampled; and days resampled, which allows for episodes of one day being alike).
    Agents: the per-episode result averaged over seeds, plus the spread across seeds.
    Hawkes-PPO minus PPO on the same episodes (the research question), with the same tests.
    Where the gain comes from: drift (market moves while inventory is still held) versus execution (fill
    prices against the mid at the time), and each agent against a fixed-schedule replica of itself (its
    average inventory path traded blindly): an agent that beats its replica is reacting to the market.
    Reliability checks: per-day differences, number of seeds better than TWAP, and whether the
    validation result improved or deteriorated over training (eval_history.csv).

--split validation   the evaluation episodes of benchmarks.py (validation days; BTC pseudo-validation).
                     Use this while developing. Test days stay untouched.
--split test         the held-out test days (Phase 7 proper; needs the test days prepared first).
--split test2        the fresh days of TEST_PLAN_2.md (27 Oct - 2 Nov).
--split test3        the fresh days of TEST_PLAN_3.md and its addenda (3 - 8 Nov).
--split test4        the fresh days of TEST_PLAN_4.md (9 Nov - 6 Dec).
--split train        the training days (in-sample). Only for the overfitting check: an agent that is better
                     than another on training days but worse on validation days has overfitted.

Run from the project folder:
    python src\eval\evaluate.py --market binance --tag x2_d10_vs_twap
    python src\eval\evaluate.py --market binance --tag x2_d2_vs_twap
    python src\eval\evaluate.py --market iex --tag x2_d10_vs_twap
Outputs: results\tables\eval_<market>_<tag>_<split>_{summary,episodes,by_day}.csv,
         results\figures\eval_<market>_<tag>_<split>.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "benchmarks"):
    sys.path.insert(0, str(HERE.parent / sub))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv  # noqa: E402
import benchmarks as B  # noqa: E402

ROOT = ev.ROOT
BATCH = 64
TEACHERS = {"const": "Teacher: constant AC", "base": "Teacher: standard forecast", "hawkes": "Teacher: Hawkes forecast",
            "hshuf": "Teacher: placebo"}
N_BOOT = 2000


# ------------------------------------------------------------------ running policies ----
def run_batched(envs, episodes, act):
    """act(obs_batch, envs) -> fractions of remaining inventory, shape (n,), or (n, 2) = [fraction, passive share]
    with limit orders. Returns per-episode rows + inventory paths (+ posted passive shares in run_batched.shares)."""
    rows, paths, shares = [], [], []
    for b0 in range(0, len(episodes), len(envs)):
        batch = episodes[b0:b0 + len(envs)]
        es = envs[:len(batch)]
        obs = np.stack([e.reset(options={"day": d, "start": int(s)})[0] for e, (d, s) in zip(es, batch)])
        n = es[0].n_steps
        inv = np.ones((len(es), n + 1))
        shr = np.zeros((len(es), n))
        infos = [None] * len(es)
        for k in range(n):
            fr = np.asarray(act(obs, es), dtype=float)
            nxt = []
            for j, e in enumerate(es):
                aj = fr[j] if fr.ndim == 2 else np.array([fr[j]])
                if len(aj) > 1:
                    shr[j, k] = aj[1]
                o, _, done, _, info = e.step(np.asarray(aj, np.float32))
                inv[j, k + 1] = e.inventory / e.Q
                nxt.append(o)
                if done:
                    infos[j] = info
            obs = np.stack(nxt)
        for j, (e, info, (d, s)) in enumerate(zip(es, infos, batch)):
            mid = 0.5 * (e.d["bid_px"][:, 0] + e.d["ask_px"][:, 0])
            drift = sum(q / e.Q * (e.arrival_mid - mid[e.i0 + k * e.decision]) / e.arrival_mid * 1e4 for k, q, _ in e.fills)
            rows.append({"day": d, "start": int(s), "shortfall_bps": info["shortfall_bps"], "drift_bps": drift,
                         "execution_bps": info["shortfall_bps"] - drift, "passive_share": info.get("passive_share", 0.0),
                         "fees_bps": info.get("fees_bps", 0.0), "reaction_shift_bps": info.get("reaction_shift_bps", 0.0),
                         "risk_qv": info.get("risk_qv", 0.0),
                         "objective_bps": info["shortfall_bps"] + getattr(e, "risk_lambda", 0.0) * info.get("risk_qv", 0.0)})
            paths.append(inv[j])
            shares.append(shr[j])
    run_batched.shares = np.array(shares)
    return pd.DataFrame(rows), np.array(paths)


def schedule_policy(path, share=None):
    """Trade a fixed inventory path blindly; with share (per step, limit orders) post that share passively.
    With passive posting the path is a target: each step sells what is needed to get back onto it."""
    def act(obs, envs):
        k = envs[0].k
        if share is None:
            x0, x1 = path[k], path[k + 1]
            return np.full(len(envs), (x0 - x1) / x0 if x0 > 1e-12 else 1.0)
        out = np.zeros((len(envs), 2))
        for j, e in enumerate(envs):
            x0 = e.inventory / e.Q
            out[j] = [min(1.0, max(0.0, x0 - path[k + 1]) / x0) if x0 > 1e-12 else 1.0, share[k]]
        return out
    return act


def _map_actions(raw, envs, M=4.0):
    """TwapRelative mapping of train_ppo.py: a -> fraction of remaining inventory (+ passive share max(0, b));
    action range M = 4: m = 1 + 3a for a > 0 (original); M > 4: m = M**a (log-scaled)."""
    raw = np.clip(np.asarray(raw, dtype=float).reshape(len(envs), -1), -1, 1)
    a = raw[:, 0]
    m = np.where(a < 0, 1 + a, 1 + 3 * a if M <= 4 else np.power(float(M), a))
    left = np.array([e.n_steps - e.k for e in envs], float)
    frac = np.minimum(1.0, m / left)
    if raw.shape[1] > 1:
        return np.c_[frac, np.maximum(0.0, raw[:, 1])]
    return frac


def model_policy(model, M=4.0):
    def act(obs, envs):
        return _map_actions(model.predict(obs, deterministic=True)[0], envs, M)
    return act


def ensemble_policy(models, M=4.0):
    """Seed ensemble: the average of the raw actions of all seeds of one agent (one deterministic policy)."""
    def act(obs, envs):
        return _map_actions(np.mean([m.predict(obs, deterministic=True)[0] for m in models], axis=0), envs, M)
    return act


# ------------------------------------------------------------------ statistics ----
def boot_ci(d, days=None, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    if days is None:
        idx = rng.integers(0, len(d), (n, len(d)))
        m = d[idx].mean(axis=1)
    else:
        u = np.unique(days)
        groups = [d[days == x] for x in u]
        m = np.array([np.concatenate([groups[i] for i in rng.integers(0, len(u), len(u))]).mean() for _ in range(n)])
    return np.percentile(m, [2.5, 97.5])


def compare(a, b, days):
    """a - b per episode: mean, paired t, Wilcoxon p, bootstrap intervals."""
    d = np.asarray(a) - np.asarray(b)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else np.nan
    try:
        w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        w = np.nan
    ci = boot_ci(d)
    cid = boot_ci(d, days) if len(np.unique(days)) > 2 else (np.nan, np.nan)
    return {"diff": d.mean(), "t": t, "p_t": 2 * stats.t.sf(abs(t), len(d) - 1) if np.isfinite(t) else np.nan,
            "p_wilcoxon": w, "ci_lo": ci[0], "ci_hi": ci[1], "ci_day_lo": cid[0], "ci_day_hi": cid[1]}


def cvar(x, q=0.95):
    x = np.sort(np.asarray(x))
    k = max(1, int(np.ceil(len(x) * (1 - q))))
    return x[-k:].mean()


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Evaluate all strategies on the same episodes (tasks 7.1, 7.2)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--tag", default="x2_d10_vs_twap")
    ap.add_argument("--split", default="validation", choices=["validation", "test", "train", "test2", "test3", "test4"])
    ap.add_argument("--teachers", action="store_true",
                    help="also run the volatility-adaptive Almgren-Chriss teachers of teacher.py (needs risk_lambda > 0)")
    a = ap.parse_args()
    cfg = ev.load_config()
    try:
        from stable_baselines3 import PPO
    except ImportError:
        sys.exit("pip install stable-baselines3")

    run_root = ROOT / "results" / "rl" / a.market / a.tag
    runs = sorted(p.parent for p in run_root.glob("*/final_model.zip"))
    if not runs:
        sys.exit(f"no trained runs in {run_root}")
    cfgs = {r: json.load(open(r / "config.json")) for r in runs}
    e0 = cfgs[runs[0]]["env"]
    stats_ = {}
    for r_ in runs:                                    # every run's training-day scaling (same days, same values)
        stats_.update({k: tuple(v) for k, v in cfgs[r_]["feature_stats"].items()})
    with open(ROOT / "results" / "benchmarks" / f"{a.market}_calibration.json") as f:
        cal = json.load(f)

    if a.split == "validation":
        days = cal["evaluation_days"]
        label = cal["evaluation_label"]
        episodes = list(pd.read_csv(ROOT / "results" / "benchmarks" / f"{a.market}_eval_episodes.csv")
                        .itertuples(index=False, name=None))
    else:
        days = [d for d in ev.days(cfg, a.market, (a.split,), need_book=True)
                if (ROOT / "data" / "processed" / "env" / a.market / f"{d}.npz").exists()]
        if not days:
            sys.exit(f"no {a.split}-day environment files yet - the {a.split} days have to be prepared first")
        label = f"{a.split} days" + (" (IN-SAMPLE: the agents were trained on these days)" if a.split == "train" else "")
        episodes = None
    folder = ROOT / "data" / "processed" / "env" / a.market
    data = {d: dict(np.load(folder / f"{d}.npz")) for d in days}

    def envs_for(env_cfg, use_hawkes):
        kw = dict(horizon=env_cfg["horizon"], decision=env_cfg["decision"], Q=env_cfg["Q"],
                  perm_impact_bps=env_cfg["perm_impact_bps"], phi=0.0,
                  feature_horizon=env_cfg.get("feature_horizon", 10), stats=stats_,
                  extra_features=env_cfg.get("extra_features") or [], shuffle_features=env_cfg.get("shuffle_features") or [])
        for k_ in ("limit_orders", "maker_fee_bps", "taker_fee_bps", "reaction", "reaction_model", "reaction_sizes",
                   "reaction_gamma", "fill_model", "risk_lambda"):
            if env_cfg.get(k_) is not None:
                kw[k_] = env_cfg[k_]
        return [ExecutionEnv(a.market, days, data=data, use_hawkes=use_hawkes, **kw) for _ in range(BATCH)]

    base_envs = envs_for(dict(e0, extra_features=[], shuffle_features=[]), True)
    if episodes is None:
        episodes = B.episode_set(base_envs[0], e0["horizon"])
        pd.DataFrame(episodes, columns=["day", "start"]).to_csv(
            ROOT / "results" / "benchmarks" / f"{a.market}_{a.split}_episodes.csv", index=False)
    print(f"{a.market} {a.tag}: {len(episodes)} episodes on {len(days)} days ({label}); "
          f"decision {e0['decision']} s; {len(runs)} trained runs")

    results, paths = [], {}
    n_steps = e0["horizon"] // e0["decision"]
    limit = bool(e0.get("limit_orders"))
    strat = B.strategies(n_steps, [1, 2, 4])
    for name, path in strat.items():
        r, p = run_batched(base_envs, episodes, schedule_policy(path))
        r["strategy"], r["seed"] = name, -1
        results.append(r)
        paths[name] = p.mean(axis=0)
    if limit:                                          # passive TWAP: each TWAP slice posted at our best price
        r, p = run_batched(base_envs, episodes, schedule_policy(strat["TWAP"], np.ones(n_steps)))
        r["strategy"], r["seed"] = "TWAP passive", -1
        results.append(r)
        paths["TWAP passive"] = p.mean(axis=0)
    lam = float(e0.get("risk_lambda") or 0.0)
    if lam:                                            # Almgren-Chriss matched to the risk aversion:
        sig2_tau = cal["sigma_bps_per_sqrt_sec"] ** 2 * e0["decision"]      # phi = lambda sigma^2 tau per step
        eta = max(cal["temporary_impact"]["eta_bps"], 1e-9)
        u_m = n_steps * float(np.arccosh(1 + lam * sig2_tau / (2 * eta)))
        r, p = run_batched(base_envs, episodes, schedule_policy(B.ac_path(n_steps, u_m)))
        r["strategy"], r["seed"] = "AC risk-matched", -1
        results.append(r)
        paths["AC risk-matched"] = p.mean(axis=0)
        print(f"  risk-adjusted shortfall: lambda {lam:g} per bps^2 -> matched Almgren-Chriss urgency u = {u_m:.2f}")
        if a.teachers:                                 # the teachers of teacher.py, on the same episodes
            from adaptive_ac import adaptive_policy, SOURCES  # noqa: E402
            with open(ROOT / "results" / "signal" / f"{a.market}_risk_horizons.json") as f:
                tm = json.load(f)["train_mean"]
            sigma2 = cal["sigma_bps_per_sqrt_sec"] ** 2
            scale = {s_: {int(h): sigma2 / (tm[h]["realised"] if s_ == "oracle" else tm[h][s_]) for h in tm}
                     for s_ in SOURCES}
            for src, nm in TEACHERS.items():
                r, p = run_batched(base_envs, episodes, adaptive_policy(src, lam, eta, sigma2, scale))
                r["strategy"], r["seed"] = nm, -1
                results.append(r)
                paths[nm] = p.mean(axis=0)
            print("  teachers done")
    print("  benchmarks done")
    share_paths, models_by_agent, env_by_agent, M_by_agent = {}, {}, {}, {}
    hist_rows = []
    for run in runs:
        c = cfgs[run]
        envs = envs_for(c["env"], c["env"]["use_hawkes"])
        model = PPO.load(run / "final_model", device="cpu")
        M_by_agent[c["agent"]] = float(c.get("action_range", 4.0))
        r, p = run_batched(envs, episodes, model_policy(model, M_by_agent[c["agent"]]))
        r["strategy"], r["seed"] = c["agent"], c["seed"]
        results.append(r)
        paths.setdefault(c["agent"], []).append(p.mean(axis=0))
        share_paths.setdefault(c["agent"], []).append(run_batched.shares.mean(axis=0))
        models_by_agent.setdefault(c["agent"], []).append(model)
        env_by_agent[c["agent"]] = envs
        h = run / "eval_history.csv"
        if h.exists():
            hh = pd.read_csv(h)
            hist_rows.append({"agent": c["agent"], "seed": c["seed"], "first_eval": hh.val_minus_twap.iloc[0],
                              "last_eval": hh.val_minus_twap.iloc[-1], "best_eval": hh.val_minus_twap.min()})
        print(f"  {run.name} done")
    AGENT_ORDER = ["PPO", "PPO+", "Hawkes-PPO", "Hawkes-PPO v2", "Hawkes-PPO v2 shuffled",
                   "PPO+fc-base", "PPO+fc-plus", "PPO+fc-hawkes", "PPO+fc-shuffled",
                   "Risk-PPO", "Hawkes-Risk-PPO", "Hawkes-Risk-PPO shuffled"]
    agents = [k for k in AGENT_ORDER if k in paths] + sorted(k for k in paths if isinstance(paths[k], list)
                                                            and k not in AGENT_ORDER)
    for k in agents:
        if isinstance(paths.get(k), list):
            paths[k] = np.mean(paths[k], axis=0)
    # seed ensembles: one deterministic policy per agent (average action of its seeds): removes most of the
    # seed-to-seed noise, so agent comparisons on the same episodes measure the inputs rather than the seeds
    for k in list(agents):
        if len(models_by_agent.get(k, [])) > 1:
            r, p = run_batched(env_by_agent[k], episodes, ensemble_policy(models_by_agent[k], M_by_agent.get(k, 4.0)))
            r["strategy"], r["seed"] = f"{k} ensemble", -1
            results.append(r)
            paths[f"{k} ensemble"] = p.mean(axis=0)
    print("  seed ensembles done")
    # fixed-schedule replica of each agent: its AVERAGE inventory path, traded blindly on every episode.
    # agent better than its replica -> the gain comes from reacting to the market (timing skill);
    # replica as good as the agent  -> the gain comes from the schedule shape alone (e.g. a drift bet).
    for k in agents:
        if k in paths:
            sh = np.mean(share_paths[k], axis=0) if (limit and k in share_paths) else None
            r, _ = run_batched(base_envs, episodes, schedule_policy(paths[k], sh))
            r["strategy"], r["seed"] = f"{k} replica", -1
            results.append(r)
    print("  fixed-schedule replicas done")
    ep = pd.concat(results, ignore_index=True)

    # ---------------- per-episode table: agents averaged over seeds ----------------
    key = ["day", "start"]
    wide = ep.groupby(["strategy", "day", "start"])["shortfall_bps"].mean().unstack(0)
    wide = wide.loc[[tuple(e) for e in episodes]]
    dayv = wide.index.get_level_values(0).to_numpy()
    tw = wide["TWAP"].to_numpy()
    order = ["TWAP", "AC u=1", "AC u=2", "AC u=4", "dump"] + (["TWAP passive"] if limit else []) + \
        (["AC risk-matched"] if lam else []) + [t_ for t_ in TEACHERS.values() if t_ in wide] + \
        [x for k in agents for x in (k, f"{k} ensemble", f"{k} replica") if x in wide]
    comp = {c: ep.groupby(["strategy", "day", "start"])[c].mean().unstack(0).loc[[tuple(e) for e in episodes]]
            for c in ("drift_bps", "execution_bps")}
    extra_means = ep.groupby("strategy")[["passive_share", "fees_bps", "reaction_shift_bps"]].mean()
    rows = []
    for s in order:
        x = wide[s].to_numpy()
        row = {"strategy": s, "episodes": len(x), "mean": x.mean(), "std": x.std(ddof=1), "median": np.median(x),
               "CVaR95": cvar(x)}
        if s in extra_means.index:
            row.update(extra_means.loc[s].to_dict())
        if s != "TWAP":
            row.update({f"vs_TWAP_{k}": v for k, v in compare(x, tw, dayv).items()})
            row["drift_vs_TWAP"] = comp["drift_bps"][s].mean() - comp["drift_bps"]["TWAP"].mean()
            row["execution_vs_TWAP"] = comp["execution_bps"][s].mean() - comp["execution_bps"]["TWAP"].mean()
        if s in agents:
            per_seed = ep[ep.strategy == s].groupby("seed")["shortfall_bps"].mean() - tw.mean()
            row.update({"seeds": len(per_seed), "seed_diff_mean": per_seed.mean(), "seed_diff_sd": per_seed.std(ddof=1),
                        "seeds_better_than_TWAP": int((per_seed < 0).sum())})
        rows.append(row)
    summ = pd.DataFrame(rows)

    PAIRS = [("Hawkes-PPO v2", "PPO"), ("Hawkes-PPO v2", "PPO+"), ("Hawkes-PPO v2", "Hawkes-PPO v2 shuffled"),
             ("PPO+", "PPO"), ("Hawkes-PPO", "PPO"),
             ("PPO+fc-hawkes", "PPO+fc-plus"), ("PPO+fc-hawkes", "PPO+fc-shuffled"), ("PPO+fc-hawkes", "PPO+fc-base"),
             ("PPO+fc-base", "PPO"), ("PPO+fc-plus", "PPO+fc-base"),
             ("Hawkes-Risk-PPO", "Risk-PPO"), ("Hawkes-Risk-PPO", "Hawkes-Risk-PPO shuffled"), ("Risk-PPO", "PPO"),
             ("Student (Hawkes forecast)", "Student (standard forecast)"), ("Student (Hawkes forecast)", "Student (placebo)"),
             ("Student (standard forecast)", "Student (constant AC)"), ("Student (constant AC)", "PPO"),
             ("Student (standard forecast)", "PPO"), ("Student (Hawkes forecast)", "PPO")]
    PAIRS += [(f"Student ({k_})", t_) for k_, t_ in (("constant AC", "Teacher: constant AC"),
              ("standard forecast", "Teacher: standard forecast"), ("Hawkes forecast", "Teacher: Hawkes forecast"),
              ("placebo", "Teacher: placebo"))]
    PAIRS += [("Teacher: Hawkes forecast", "Teacher: standard forecast"), ("Teacher: Hawkes forecast", "Teacher: placebo")]
    PAIRS += [(f"{x} ensemble", f"{y} ensemble") for x, y in PAIRS if not x.startswith("Teacher")]
    pairs = {}
    for x, y in PAIRS:
        if x in wide and y in wide:
            c = compare(wide[x].to_numpy(), wide[y].to_numpy(), dayv)
            sx = ep[ep.strategy == x].groupby("seed")["shortfall_bps"].mean()
            sy = ep[ep.strategy == y].groupby("seed")["shortfall_bps"].mean()
            c["welch_t_over_seeds"], c["welch_p_over_seeds"] = stats.ttest_ind(sx, sy, equal_var=False) \
                if len(sx) > 1 and len(sy) > 1 else (np.nan, np.nan)
            common = sorted(set(sx.index) & set(sy.index))     # paired over seeds (warm start: seed k of every
            c["paired_seeds"] = len(common)                    # agent starts from the same PPO model)
            c["paired_t_over_seeds"], c["paired_p_over_seeds"] = stats.ttest_rel(sx[common], sy[common]) \
                if len(common) > 1 else (np.nan, np.nan)
            dd = (wide[x] - wide[y]).groupby(level=0).mean()
            c["days"], c["days_same_sign"] = len(dd), int((np.sign(dd) == np.sign(c["diff"])).sum())
            lims = np.array([c["ci_lo"], c["ci_hi"], c["ci_day_lo"], c["ci_day_hi"]], float)
            c["equivalent_within_0.03"] = bool(np.all(np.isfinite(lims)) and np.max(np.abs(lims)) < 0.03)
            pairs[f"{x} minus {y}"] = c
    by_day = (wide.sub(wide["TWAP"], axis=0).groupby(level=0).mean()
              [[s for s in order if s != "TWAP"]].round(4))
    by_day.insert(0, "episodes", wide.groupby(level=0).size())

    # ---------------- output ----------------
    out, figs = ROOT / "results" / "tables", ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    stem = f"eval_{a.market}_{a.tag}_{a.split}"
    summ.to_csv(out / f"{stem}_summary.csv", index=False)
    ep.to_csv(out / f"{stem}_episodes.csv", index=False, float_format="%.6g")
    by_day.to_csv(out / f"{stem}_by_day.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(f"\n================ {a.market} {a.tag}: {label}, {len(episodes)} episodes "
          f"(shortfall in bps, lower = better; agents averaged over seeds) ================")
    cols = ["strategy", "mean", "std", "CVaR95", "vs_TWAP_diff", "vs_TWAP_t", "vs_TWAP_p_wilcoxon",
            "vs_TWAP_ci_lo", "vs_TWAP_ci_hi", "vs_TWAP_ci_day_lo", "vs_TWAP_ci_day_hi"]
    print(summ[cols].round(4).to_string(index=False))
    print("\nwhere the difference to TWAP comes from (bps): drift = market moves while still holding inventory, "
          "execution = fills vs the mid at the time")
    print(summ[summ.strategy != "TWAP"][["strategy", "vs_TWAP_diff", "drift_vs_TWAP", "execution_vs_TWAP"]]
          .round(4).to_string(index=False))
    if limit or summ["fees_bps"].abs().max() > 0 or summ["reaction_shift_bps"].abs().max() > 0:
        print("\nshare of the order filled passively, fees (bps) and price shift from the market's reaction (bps):")
        print(summ[["strategy", "passive_share", "fees_bps", "reaction_shift_bps"]].round(4).to_string(index=False))
    for k in agents:
        if k in wide and f"{k} replica" in wide:
            c = compare(wide[k].to_numpy(), wide[f"{k} replica"].to_numpy(), dayv)
            print(f"{k} minus its fixed-schedule replica: {c['diff']:+.4f} bps (t {c['t']:.2f}, "
                  f"95% CI [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]) -> "
                  f"{'gain comes from reacting to the market' if c['ci_hi'] < 0 else 'no evidence of timing beyond the schedule shape'}")
    ag = summ[summ.strategy.isin(agents)]
    if len(ag):
        print("\nseed by seed (difference to TWAP):")
        print(ag[["strategy", "seeds", "seed_diff_mean", "seed_diff_sd", "seeds_better_than_TWAP"]].round(4).to_string(index=False))
    if pairs:
        print("\nagent comparisons on the same episodes (negative = first agent cheaper):")
        for name, hv in pairs.items():
            print(f"  {name}: {hv['diff']:+.4f} bps, paired t {hv['t']:.2f} (p {hv['p_t']:.3f}), Wilcoxon p "
                  f"{hv['p_wilcoxon']:.3f}, 95% CI [{hv['ci_lo']:+.4f}, {hv['ci_hi']:+.4f}], days resampled "
                  f"[{hv['ci_day_lo']:+.4f}, {hv['ci_day_hi']:+.4f}]; over seeds Welch p {hv['welch_p_over_seeds']:.3f}"
                  + (f", paired over {hv['paired_seeds']} seeds p {hv['paired_p_over_seeds']:.3f}" if hv['paired_seeds'] > 1 else "")
                  + f"; same sign on {hv['days_same_sign']} of {hv['days']} days"
                  + ("; equivalent within +/-0.03" if hv['equivalent_within_0.03'] else ""))
        pd.DataFrame(pairs).T.to_csv(out / f"{stem}_agent_comparisons.csv")
    print("\nby day (difference to TWAP, bps):")
    print(by_day.to_string())
    if lam:
        # ---------------- risk-adjusted objective: shortfall + lambda x realised variance of the inventory P&L ----
        wo = ep.groupby(["strategy", "day", "start"])["objective_bps"].mean().unstack(0).loc[[tuple(e) for e in episodes]]
        twr = wo["TWAP"].to_numpy()
        rows_o = []
        for s_ in [x for x in order if x in wo]:
            xo = wo[s_].to_numpy()
            xs = wide[s_].to_numpy()
            ro = {"strategy": s_, "objective_mean": xo.mean(), "shortfall_mean": xs.mean(), "shortfall_std": xs.std(ddof=1),
                  "shortfall_CVaR95": cvar(xs), "risk_term_mean": xo.mean() - xs.mean()}
            if s_ != "TWAP":
                ro.update({f"obj_vs_TWAP_{k}": v for k, v in compare(xo, twr, dayv).items()})
            rows_o.append(ro)
        so = pd.DataFrame(rows_o)
        so.to_csv(out / f"{stem}_objective.csv", index=False)
        print(f"\n================ risk-adjusted objective = shortfall + {lam:g} x realised variance of the inventory P&L "
              f"(bps; lower = better) ================")
        print(so[["strategy", "objective_mean", "shortfall_mean", "shortfall_std", "shortfall_CVaR95", "risk_term_mean",
                  "obj_vs_TWAP_diff", "obj_vs_TWAP_t", "obj_vs_TWAP_ci_lo", "obj_vs_TWAP_ci_hi"]].round(4).to_string(index=False))
        print("\nagent comparisons on the objective (same episodes; negative = first agent better):")
        for x, y in PAIRS:
            if x in wo and y in wo:
                c = compare(wo[x].to_numpy(), wo[y].to_numpy(), dayv)
                dd = (wo[x] - wo[y]).groupby(level=0).mean()
                same = int((np.sign(dd) == np.sign(c["diff"])).sum())
                so_x = ep[ep.strategy == x].groupby("seed")["objective_bps"].mean()
                so_y = ep[ep.strategy == y].groupby("seed")["objective_bps"].mean()
                cs = sorted(set(so_x.index) & set(so_y.index))
                ps = (f", paired over {len(cs)} seeds p {stats.ttest_rel(so_x[cs], so_y[cs]).pvalue:.3f}"
                      if len(cs) > 1 and min(cs) >= 0 else "")
                if len(so_x) > 1 and len(so_y) > 1 and min(so_x.index) >= 0 and min(so_y.index) >= 0:
                    ps += f", Welch over seeds p {stats.ttest_ind(so_x, so_y, equal_var=False).pvalue:.3f}"
                lims = [c["ci_lo"], c["ci_hi"], c["ci_day_lo"], c["ci_day_hi"]]
                if np.all(np.isfinite(lims)) and min(lims) > -0.03 and max(lims) < 0.03:
                    ps += "; equivalent within +/-0.03"
                print(f"  {x} minus {y}: {c['diff']:+.4f}, paired t {c['t']:.2f} (p {c['p_t']:.3f}), 95% CI "
                      f"[{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}], days resampled [{c['ci_day_lo']:+.4f}, {c['ci_day_hi']:+.4f}]"
                      f"; same sign on {same} of {len(dd)} days{ps}")
    if hist_rows:
        h = pd.DataFrame(hist_rows)
        print("\nlearning check (validation difference to TWAP during training; 'last' should not be worse than 'first'):")
        print(h.groupby("agent")[["first_eval", "best_eval", "last_eval"]].mean().round(4).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
        s2 = summ[summ.strategy != "TWAP"]
        if a.market == "binance":
            s2 = s2[s2.strategy != "dump"]
        s2 = s2[~s2.strategy.str.endswith("replica")] if len(s2) > 7 else s2
        y = np.arange(len(s2))
        ax[0].errorbar(s2["vs_TWAP_diff"], y, xerr=[s2["vs_TWAP_diff"] - s2["vs_TWAP_ci_lo"],
                                                    s2["vs_TWAP_ci_hi"] - s2["vs_TWAP_diff"]], fmt="o", capsize=4)
        ax[0].axvline(0, color="k", lw=1)
        ax[0].set_yticks(y)
        ax[0].set_yticklabels(s2.strategy)
        ax[0].set_xlabel("shortfall minus TWAP (bps, 95% CI); left = cheaper")
        ax[0].set_title("Cost relative to TWAP")
        tt = np.arange(n_steps + 1) * e0["decision"] / 60
        for s in order:
            if s in paths and s != "dump":
                ax[1].plot(tt, paths[s], lw=2 if s in agents else 1, label=s)
        ax[1].set_xlabel("minutes"); ax[1].set_ylabel("inventory left (share of Q), average")
        ax[1].set_title("Average trading schedule"); ax[1].legend(fontsize=8)
        fig.suptitle(f"{'BTCUSDT' if a.market == 'binance' else 'AAPL (IEX)'} - {a.tag} - {label}")
        fig.tight_layout(); fig.savefig(figs / f"{stem}.png", dpi=150)
    except ImportError:
        pass
    print(f"\nFiles: {out / (stem + '_summary.csv')} and {figs / (stem + '.png')}")


if __name__ == "__main__":
    main()
