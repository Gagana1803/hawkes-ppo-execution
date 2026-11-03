r"""
train_ppo.py  -  tracker tasks 6.1 (baseline PPO), 6.2 (Hawkes-PPO) and 6.3 (logging of every run).

The two agents are identical (same PPO, hyperparameters, training budget, seeds, days and environment)
except for the observation: PPO sees 7 features, Hawkes-PPO the same 7 plus the 2 Hawkes features.

Environment   execution_env.py with the decisions of Phases 4-5: order size Q = size_mult x median
              depth (training days), permanent impact from benchmarks.py, pure implementation-shortfall
              objective (phi = 0). Order size, impact and feature scaling come from the training days only.
Reward        --reward vs_twap (default): mark-to-market reward minus that of a shadow TWAP order on the
              same prices. Episode sum = TWAP's shortfall minus the agent's, so the optimal policy is the
              same as for the plain shortfall, but the price noise that both share cancels out.
              --reward mtm: plain mark-to-market reward (version 1 of this script).
Action        a in [-1, 1] scales the TWAP rate: this step sells m / (steps left) of the remaining
              inventory, m = 1 + a for a < 0 (pause ... TWAP) and m = 1 + 3a for a > 0 (TWAP ... 4x).
              a = 0 is exactly TWAP, so an untrained agent starts from the benchmark.
Limit orders  --limit-orders: 2-D action [a, b]; a as above, b in [-1, 1] -> share max(0, b) of this step's
              quantity posted as a passive limit order at our best price (filled by recorded market orders of
              the other side, queue position modelled; unfilled part cancelled at the next decision). b <= 0 is
              a pure market order, so an untrained agent still starts from TWAP. --maker-fee / --taker-fee in bps.
Reaction      --reaction count|size: the market reacts to our market orders through the fitted Hawkes kernel
              (follow-on orders deplete liquidity and move prices; see execution_env.py).
Warm start    --warm-start TAG [--warm-from base]: every agent starts from the FINAL model of agent --warm-from
              (default PPO) with the same seed in run TAG, instead of from scratch. Weights for inputs the source
              model did not have start at zero, so at step 0 every agent acts exactly like the source model and
              only has to learn whether the extra inputs help (checked and printed before training). The source
              run's feature scaling is reused; the environment settings must match it. Use with a smaller budget,
              e.g. --timesteps 500000; agent 'base' then is "PPO trained further", the control.
Input noise   --input-noise SIGMA: during TRAINING only, Gaussian noise with sd SIGMA (in standardised units) is
              added to the extra inputs (everything beyond the 7 standard inputs), so the agent cannot rely on
              exact chance patterns of the training days (against overfitting). Evaluation is without noise.
Decisions     --decision 10 (default, 60 decisions in 10 minutes, 10-second features) or e.g. --decision 2
              (300 decisions, 1-second features: where the Hawkes signal added most in task 3.2).
Days          training on the calibration days of benchmarks.py; evaluation on its evaluation episodes
              (validation days; BTC: pseudo-validation for now). The FINAL model (fixed training budget)
              is the reported one, so the validation number is not biased by picking a checkpoint; the
              checkpoint that scored best on the evaluation episodes is also saved and shown, marked as
              optimistic. The final comparison is on the test days (Phase 7).
Logged per run (results\rl\<market>\<tag>\<agent>_seed<k>\):
              config.json (all settings, git commit, package versions, days, Q), progress.csv (SB3 training
              log; TensorBoard too if installed), eval_history.csv, final_model.zip, best_model.zip,
              eval_episodes.csv (final model on every evaluation episode, with TWAP on the same episode),
              result.json. One row per run in results\rl\<market>\<tag>\summary.csv.

Run from the project folder (after benchmarks.py):
    python src\agents\train_ppo.py --market binance --quick              (smoke test)
    python src\agents\train_ppo.py --market binance                      (both agents, 5 seeds, 10 s)
    python src\agents\train_ppo.py --market binance --decision 2 --timesteps 3000000
    python src\agents\train_ppo.py --market binance --size-mult 10       (robustness)
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parent / "env"))
import events as ev  # noqa: E402
from execution_env import ExecutionEnv, feature_names, load_reaction_model  # noqa: E402

try:
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv
except ImportError:
    sys.exit("stable-baselines3 is needed:  pip install stable-baselines3")

ROOT = ev.ROOT
AGENTS = {"base": "PPO", "hawkes": "Hawkes-PPO", "plus": "PPO+", "hawkes2": "Hawkes-PPO v2",
          "shuffled": "Hawkes-PPO v2 shuffled",
          # version 5: one condensed input each (forecast_features.py), so the learning cost is identical
          "fc_base": "PPO+fc-base", "fc_plus": "PPO+fc-plus", "fc_hawkes": "PPO+fc-hawkes", "fc_shuffled": "PPO+fc-shuffled",
          # one condensed RISK input each (risk_features.py: forecast of the next 60-s move size); use with --risk-lambda
          "riskbase": "Risk-PPO", "riskhawkes": "Hawkes-Risk-PPO", "riskshuf": "Hawkes-Risk-PPO shuffled",
          # students of a teacher (teacher.py): pretrained to copy a volatility-adaptive Almgren-Chriss schedule;
          # each sees the volatility forecasts its teacher uses (log, risk_horizons.py + teacher.py --prepare)
          "stu_const": "Student (constant AC)", "stu_base": "Student (standard forecast)",
          "stu_hawkes": "Student (Hawkes forecast)", "stu_hshuf": "Student (placebo)"}
STUDENT_SRC = {"stu_const": None, "stu_base": "base", "stu_hawkes": "hawkes", "stu_hshuf": "hshuf"}
RISK_AGENTS = {"riskbase": (["risk_base_60"], []), "riskhawkes": (["risk_hawkes_60"], []),
               "riskshuf": (["risk_hawkes_60"], ["risk_hawkes_60"])}
FC_HORIZON = 60
# non-Hawkes extra inputs for the PPO+ control (same number as the selected v2 Hawkes features)
PLUS_POOL = ["ofi_60", "tfi_60", "rv_60", "n_60", "rv_10", "n_10"]


def agent_features(agent, market):
    """(use_hawkes, extra_features, shuffle_features) for each agent type."""
    if agent in ("base", "hawkes"):
        return agent == "hawkes", [], []
    if agent in RISK_AGENTS:
        return False, RISK_AGENTS[agent][0], RISK_AGENTS[agent][1]
    if agent in STUDENT_SRC:
        src = STUDENT_SRC[agent]
        return False, ([f"lrv_{src}_{h}" for h in (10, 60, 300)] if src else []), []
    if agent.startswith("fc_"):
        return False, [f"fc{FC_HORIZON}_{agent[3:]}"], []
    p = ROOT / "results" / "signal" / f"{market}_gate_v2_selected.json"
    if not p.exists():
        sys.exit(f"{p} missing - run hawkes_gate_v2.py first (agents plus / hawkes2 / shuffled need its selection)")
    sel = json.load(open(p))["selected"][:len(PLUS_POOL)]
    if not sel:
        sys.exit("the v2 gate selected no feature (gate failed) - Hawkes-PPO v2 / PPO+ are not trained")
    if agent == "plus":
        return False, PLUS_POOL[:len(sel)], []
    return False, sel, (sel if agent == "shuffled" else [])
EVAL_BATCH = 64


# ------------------------------------------------------------------ action ----
class TwapRelative(gym.ActionWrapper):
    """a in [-1, 1] -> fraction of remaining inventory = m / steps_left, m = 1+a (a<0), 1+3a (a>0, action range 4,
    the default) or M**a (a>0, action range M > 4: up to M times the TWAP rate, log-scaled)."""

    def __init__(self, env, action_range=4.0):
        super().__init__(env)
        self.M = float(action_range)
        self.two = bool(getattr(env.unwrapped, "limit_orders", False))
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2 if self.two else 1,), dtype=np.float32)

    def action(self, a):
        v = np.clip(np.asarray(a, dtype=float).reshape(-1), -1.0, 1.0)
        x = float(v[0])
        m = 1 + x if x < 0 else (1 + 3 * x if self.M <= 4 else self.M ** x)
        u = self.env.unwrapped
        frac = min(1.0, m / (u.n_steps - u.k))
        if self.two:
            return np.array([frac, max(0.0, float(v[1])) if len(v) > 1 else 0.0], dtype=np.float32)
        return np.array([frac], dtype=np.float32)


class InputNoise(gym.ObservationWrapper):
    """Training only: add N(0, sigma^2) to the observation entries in idx (the extra inputs)."""

    def __init__(self, env, idx, sigma, seed):
        super().__init__(env)
        self.idx, self.sigma = np.asarray(idx, int), float(sigma)
        self.rng = np.random.default_rng(seed)

    def observation(self, o):
        if len(self.idx) and self.sigma > 0 and np.any(o):    # terminal observations (all zero) stay untouched
            o = o.copy()
            o[self.idx] += self.rng.normal(0.0, self.sigma, len(self.idx)).astype(o.dtype)
        return o


def obs_names(env_kw):
    """Names of the observation entries, in order (as built by ExecutionEnv._obs)."""
    base, hawkes = feature_names(env_kw.get("feature_horizon", 10))
    extra = [c for c in (env_kw.get("extra_features") or []) if c not in base]
    return ["_time_left", "_inventory"] + base + (hawkes if env_kw.get("use_hawkes") else []) + extra


WARM_KEYS = ("horizon", "decision", "Q", "perm_impact_bps", "feature_horizon", "limit_orders", "fill_model",
             "risk_lambda", "reaction", "maker_fee_bps", "taker_fee_bps")


def env_mismatch(kw, src):
    """Environment settings in which the new run differs from the source run (must be none for a warm start)."""
    bad = []
    for k in WARM_KEYS:
        x, y = kw.get(k), src.get(k)
        if isinstance(x, str) or isinstance(y, str):
            if (x or "") != (y or ""):
                bad.append(f"{k}: {y} -> {x}")
        elif not np.isclose(float(x or 0), float(y or 0), rtol=1e-9, atol=1e-12):
            bad.append(f"{k}: {y} -> {x}")
    return bad


def warm_source(a, seed, agent=None):
    src_agent = agent if (a.warm_from == "same" and agent) else ("base" if a.warm_from == "same" else a.warm_from)
    d = ROOT / "results" / "rl" / a.market / a.warm_start / f"{src_agent}_seed{seed}"
    if not (d / "final_model.zip").exists():
        sys.exit(f"warm start: {d / 'final_model.zip'} missing")
    with open(d / "config.json") as f:
        return d, json.load(f)


def warm_copy(model, src_model, src_names, tgt_names):
    """Copy the source policy into model; input weights of new inputs start at zero."""
    sd_t, sd_s = model.policy.state_dict(), src_model.policy.state_dict()
    if set(sd_t) != set(sd_s):
        sys.exit("warm start: source and new network differ in structure (use the same --net)")
    new, n_remap = {}, 0
    for k, w in sd_t.items():
        v = sd_s[k]
        if v.shape == w.shape and not (v.dim() == 2 and v.shape[1] == len(src_names) != len(tgt_names)):
            new[k] = v.clone()
        elif v.dim() == 2 and v.shape[1] == len(src_names) and w.shape == (v.shape[0], len(tgt_names)):
            x = torch.zeros_like(w)
            for j, nm in enumerate(tgt_names):
                if nm in src_names:
                    x[:, j] = v[:, src_names.index(nm)]
            new[k] = x
            n_remap += 1
        else:
            sys.exit(f"warm start: cannot map parameter {k} {tuple(v.shape)} -> {tuple(w.shape)}")
    missing = [nm for nm in src_names if nm not in tgt_names]
    if missing:
        sys.exit(f"warm start: the new agent lacks inputs of the source model: {missing}")
    model.policy.load_state_dict(new)
    return n_remap


# ------------------------------------------------------------------ setup ----
def load_calibration(market):
    p = ROOT / "results" / "benchmarks" / f"{market}_calibration.json"
    if not p.exists():
        sys.exit(f"{p} missing - run benchmarks.py --market {market} first")
    with open(p) as f:
        c = json.load(f)
    pi = c["permanent_impact"]
    gamma = pi.get("gamma_used", pi["gamma_bps_per_unit"] if pi["gamma_t"] > 2 and pi["gamma_bps_per_unit"] > 0 else 0.0)
    eps = pd.read_csv(ROOT / "results" / "benchmarks" / f"{market}_eval_episodes.csv")
    return c, gamma, list(eps.itertuples(index=False, name=None))


def load_days(market, days):
    folder = ROOT / "data" / "processed" / "env" / market
    return {d: dict(np.load(folder / f"{d}.npz")) for d in days}


def git_info():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip())
        return h or None, dirty
    except OSError:
        return None, None


# ------------------------------------------------------------------ evaluation ----
def run_policy(envs, episodes, act):
    """Run episodes in batches over the (wrapped) envs. act(obs_batch) -> action batch."""
    rows = []
    for b0 in range(0, len(episodes), len(envs)):
        batch = episodes[b0:b0 + len(envs)]
        es = envs[:len(batch)]
        obs = np.stack([e.reset(options={"day": d, "start": int(s)})[0] for e, (d, s) in zip(es, batch)])
        u0 = es[0].unwrapped
        infos = [None] * len(es)
        for _ in range(u0.n_steps):
            acts = act(obs)
            nxt = []
            for j, e in enumerate(es):
                o, _, done, _, info = e.step(acts[j])
                nxt.append(o)
                if done:
                    infos[j] = info
            obs = np.stack(nxt)
        for e, info, (d, s) in zip(es, infos, batch):
            u = e.unwrapped
            mid = 0.5 * (u.d["bid_px"][:, 0] + u.d["ask_px"][:, 0])
            drift = sum(q / u.Q * (u.arrival_mid - mid[u.i0 + k * u.decision]) / u.arrival_mid * 1e4 for k, q, _ in u.fills)
            rows.append({"day": d, "start": int(s), "shortfall_bps": info["shortfall_bps"], "drift_bps": drift,
                         "execution_bps": info["shortfall_bps"] - drift,
                         "first_half_share": sum(q for k, q, _ in u.fills if k < u.n_steps // 2) / u.Q})
    return pd.DataFrame(rows)


def evaluate_model(model, envs, episodes):
    return run_policy(envs, episodes, lambda O: model.predict(O, deterministic=True)[0])


def twap(envs, episodes):  # noqa: D103  (a = 0 is TWAP for every action range)
    return run_policy(envs, episodes, lambda O: np.zeros((len(O), envs[0].action_space.shape[0]), np.float32))  # a = 0: TWAP


def paired(r, twap_df):
    d = r.shortfall_bps.to_numpy() - twap_df.shortfall_bps.to_numpy()
    sd = d.std(ddof=1)
    return float(d.mean()), float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 0 else np.nan


class EvalHistory(BaseCallback):
    def __init__(self, envs, episodes, every, run_dir, twap_df):
        super().__init__()
        self.envs, self.episodes, self.every, self.run_dir, self.twap_df = envs, episodes, every, run_dir, twap_df
        self.best, self.rows, self.next = np.inf, [], every

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._evaluate()
        return True

    def _evaluate(self):
        r = evaluate_model(self.model, self.envs, self.episodes)
        m = float(r.shortfall_bps.mean())
        diff, t = paired(r, self.twap_df)
        self.rows.append({"timesteps": self.num_timesteps, "val_shortfall_mean": m, "val_minus_twap": diff,
                          "t_vs_twap": t, "first_half_share": r.first_half_share.mean()})
        pd.DataFrame(self.rows).to_csv(self.run_dir / "eval_history.csv", index=False)
        self.logger.record("eval/val_minus_twap", diff)
        if m < self.best:
            self.best = m
            self.model.save(self.run_dir / "best_model")

    def _on_training_end(self):
        if not self.rows or self.rows[-1]["timesteps"] != self.num_timesteps:
            self._evaluate()


# ------------------------------------------------------------------ one run ----
def train_one(a, c, kw_common, episodes, train_data, eval_data, agent, seed, out_root, twap_df):
    name = f"{agent}_seed{seed}"
    run_dir = out_root / name
    if (run_dir / "result.json").exists() and not a.force:
        print(f"  {name}: already done (use --force to retrain)")
        return pd.read_json(run_dir / "result.json", typ="series").to_dict()
    run_dir.mkdir(parents=True, exist_ok=True)
    uh, extra, shuf = agent_features(agent, a.market)
    kw = dict(kw_common, use_hawkes=uh, extra_features=extra, shuffle_features=shuf)
    tgt_names = obs_names(kw)
    base_names = obs_names(dict(kw, use_hawkes=False, extra_features=[]))
    noise_idx = [j for j, nm in enumerate(tgt_names) if nm not in base_names]
    warm = None
    if a.warm_start:
        src_dir, src_cfg = warm_source(a, seed, agent)
        bad = env_mismatch(kw, src_cfg["env"])
        if float(src_cfg.get("action_range", 4.0)) != float(a.action_range):
            bad.append(f"action_range: {src_cfg.get('action_range', 4.0)} -> {a.action_range}")
        if bad:
            sys.exit(f"warm start: environment settings differ from the source run: {bad}")
        src_names = obs_names(src_cfg["env"])
        warm = {"from_tag": a.warm_start, "from_agent": src_dir.name.rsplit("_seed", 1)[0],
                "from_run": str(src_dir.relative_to(ROOT)),
                "new_inputs_start_at_zero": [nm for nm in tgt_names if nm not in src_names]}
    commit, dirty = git_info()
    config = {"agent": AGENTS[agent], "seed": seed, "market": a.market, "tag": a.tag, "size_mult": a.size_mult,
              "timesteps": a.timesteps, "n_envs": a.n_envs, "reward_mode": a.reward,
              "action": f"TWAP-relative, m in [0, {a.action_range:g}]" + (" + passive share max(0, b)" if a.limit_orders else ""),
              "action_range": a.action_range,
              "ppo": dict(learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs, gamma=a.gamma,
                          gae_lambda=a.gae, ent_coef=a.ent, clip_range=a.clip, log_std_init=a.log_std_init, net=a.net),
              "env": {k: v for k, v in kw.items() if k != "stats"}, "feature_stats": kw["stats"],
              "train_days": c["calibration_days"], "eval_days": c["evaluation_days"], "eval_label": c["evaluation_label"],
              "n_eval_episodes": len(episodes), "reported_model": "final", "git_commit": commit,
              "warm_start": warm, "input_noise": {"sd": a.input_noise, "inputs": [tgt_names[j] for j in noise_idx]}
              if a.input_noise else None,
              "git_src_uncommitted_changes": dirty,
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                           "stable_baselines3": __import__("stable_baselines3").__version__, "gymnasium": gym.__version__},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=float)

    def make(i):
        def _f():
            e = ExecutionEnv(a.market, list(train_data), data=train_data, seed=seed * 1000 + i, reward_mode=a.reward, **kw)
            w = TwapRelative(e, a.action_range)
            if a.input_noise and noise_idx:
                w = InputNoise(w, noise_idx, a.input_noise, seed * 1000 + i + 500)
            return Monitor(w)
        return _f
    venv = DummyVecEnv([make(i) for i in range(a.n_envs)])
    venv.seed(seed)
    eval_envs = [TwapRelative(ExecutionEnv(a.market, list(eval_data), data=eval_data, **kw), a.action_range)
                 for _ in range(EVAL_BATCH)]
    model = PPO("MlpPolicy", venv, learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs,
                gamma=a.gamma, gae_lambda=a.gae, ent_coef=a.ent, clip_range=a.clip, seed=seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=list(a.net), log_std_init=a.log_std_init))
    fmts = ["csv"]
    try:
        import tensorboard  # noqa: F401
        fmts.append("tensorboard")
    except ImportError:
        pass
    model.set_logger(configure(str(run_dir), fmts))
    if warm:
        src_model = PPO.load(src_dir / "final_model.zip", device="cpu")
        warm_copy(model, src_model, src_names, tgt_names)
        r0, s0 = evaluate_model(model, eval_envs, episodes), evaluate_model(src_model, [TwapRelative(ExecutionEnv(
            a.market, list(eval_data), data=eval_data, **{k: v for k, v in kw_common.items()},
            use_hawkes=bool(src_cfg["env"].get("use_hawkes")), extra_features=src_cfg["env"].get("extra_features") or [],
            shuffle_features=src_cfg["env"].get("shuffle_features") or []), a.action_range) for _ in range(EVAL_BATCH)],
            episodes)
        gap = float(np.max(np.abs(r0.shortfall_bps.to_numpy() - s0.shortfall_bps.to_numpy())))
        warm["start_diff_vs_twap"], warm["max_gap_to_source_bps"] = paired(r0, twap_df)[0], gap
        print(f"  {name}: warm start from {warm['from_run']} (new inputs at zero: {warm['new_inputs_start_at_zero'] or 'none'}); "
              f"before training {warm['start_diff_vs_twap']:+.3f} vs TWAP, largest gap to the source model {gap:.1e} bps")
        if gap > 1e-6:
            sys.exit("warm start: the new model does not reproduce the source model at step 0 - stopped")
        with open(run_dir / "config.json", "w") as f:
            json.dump(dict(config, warm_start=warm), f, indent=2, default=float)
        del src_model
    t0 = time.time()
    cb = EvalHistory(eval_envs, episodes, a.eval_freq, run_dir, twap_df)
    model.learn(total_timesteps=a.timesteps, callback=cb)
    model.save(run_dir / "final_model")
    r = evaluate_model(model, eval_envs, episodes)
    r["twap_shortfall_bps"] = twap_df["shortfall_bps"].to_numpy()
    r.to_csv(run_dir / "eval_episodes.csv", index=False, float_format="%.6g")
    diff, t = paired(r, twap_df)
    hist = pd.DataFrame(cb.rows)
    best = hist.loc[hist.val_shortfall_mean.idxmin()]
    res = {"agent": AGENTS[agent], "seed": seed,
           "final_shortfall_mean": r.shortfall_bps.mean(), "final_shortfall_std": r.shortfall_bps.std(),
           "twap_shortfall_mean": twap_df.shortfall_bps.mean(), "final_diff_vs_twap": diff, "final_t": t,
           "final_first_half_share": r.first_half_share.mean(),
           "best_ckpt_diff_vs_twap_optimistic": best.val_minus_twap, "best_ckpt_timesteps": int(best.timesteps),
           "minutes": (time.time() - t0) / 60, "git_commit": commit,
           "warm_start_diff_vs_twap": warm["start_diff_vs_twap"] if warm else None}
    pd.Series(res).to_json(run_dir / "result.json")
    print(f"  {name}: final model {res['final_shortfall_mean']:.3f} bps vs TWAP {res['twap_shortfall_mean']:.3f} "
          f"(diff {diff:+.3f}, t {t:.2f}); best checkpoint {best.val_minus_twap:+.3f} at {int(best.timesteps):,} "
          f"(optimistic); {res['minutes']:.1f} min")
    return res


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Train PPO and Hawkes-PPO execution agents (tasks 6.1-6.3)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--agents", nargs="*", default=["base", "hawkes"], choices=list(AGENTS))
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: [seeds] in config.toml")
    ap.add_argument("--size-mult", type=float, default=2.0)
    ap.add_argument("--decision", type=int, default=10, help="seconds between decisions")
    ap.add_argument("--feature-horizon", type=int, default=None, choices=[1, 10],
                    help="default: 1 for decisions <= 2 s, else 10")
    ap.add_argument("--reward", default="vs_twap", choices=["vs_twap", "mtm"])
    ap.add_argument("--tag", default=None, help="results subfolder (default x<size>_d<decision>_<reward>)")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-freq", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=None, help="steps per env per update (default: 8 episodes)")
    ap.add_argument("--batch", type=int, default=None, help="minibatch (default: 1/16 of a rollout)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gae", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--log-std-init", type=float, default=-1.0)
    ap.add_argument("--net", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--limit-orders", action="store_true", help="2-D action: pace + share posted passively")
    ap.add_argument("--risk-lambda", type=float, default=0.0,
                    help="risk-adjusted shortfall: penalty per bps^2 of the inventory's step P&L (0 = risk-neutral)")
    ap.add_argument("--fill-model", default="proportional", choices=["proportional", "min"],
                    help="how cancellations at our price move us in the queue (see execution_env.py)")
    ap.add_argument("--maker-fee", type=float, default=0.0, help="bps on passive fills")
    ap.add_argument("--taker-fee", type=float, default=0.0, help="bps on market fills (agent and shadow TWAP)")
    ap.add_argument("--reaction", default="none", choices=["none", "count", "size"],
                    help="market reacts to our market orders through the fitted Hawkes kernel")
    ap.add_argument("--warm-start", default=None, metavar="TAG",
                    help="start every agent from the final model of --warm-from (same seed) in run TAG")
    ap.add_argument("--warm-from", default="base", choices=list(AGENTS) + ["same"],
                    help="source agent for --warm-start ('same': each agent from the same agent in the source run)")
    ap.add_argument("--action-range", type=float, default=4.0,
                    help="largest multiple of the TWAP rate the agent can sell per step (4 = original linear mapping; "
                         "larger values use a log-scaled mapping a -> M**a for a > 0)")
    ap.add_argument("--input-noise", type=float, default=0.0,
                    help="sd of Gaussian noise added to the extra inputs during training only (standardised units)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 20k steps, seed 0, 100 eval episodes")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = ev.load_config()
    c, gamma, episodes = load_calibration(a.market)
    n_ep_steps = c["horizon_sec"] // a.decision
    a.feature_horizon = a.feature_horizon or (1 if a.decision <= 2 else 10)
    a.n_steps = a.n_steps or 8 * n_ep_steps
    a.batch = a.batch or max(32, a.n_steps * a.n_envs // 16)
    if a.quick:
        a.timesteps, a.eval_freq, a.seeds = 20_000, 10_000, [0]
        a.tag = a.tag or "quick"
        episodes = episodes[:: max(1, len(episodes) // 100)]
    a.seeds = a.seeds if a.seeds is not None else list(cfg.get("seeds", {}).get("values", [0, 1, 2, 3, 4]))
    a.tag = a.tag or (f"x{a.size_mult:g}_d{a.decision}_{a.reward}" + ("_lim" if a.limit_orders else "")
                      + (f"_react{a.reaction}" if a.reaction != "none" else "")
                      + (f"_risk{a.risk_lambda:g}" if a.risk_lambda else "")
                      + (f"_ar{a.action_range:g}" if a.action_range != 4 else ""))
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    train_data = load_days(a.market, c["calibration_days"])
    eval_data = load_days(a.market, c["evaluation_days"])
    Q = a.size_mult * c["median_depth"]
    kw_common = dict(horizon=c["horizon_sec"], decision=a.decision, Q=Q, perm_impact_bps=gamma * Q, phi=0.0,
                     feature_horizon=a.feature_horizon)
    if a.limit_orders:
        kw_common.update(limit_orders=True, fill_model=a.fill_model)
    if a.risk_lambda:
        kw_common.update(risk_lambda=a.risk_lambda)
    if a.maker_fee or a.taker_fee:
        kw_common.update(maker_fee_bps=a.maker_fee, taker_fee_bps=a.taker_fee)
    if a.reaction != "none":
        # Hawkes kernel and mean order sizes from the TRAINING days only (shared by every environment)
        vol = {sd: sum(float(d[f"mkt_{sd}_vol"].sum()) for d in train_data.values()) for sd in ("buy", "sell")}
        cnt = {sd: sum(float(d[f"mkt_{sd}_n"].sum()) for d in train_data.values()) for sd in ("buy", "sell")}
        kw_common.update(reaction=a.reaction, reaction_model=load_reaction_model(a.market),
                         reaction_sizes=[vol["buy"] / cnt["buy"], vol["sell"] / cnt["sell"]])
    # feature scaling from the training days (all candidate features), shared by every environment
    extras_all = sorted(set(sum((agent_features(x, a.market)[1] for x in a.agents), [])))
    kw_common["stats"] = ExecutionEnv(a.market, list(train_data), data=train_data, use_hawkes=True,
                                      extra_features=extras_all, **kw_common).stats
    if a.warm_start:                                    # scale the source model's inputs exactly as it was trained
        src_stats = warm_source(a, a.seeds[0], a.agents[0])[1]["feature_stats"]
        kw_common["stats"].update({k: tuple(v) for k, v in src_stats.items()})
    print(f"{a.market}: train {len(c['calibration_days'])} days, evaluate on {len(episodes)} episodes "
          f"({c['evaluation_label']}); Q = {a.size_mult:g} x {c['median_depth']:.4g}; decision every {a.decision} s "
          f"({n_ep_steps} steps, {a.feature_horizon}-s features); reward {a.reward}; {a.timesteps:,} steps per run; "
          f"agents {[AGENTS[x] for x in a.agents]}; seeds {a.seeds}"
          + ("; limit orders" if a.limit_orders else "") + (f"; fees maker {a.maker_fee} / taker {a.taker_fee} bps"
                                                            if (a.maker_fee or a.taker_fee) else "")
          + (f"; risk-adjusted shortfall, lambda {a.risk_lambda:g} per bps^2" if a.risk_lambda else "")
          + (f"; WARM START from {a.warm_from} in {a.warm_start}" if a.warm_start else "")
          + (f"; input noise sd {a.input_noise:g} on extra inputs (training only)" if a.input_noise else "")
          + (f"; market reaction ({a.reaction}, mean order sizes {kw_common['reaction_sizes'][0]:.4g} / "
             f"{kw_common['reaction_sizes'][1]:.4g})" if a.reaction != "none" else ""))
    out_root = ROOT / "results" / "rl" / a.market / a.tag
    out_root.mkdir(parents=True, exist_ok=True)
    tw_envs = [TwapRelative(ExecutionEnv(a.market, list(eval_data), data=eval_data, use_hawkes=True, **kw_common),
                            a.action_range) for _ in range(EVAL_BATCH)]
    twap_df = twap(tw_envs, episodes)
    print(f"  TWAP on the same episodes: {twap_df.shortfall_bps.mean():.3f} bps")
    rows = []
    for seed in a.seeds:
        for agent in a.agents:
            rows.append(train_one(a, c, kw_common, episodes, train_data, eval_data, agent, seed, out_root, twap_df))
    s = pd.DataFrame(rows)
    f = out_root / "summary.csv"
    if f.exists():
        old = pd.read_csv(f)
        old = old[~old.set_index(["agent", "seed"]).index.isin(s.set_index(["agent", "seed"]).index)]
        s = pd.concat([old, s])
    s = s.sort_values(["agent", "seed"])
    s.to_csv(f, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"\n================ {a.market} {a.tag}: final models on the evaluation episodes ================")
    print(s.drop(columns=["git_commit"]).round(4).to_string(index=False))
    print("\nmean over seeds:")
    print(s.groupby("agent")[["final_shortfall_mean", "final_diff_vs_twap", "final_t", "final_first_half_share",
                              "best_ckpt_diff_vs_twap_optimistic"]].mean().round(4).to_string())
    print(f"\nRuns in {out_root}")


if __name__ == "__main__":
    main()
