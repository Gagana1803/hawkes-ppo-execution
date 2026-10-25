r"""
train_ppo.py  -  tracker tasks 6.1 (baseline PPO), 6.2 (Hawkes-PPO) and 6.3 (logging of every run).

The two agents are identical (same PPO, hyperparameters, training budget, seeds, days and environment)
except for the observation: PPO sees 7 features, Hawkes-PPO the same 7 plus the 2 Hawkes features.

Environment   execution_env.py with the decisions of Phases 4-5: order size Q = size_mult x median
              depth (training days), permanent impact from benchmarks.py, pure implementation-shortfall
              objective (phi = 0). Training uses the mark-to-market reward (same episode total, lower
              variance). Order size, feature scaling and impact all come from
              results\benchmarks\<market>_calibration.json, i.e. from the training days only.
Action        a in [-1, 1] scales the TWAP rate: this step sells m / (steps left) of the remaining
              inventory, with m = 1 + a for a < 0 (pause ... TWAP) and m = 1 + 3a for a > 0 (TWAP ... 4x).
              a = 0 is exactly TWAP, so an untrained agent starts from the benchmark.
Days          training on the calibration days; model selection (best checkpoint) on the evaluation
              episodes of benchmarks.py (validation days; BTC: pseudo-validation for now). The final
              comparison is on the test days in Phase 7.
Logged per run (results\rl\<market>\<tag>\<agent>_seed<k>\):
              config.json (all settings, git commit, package versions, days, Q), progress.csv (SB3 training
              log; TensorBoard too if installed), eval_history.csv, best_model.zip, final_model.zip,
              eval_episodes.csv (best model on every evaluation episode, with TWAP on the same episode).
              One row per run is added to results\rl\<market>\<tag>\summary.csv.

Run from the project folder (after benchmarks.py):
    pip install stable-baselines3
    python src\agents\train_ppo.py --market binance --quick              (2-minute smoke test)
    python src\agents\train_ppo.py --market binance                      (both agents, seeds 0-4, x2)
    python src\agents\train_ppo.py --market binance --size-mult 10       (robustness, tag x10)
    python src\agents\train_ppo.py --market iex --agents hawkes --seeds 0 1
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
from execution_env import ExecutionEnv  # noqa: E402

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
AGENTS = {"base": "PPO", "hawkes": "Hawkes-PPO"}


# ------------------------------------------------------------------ action ----
class TwapRelative(gym.ActionWrapper):
    """a in [-1, 1] -> fraction of remaining inventory = m / steps_left, m = 1+a (a<0) or 1+3a (a>0)."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

    def action(self, a):
        a = float(np.clip(np.asarray(a).reshape(-1)[0], -1.0, 1.0))
        m = 1 + a if a < 0 else 1 + 3 * a
        u = self.env.unwrapped
        return np.array([min(1.0, m / (u.n_steps - u.k))], dtype=np.float32)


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


def env_kwargs(c, gamma, size_mult, use_hawkes):
    Q = size_mult * c["median_depth"]
    return dict(use_hawkes=use_hawkes, horizon=c["horizon_sec"], decision=c["decision_sec"], Q=Q,
                stats={k: tuple(v) for k, v in c["feature_stats"].items()}, perm_impact_bps=gamma * Q, phi=0.0)


# ------------------------------------------------------------------ evaluation ----
def run_policy(env, episodes, act):
    """act(obs, env) -> raw env action (fraction of remaining). Returns per-episode shortfall etc."""
    rows = []
    u = env.unwrapped
    for day, start in episodes:
        obs, _ = env.reset(options={"day": day, "start": int(start)})
        done = False
        while not done:
            obs, _, done, _, info = env.step(act(obs, u))
        mid = 0.5 * (u.d["bid_px"][:, 0] + u.d["ask_px"][:, 0])
        drift = sum(q / u.Q * (u.arrival_mid - mid[u.i0 + k * u.decision]) / u.arrival_mid * 1e4 for k, q, _ in u.fills)
        rows.append({"day": day, "start": int(start), "shortfall_bps": info["shortfall_bps"], "drift_bps": drift,
                     "execution_bps": info["shortfall_bps"] - drift,
                     "first_half_share": sum(q for k, q, _ in u.fills if k < u.n_steps // 2) / u.Q})
    return pd.DataFrame(rows)


def evaluate_model(model, env, episodes):
    return run_policy(env, episodes, lambda obs, u: model.predict(obs, deterministic=True)[0])


def twap(env_raw, episodes):
    return run_policy(env_raw, episodes, lambda obs, u: np.array([1.0 / (u.n_steps - u.k)], np.float32))


class EvalHistory(BaseCallback):
    def __init__(self, eval_env, episodes, every, run_dir, twap_mean):
        super().__init__()
        self.eval_env, self.episodes, self.every, self.run_dir = eval_env, episodes, every, run_dir
        self.best, self.rows, self.next, self.twap_mean = np.inf, [], every, twap_mean

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self._evaluate()
        return True

    def _evaluate(self):
        r = evaluate_model(self.model, self.eval_env, self.episodes)
        m = float(r.shortfall_bps.mean())
        self.rows.append({"timesteps": self.num_timesteps, "val_shortfall_mean": m,
                          "val_minus_twap": m - self.twap_mean, "first_half_share": r.first_half_share.mean()})
        pd.DataFrame(self.rows).to_csv(self.run_dir / "eval_history.csv", index=False)
        self.logger.record("eval/val_shortfall_mean", m)
        self.logger.record("eval/val_minus_twap", m - self.twap_mean)
        if m < self.best:
            self.best = m
            self.model.save(self.run_dir / "best_model")

    def _on_training_end(self):
        if not self.rows or self.rows[-1]["timesteps"] != self.num_timesteps:
            self._evaluate()


# ------------------------------------------------------------------ one run ----
def train_one(a, c, gamma, episodes, train_data, eval_data, agent, seed, out_root, twap_df):
    name = f"{agent}_seed{seed}"
    run_dir = out_root / name
    if (run_dir / "eval_episodes.csv").exists() and not a.force:
        print(f"  {name}: already done (use --force to retrain)")
        return pd.read_json(run_dir / "result.json", typ="series").to_dict()
    run_dir.mkdir(parents=True, exist_ok=True)
    kw = env_kwargs(c, gamma, a.size_mult, agent == "hawkes")
    commit, dirty = git_info()
    config = {"agent": AGENTS[agent], "seed": seed, "market": a.market, "tag": a.tag, "size_mult": a.size_mult,
              "timesteps": a.timesteps, "n_envs": a.n_envs, "reward_mode": "mtm", "action": "TWAP-relative, m in [0, 4]",
              "ppo": dict(learning_rate=a.lr, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs, gamma=a.gamma,
                          gae_lambda=a.gae, ent_coef=a.ent, clip_range=a.clip, log_std_init=a.log_std_init, net=a.net),
              "env": {k: v for k, v in kw.items() if k != "stats"}, "feature_stats": kw["stats"],
              "train_days": c["calibration_days"], "eval_days": c["evaluation_days"], "eval_label": c["evaluation_label"],
              "n_eval_episodes": len(episodes), "git_commit": commit, "git_src_uncommitted_changes": dirty,
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                           "stable_baselines3": __import__("stable_baselines3").__version__, "gymnasium": gym.__version__},
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, default=float)

    def make(i):
        def _f():
            e = ExecutionEnv(a.market, list(train_data), data=train_data, seed=seed * 1000 + i, reward_mode="mtm", **kw)
            return Monitor(TwapRelative(e))
        return _f
    venv = DummyVecEnv([make(i) for i in range(a.n_envs)])
    venv.seed(seed)
    eval_env = TwapRelative(ExecutionEnv(a.market, list(eval_data), data=eval_data, **kw))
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
    t0 = time.time()
    cb = EvalHistory(eval_env, episodes, a.eval_freq, run_dir, float(twap_df.shortfall_bps.mean()))
    model.learn(total_timesteps=a.timesteps, callback=cb)
    model.save(run_dir / "final_model")
    best = PPO.load(run_dir / "best_model", device="cpu")
    r = evaluate_model(best, eval_env, episodes)
    r["twap_shortfall_bps"] = twap_df["shortfall_bps"].to_numpy()
    r.to_csv(run_dir / "eval_episodes.csv", index=False, float_format="%.6g")
    d = r.shortfall_bps - r.twap_shortfall_bps
    hist = pd.DataFrame(cb.rows)
    res = {"agent": AGENTS[agent], "seed": seed, "best_timesteps": int(hist.loc[hist.val_shortfall_mean.idxmin(), "timesteps"]),
           "val_shortfall_mean": r.shortfall_bps.mean(), "val_shortfall_std": r.shortfall_bps.std(),
           "twap_shortfall_mean": r.twap_shortfall_bps.mean(), "diff_vs_twap": d.mean(),
           "diff_t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else np.nan,
           "first_half_share": r.first_half_share.mean(), "minutes": (time.time() - t0) / 60, "git_commit": commit}
    pd.Series(res).to_json(run_dir / "result.json")
    print(f"  {name}: validation shortfall {res['val_shortfall_mean']:.3f} bps vs TWAP {res['twap_shortfall_mean']:.3f} "
          f"(diff {res['diff_vs_twap']:+.3f}, t {res['diff_t']:.2f}), best at {res['best_timesteps']:,} steps, "
          f"{res['minutes']:.1f} min")
    return res


# ------------------------------------------------------------------ main ----
def main():
    ap = argparse.ArgumentParser(description="Train PPO and Hawkes-PPO execution agents (tasks 6.1-6.3)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--agents", nargs="*", default=["base", "hawkes"], choices=list(AGENTS))
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: [seeds] in config.toml")
    ap.add_argument("--size-mult", type=float, default=2.0)
    ap.add_argument("--tag", default=None, help="results subfolder (default x<size-mult>)")
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--eval-freq", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-steps", type=int, default=480, help="steps per environment per update (8 episodes)")
    ap.add_argument("--batch", type=int, default=240)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--gae", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--log-std-init", type=float, default=-1.0)
    ap.add_argument("--net", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--quick", action="store_true", help="smoke test: 20k steps, seed 0, 100 eval episodes")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = ev.load_config()
    if a.quick:
        a.timesteps, a.eval_freq, a.seeds = 20_000, 10_000, [0]
        a.tag = a.tag or "quick"
    a.seeds = a.seeds if a.seeds is not None else list(cfg.get("seeds", {}).get("values", [0, 1, 2, 3, 4]))
    a.tag = a.tag or f"x{a.size_mult:g}"
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    c, gamma, episodes = load_calibration(a.market)
    if a.quick:
        episodes = episodes[:: max(1, len(episodes) // 100)]
    print(f"{a.market}: train {len(c['calibration_days'])} days, select on {len(episodes)} episodes "
          f"({c['evaluation_label']}); Q = {a.size_mult:g} x {c['median_depth']:.4g}; "
          f"{a.timesteps:,} steps per run; agents {[AGENTS[x] for x in a.agents]}; seeds {a.seeds}")
    train_data = load_days(a.market, c["calibration_days"])
    eval_data = load_days(a.market, c["evaluation_days"])
    out_root = ROOT / "results" / "rl" / a.market / a.tag
    out_root.mkdir(parents=True, exist_ok=True)
    tw_env = ExecutionEnv(a.market, list(eval_data), data=eval_data, **env_kwargs(c, gamma, a.size_mult, True))
    twap_df = twap(tw_env, episodes)
    print(f"  TWAP on the same episodes: {twap_df.shortfall_bps.mean():.3f} bps")
    rows = []
    for seed in a.seeds:
        for agent in a.agents:
            rows.append(train_one(a, c, gamma, episodes, train_data, eval_data, agent, seed, out_root, twap_df))
    s = pd.DataFrame(rows)
    f = out_root / "summary.csv"
    if f.exists():
        old = pd.read_csv(f)
        old = old[~old.set_index(["agent", "seed"]).index.isin(s.set_index(["agent", "seed"]).index)]
        s = pd.concat([old, s])
    s = s.sort_values(["agent", "seed"])
    s.to_csv(f, index=False)
    pd.set_option("display.width", 200)
    print(f"\n================ {a.market} {a.tag}: validation results (model selection set, not the test) ================")
    print(s.round(4).to_string(index=False))
    print("\nmean over seeds:")
    print(s.groupby("agent")[["val_shortfall_mean", "diff_vs_twap", "diff_t", "first_half_share"]].mean().round(4).to_string())
    print(f"\nRuns in {out_root}")


if __name__ == "__main__":
    main()
