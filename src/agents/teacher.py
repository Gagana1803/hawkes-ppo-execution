r"""
teacher.py  -  a Hawkes-informed teacher for the RL execution agent (policy pretraining by imitation).

Idea. Reinforcement learning has to discover from a very noisy reward how to use a volatility forecast; that is the
learning cost. A teacher that already uses the forecast through a known formula can SHOW it: the student network is
first trained, by supervised learning (low noise), to copy the teacher's decisions, and only then fine-tuned with RL
(train_ppo.py --warm-start <this tag> --warm-from same). The question is whether the student keeps the teacher's
risk schedule and adds RL's price timing, and whether a student taught with the Hawkes forecast beats students
taught with the standard forecast or with the shuffled-Hawkes placebo.

Teachers (adaptive_ac.py, risk aversion --lam):        Students (train_ppo.py agents; inputs = 7 standard + ...)
    const   Almgren-Chriss, constant volatility           stu_const    nothing more
    base    adaptive, standard volatility forecast        stu_base     log forecasts lrv_base_10/60/300
    hawkes  adaptive, Hawkes volatility forecast          stu_hawkes   log forecasts lrv_hawkes_10/60/300
    hshuf   adaptive, shuffled-Hawkes placebo             stu_hshuf    log forecasts lrv_hshuf_10/60/300
Each student sees exactly the forecasts its teacher uses (on the teacher's level: rvf x level factor, in logs).

Steps
  --prepare      writes the log forecast columns lrv_<src>_<h> into every environment file (after risk_horizons.py)
  (default)      for every student: the teacher acts on --episodes random training-day episodes in the student's
                 environment (TWAP-relative action with --action-range, log-scaled, so the teacher's fast early selling
                 can be expressed); the network is trained to output the teacher's action (actor) and the reward
                 still to come under the teacher (critic), on training days only; the result is saved as a run of
                 tag --tag in the format of train_ppo.py (final_model.zip, config.json), one per seed.
The imitation-only students can be evaluated directly (evaluate.py --tag <tag> --teachers) and are the warm-start
sources for the RL fine-tuning.

Run from the project folder (after risk_horizons.py):
    python src\agents\teacher.py --market binance --prepare
    python src\agents\teacher.py --market binance --seeds 0 1 2 3 4 --tag v7_bc
    python src\agents\train_ppo.py --market binance --decision 10 --agents stu_const stu_base stu_hawkes stu_hshuf
           --seeds 0 1 2 3 4 --risk-lambda 0.02 --action-range 30 --warm-start v7_bc --warm-from same
           --timesteps 500000 --lr 1e-4 --tag v7_teacher
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "eval", "benchmarks"):
    sys.path.insert(0, str(HERE.parent / sub))
sys.path.insert(0, str(HERE))
import train_ppo as T  # noqa: E402
from train_ppo import ExecutionEnv, TwapRelative, PPO, torch, ev  # noqa: E402
from adaptive_ac import adaptive_policy  # noqa: E402

ROOT = ev.ROOT
SRCS = ("base", "hawkes", "hshuf")
HORIZONS = (10, 60, 300)
TEACHER_OF = {"stu_const": "const", "stu_base": "base", "stu_hawkes": "hawkes", "stu_hshuf": "hshuf"}


def safe_replace(src, dst, tries=30):
    import gc
    for k in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if k == tries - 1:
                raise
            gc.collect()
            time.sleep(1.0)


def levels(market, cal):
    """Level factor of every forecast (calibration variance / training-day mean of the forecast), as adaptive_ac.py."""
    with open(ROOT / "results" / "signal" / f"{market}_risk_horizons.json") as f:
        tm = json.load(f)["train_mean"]
    sigma2 = cal["sigma_bps_per_sqrt_sec"] ** 2
    return sigma2, {s: {int(h): sigma2 / (tm[h]["realised"] if s == "oracle" else tm[h][s]) for h in tm}
                    for s in SRCS + ("oracle",)}


def prepare(market, cal):
    sigma2, scale = levels(market, cal)
    folder = ROOT / "data" / "processed" / "env" / market
    files = sorted(q for q in folder.glob("*.npz") if not q.stem.endswith("_tmp"))
    n = 0
    for p in files:
        z = dict(np.load(p))
        if "rvf_base_10" not in z:
            print(f"  {p.stem}: no forecast columns - run risk_horizons.py first; skipped")
            continue
        for s in SRCS:
            for h in HORIZONS:
                z[f"lrv_{s}_{h}"] = np.log(np.maximum(z[f"rvf_{s}_{h}"].astype(float) * scale[s][h], 1e-12)).astype(np.float32)
        tmp = p.with_name(p.stem + "_tmp.npz")
        np.savez_compressed(tmp, **z)
        safe_replace(tmp, p)
        n += 1
    print(f"log forecast columns lrv_<src>_<h> written to {n} environment files")


def to_raw(frac, n_left, M):
    """Inverse of the TWAP-relative mapping: fraction of the remaining inventory -> raw action a in [-1, 1]."""
    m = frac * n_left
    if m >= 1.0:
        return min(1.0, float(np.log(m) / np.log(M))), m > M + 1e-9
    return max(-1.0, m - 1.0), False


def demonstrations(env, teacher, n_episodes, M, rng):
    """Teacher acts in the (wrapped) student environment. Returns obs, raw teacher actions, reward-to-go, clip share."""
    O, A, G = [], [], []
    clipped, steps = 0, 0
    u = env.unwrapped
    for _ in range(n_episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)))
        ep_o, ep_a, ep_r = [], [], []
        done = False
        while not done:
            f = float(teacher(None, [u])[0])
            a, c = to_raw(f, u.n_steps - u.k, M)
            clipped += c
            steps += 1
            ep_o.append(obs)
            ep_a.append(a)
            obs, r, done, _, _ = env.step(np.array([a], np.float32))
            ep_r.append(r)
        g = np.cumsum(ep_r[::-1])[::-1]
        O += ep_o
        A += ep_a
        G += list(g)
    return np.asarray(O, np.float32), np.asarray(A, np.float32)[:, None], np.asarray(G, np.float32)[:, None], clipped / steps


def fit(model, O, A, G, epochs, lr, seed, log_std):
    """Supervised pretraining: actor mean -> teacher action, critic -> reward still to come under the teacher."""
    pol = model.policy
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(O))
    n_val = len(O) // 10
    va, tr = idx[:n_val], idx[n_val:]
    o, a, g = (torch.as_tensor(x) for x in (O, A, G))
    g_sd = float(g[tr].std()) or 1.0
    opt = torch.optim.Adam([p for n_, p in pol.named_parameters() if n_ != "log_std"], lr=lr)

    def heads(x):
        feat = pol.extract_features(x)
        if isinstance(feat, tuple):
            lat_pi, lat_vf = pol.mlp_extractor.forward_actor(feat[0]), pol.mlp_extractor.forward_critic(feat[1])
        else:
            lat_pi, lat_vf = pol.mlp_extractor(feat)
        return pol.action_net(lat_pi), pol.value_net(lat_vf)

    for _ in range(epochs):
        perm = rng.permutation(tr)
        for b in range(0, len(perm), 2048):
            j = torch.as_tensor(perm[b:b + 2048])
            mu, v = heads(o[j])
            loss = ((mu - a[j]) ** 2).mean() + 0.5 * (((v - g[j]) / g_sd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pol.log_std.data.fill_(log_std)
        mu, v = heads(o[torch.as_tensor(va)])
        r2a = 1 - float(((mu - a[va]) ** 2).sum() / ((a[va] - a[va].mean()) ** 2).sum())
        r2v = 1 - float(((v - g[va]) ** 2).sum() / ((g[va] - g[va].mean()) ** 2).sum())
    return r2a, r2v


def main():
    ap = argparse.ArgumentParser(description="Hawkes-informed teacher: imitation pretraining of the execution agent")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--prepare", action="store_true", help="only write the log forecast columns into the env files")
    ap.add_argument("--agents", nargs="*", default=list(TEACHER_OF), choices=list(TEACHER_OF))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lam", type=float, default=0.02, help="risk aversion of teachers and students (per bps^2)")
    ap.add_argument("--action-range", type=float, default=30.0)
    ap.add_argument("--episodes", type=int, default=4000, help="teacher demonstrations (random training-day episodes)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-std", type=float, default=-1.5, help="exploration noise kept for the RL fine-tuning")
    ap.add_argument("--net", type=int, nargs="*", default=[64, 64])
    ap.add_argument("--decision", type=int, default=10)
    ap.add_argument("--size-mult", type=float, default=2.0)
    ap.add_argument("--tag", default="v7_bc")
    a = ap.parse_args()
    c, gamma, episodes = T.load_calibration(a.market)
    if a.prepare:
        prepare(a.market, c)
        return
    sigma2, scale = levels(a.market, c)
    eta = max(c["temporary_impact"]["eta_bps"], 1e-9)
    train_data = T.load_days(a.market, c["calibration_days"])
    if "lrv_base_10" not in next(iter(train_data.values())):
        sys.exit("log forecast columns missing - run: python src\\agents\\teacher.py --market binance --prepare")
    Q = a.size_mult * c["median_depth"]
    kw_common = dict(horizon=c["horizon_sec"], decision=a.decision, Q=Q, perm_impact_bps=gamma * Q, phi=0.0,
                     feature_horizon=10, risk_lambda=a.lam)
    extras_all = sorted(set(sum((T.agent_features(x, a.market)[1] for x in a.agents), [])))
    kw_common["stats"] = ExecutionEnv(a.market, list(train_data), data=train_data, use_hawkes=True,
                                      extra_features=extras_all, **kw_common).stats
    out_root = ROOT / "results" / "rl" / a.market / a.tag
    out_root.mkdir(parents=True, exist_ok=True)
    commit, dirty = T.git_info()
    print(f"{a.market}: teachers at lambda {a.lam:g}, action range {a.action_range:g}x TWAP; {a.episodes:,} demonstration "
          f"episodes per teacher on {len(train_data)} training days; students {a.agents}; seeds {a.seeds}")
    rows = []
    for agent in a.agents:
        src = TEACHER_OF[agent]
        uh, extra, shuf = T.agent_features(agent, a.market)
        kw = dict(kw_common, use_hawkes=uh, extra_features=extra, shuffle_features=shuf)
        env = TwapRelative(ExecutionEnv(a.market, list(train_data), data=train_data, seed=12345, **kw), a.action_range)
        teacher = adaptive_policy(src, a.lam, eta, sigma2, scale)
        t0 = time.time()
        O, A, G, clip = demonstrations(env, teacher, a.episodes, a.action_range, np.random.default_rng(777))
        print(f"  {agent}: {len(O):,} teacher decisions ({time.time() - t0:.0f}s); actions beyond the range (clipped) "
              f"{100 * clip:.2f}%")
        for seed in a.seeds:
            run_dir = out_root / f"{agent}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            venv = T.DummyVecEnv([lambda: T.Monitor(TwapRelative(ExecutionEnv(a.market, list(train_data), data=train_data,
                                                                              seed=seed, **kw), a.action_range))])
            model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0,
                        policy_kwargs=dict(net_arch=list(a.net), log_std_init=a.log_std))
            r2a, r2v = fit(model, O, A, G, a.epochs, a.lr, seed, a.log_std)
            model.save(run_dir / "final_model")
            config = {"agent": T.AGENTS[agent], "seed": seed, "market": a.market, "tag": a.tag,
                      "size_mult": a.size_mult, "timesteps": 0, "reward_mode": "vs_twap",
                      "action": f"TWAP-relative, m in [0, {a.action_range:g}]", "action_range": a.action_range,
                      "ppo": {"net": a.net, "log_std_init": a.log_std},
                      "env": {k: v for k, v in kw.items() if k != "stats"}, "feature_stats": kw["stats"],
                      "train_days": c["calibration_days"], "eval_days": c["evaluation_days"],
                      "teacher": {"source": src, "lambda": a.lam, "demonstration_decisions": len(O),
                                  "clipped_share": clip, "epochs": a.epochs, "lr": a.lr,
                                  "holdout_R2_actor": r2a, "holdout_R2_critic": r2v},
                      "reported_model": "imitation only (no RL)", "git_commit": commit,
                      "git_src_uncommitted_changes": dirty, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(run_dir / "config.json", "w") as f:
                json.dump(config, f, indent=2, default=float)
            rows.append({"agent": T.AGENTS[agent], "seed": seed, "R2_actor_%": 100 * r2a, "R2_critic_%": 100 * r2v})
            print(f"    seed {seed}: copies the teacher with R2 {100 * r2a:.1f}% (held-out decisions); critic R2 "
                  f"{100 * r2v:.1f}%")
    pd.DataFrame(rows).to_csv(out_root / "imitation_fit.csv", index=False)
    print(f"\nImitation-only students in {out_root}. Next: evaluate.py --tag {a.tag} --teachers, then the RL fine-tuning "
          f"with train_ppo.py --warm-start {a.tag} --warm-from same")


if __name__ == "__main__":
    main()
