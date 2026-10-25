"""tests/test_execution_env.py - checks execution_env.py on a hand-built book with known answers.
Run from the project folder:  python tests\\test_execution_env.py"""
import sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "env")); sys.path.insert(0, str(ROOT / "src" / "data"))
from execution_env import ExecutionEnv

tmp = Path(tempfile.mkdtemp())
n = 3000
t = np.arange(60.0, 60.0 + n)
bid_px = np.tile(100.00 - 0.01 * np.arange(10), (n, 1)); ask_px = np.tile(100.01 + 0.01 * np.arange(10), (n, 1))
sz = np.full((n, 10), 10.0, np.float32)
rng = np.random.default_rng(0)
feats = {c: rng.normal(size=n).astype(np.float32) for c in ["spread_bps", "qimb", "ofi_10", "tfi_10", "ret_10", "hawkes_net_10", "hawkes_imb",
                                                            "ofi_1", "tfi_1", "ret_1", "hawkes_net_1"]}
np.savez_compressed(tmp / "2026-01-01.npz", t_sec=t, bid_px=bid_px, bid_sz=sz, ask_px=ask_px, ask_sz=sz,
                    fresh=np.ones(n, np.int8), mid=np.full(n, 100.005, np.float32), **feats)
ok = True
def check(name, cond, extra=""):
    global ok; ok &= bool(cond); print(f"[{'OK ' if cond else 'BAD'}] {name} {extra}")

mid = 100.005
# Q = size_mult x median depth (100 per side) -> size_mult 0.05 gives Q = 5 (fits inside level 1)
env = ExecutionEnv("x", ["2026-01-01"], size_mult=0.05, data_dir=tmp, seed=1)
check("parent order size Q", abs(env.Q - 5) < 1e-9, f"(Q={env.Q})")
env.reset(options={"start": 0}); _, r, *_ = env.step([1.0])
check("small order costs exactly half the spread", abs(-r - 0.005 / mid * 1e4) < 1e-9, f"({-r:.5f} bps)")

# sweep: Q = 25 sold at once -> 10@100.00 + 10@99.99 + 5@99.98
env = ExecutionEnv("x", ["2026-01-01"], size_mult=0.25, data_dir=tmp)
env.reset(options={"start": 0}); _, r, *_ = env.step([1.0])
avg = (10 * 100.00 + 10 * 99.99 + 5 * 99.98) / 25
check("walking the book", abs(-r - (mid - avg) / mid * 1e4) < 1e-9, f"(avg {avg:.4f}, cost {-r:.4f} bps)")

# resilience: sell 10 now (empties level 1), half-life 30 s, next decision 30 s later -> level 1 has 5 left
env = ExecutionEnv("x", ["2026-01-01"], size_mult=0.2, decision=30, horizon=600, resilience_half_life=30.0, data_dir=tmp)
env.reset(options={"start": 0}); env.step([0.5])            # sells 10 of Q=20
_, r2, *_ = env.step([1.0])                                   # sells remaining 10 thirty seconds later
avg2 = (5 * 100.00 + 5 * 99.99) / 10
check("taken liquidity recovers with the half-life", abs(-r2 - (mid - avg2) / mid * 1e4 * 10 / 20) < 1e-9, f"({-r2:.5f} bps)")

# beyond displayed depth: Q = 150 > 100 displayed -> 50 filled 50 bps beyond the 10th level
env = ExecutionEnv("x", ["2026-01-01"], size_mult=1.5, exhaust_penalty_bps=50, data_dir=tmp)
env.reset(options={"start": 0}); _, r, *_ = env.step([1.0])
cash = sum(10 * (100.00 - 0.01 * L) for L in range(10)) + 50 * 99.91 * (1 - 50 / 1e4)
check("depth exhaustion penalty", abs(-r - (mid - cash / 150) / mid * 1e4) < 1e-9, f"({-r:.3f} bps)")
for _ in range(env.n_steps - 1):
    *_, info = env.step([1.0])
check("share filled beyond displayed depth reported", abs(info["beyond_depth_share"] - 50 / 150) < 1e-12)
check("fixed Q for held-out days", ExecutionEnv("x", ["2026-01-01"], Q=7.0, data_dir=tmp).Q == 7.0)

# full episode: TWAP-like policy finishes the order; return = minus total shortfall; market impact monotone
for mult in (0.5, 2.0, 6.0):
    env = ExecutionEnv("x", ["2026-01-01"], size_mult=mult, data_dir=tmp)
    obs, _ = env.reset(seed=3); total, done = 0.0, False
    while not done:
        k = env.k; obs, r, done, _, info = env.step([1.0 / (env.n_steps - k)])
        total += r
    check(f"episode completes (size x{mult})", abs(env.inventory) < 1e-9 and abs(total - env.episode_return_bps()) < 1e-9,
          f"(shortfall {info['shortfall_bps']:.3f} bps)")
    if mult == 0.5: s_small = info["shortfall_bps"]
    if mult == 2.0: s_mid = info["shortfall_bps"]
    if mult == 6.0: s_big = info["shortfall_bps"]
check("bigger orders cost more", s_big > s_small, f"({s_small:.3f} < {s_big:.3f})")

# dumping everything at once costs more than spreading it (resilience)
env = ExecutionEnv("x", ["2026-01-01"], size_mult=2.0, data_dir=tmp)
env.reset(options={"start": 0}); _, r_dump, *_ = env.step([1.0])
check("immediate dump worse than TWAP", -r_dump > s_small, f"(dump {-r_dump:.3f} bps)")

# permanent impact: adds exactly perm/2 (scaled by price/mid) to every schedule, so rankings are unchanged
perm = 10.0
expected = 0.005 / mid * 1e4 + 100.00 / mid * perm / 2
costs = {}
for name, pol in {"dump": lambda k, n: 1.0, "twap": lambda k, n: 1.0 / (n - k),
                  "front-loaded": lambda k, n: 0.5 if k < 5 else 1.0 / (n - k)}.items():
    env = ExecutionEnv("x", ["2026-01-01"], size_mult=0.05, perm_impact_bps=perm, data_dir=tmp)
    env.reset(options={"start": 0}); done = False
    while not done:
        _, _, done, _, info = env.step([pol(env.k, env.n_steps)])
    costs[name] = info["shortfall_bps"]
check("permanent impact = half-spread + perm/2 for every schedule",
      all(abs(c - expected) < 1e-9 for c in costs.values()), "(" + ", ".join(f"{k} {v:.4f}" for k, v in costs.items()) + " bps)")
env = ExecutionEnv("x", ["2026-01-01"], size_mult=2.0, perm_impact_bps=perm, data_dir=tmp)
obs, _ = env.reset(seed=3); done = False
while not done:
    _, _, done, _, info = env.step([1.0 / (env.n_steps - env.k)])
check("permanent impact raises the cost of a large order", info["shortfall_bps"] > s_mid, f"({s_mid:.3f} -> {info['shortfall_bps']:.3f} bps)")

# mark-to-market reward: same episode sum as the implementation-shortfall reward, on a moving market
tmp2 = Path(tempfile.mkdtemp())
drift = np.cumsum(rng.normal(0, 0.01, n))
np.savez_compressed(tmp2 / "2026-01-02.npz", t_sec=t, bid_px=bid_px + drift[:, None], bid_sz=sz, ask_px=ask_px + drift[:, None],
                    ask_sz=sz, fresh=np.ones(n, np.int8), mid=np.full(n, 100.005, np.float32), **feats)
sums = {}
for mode in ("is", "mtm"):
    env = ExecutionEnv("x", ["2026-01-02"], size_mult=3.0, perm_impact_bps=2.0, reward_mode=mode, data_dir=tmp2)
    env.reset(options={"start": 100}); total, done, k = 0.0, False, 0
    while not done:
        _, r, done, _, info = env.step([[0.3, 0.0, 0.1, 0.5][k % 4]]); total += r; k += 1
    sums[mode] = (total, info["shortfall_bps"])
check("mark-to-market reward sums to minus the shortfall", abs(sums["mtm"][0] + sums["mtm"][1]) < 1e-9
      and abs(sums["mtm"][1] - sums["is"][1]) < 1e-9, f"({sums['mtm'][0]:.6f} vs {-sums['is'][1]:.6f})")
# reward relative to a shadow TWAP: episode sum = TWAP shortfall - agent shortfall (same prices)
env = ExecutionEnv("x", ["2026-01-02"], size_mult=3.0, perm_impact_bps=2.0, reward_mode="vs_twap", data_dir=tmp2)
env.reset(options={"start": 100}); total, done, k = 0.0, False, 0
while not done:
    _, r, done, _, info = env.step([[0.3, 0.0, 0.1, 0.5][k % 4]]); total += r; k += 1
tw = ExecutionEnv("x", ["2026-01-02"], size_mult=3.0, perm_impact_bps=2.0, data_dir=tmp2)
tw.reset(options={"start": 100}); done = False
while not done:
    _, _, done, _, tinfo = tw.step([1.0 / (tw.n_steps - tw.k)])
check("vs-TWAP reward sums to TWAP shortfall minus agent shortfall",
      abs(total - (tinfo["shortfall_bps"] - info["shortfall_bps"])) < 1e-9, f"({total:.6f})")
env = ExecutionEnv("x", ["2026-01-02"], size_mult=3.0, reward_mode="vs_twap", data_dir=tmp2)
env.reset(options={"start": 100}); total, done = 0.0, False
while not done:
    _, r, done, _, _ = env.step([1.0 / (env.n_steps - env.k)]); total += r
check("vs-TWAP reward is zero when the agent trades exactly TWAP", abs(total) < 1e-9, f"({total:.2e})")
e1h = ExecutionEnv("x", ["2026-01-01"], use_hawkes=True, feature_horizon=1, data_dir=tmp)
check("1-second features", e1h.feat_names == ["spread_bps", "qimb", "ofi_1", "tfi_1", "ret_1", "hawkes_net_1", "hawkes_imb"])
shared = {"2026-01-01": dict(np.load(tmp / "2026-01-01.npz"))}
ea, eb = ExecutionEnv("x", ["2026-01-01"], data=shared), ExecutionEnv("x", ["2026-01-01"], data=shared)
check("environments can share one copy of the data", ea.data["2026-01-01"] is eb.data["2026-01-01"])

# observation: Hawkes features only when use_hawkes=True
e0 = ExecutionEnv("x", ["2026-01-01"], use_hawkes=False, data_dir=tmp); e1 = ExecutionEnv("x", ["2026-01-01"], use_hawkes=True, data_dir=tmp)
check("observation sizes 7 / 9", e0.observation_space.shape[0] == 7 and e1.observation_space.shape[0] == 9)
try:
    from gymnasium.utils.env_checker import check_env
    check_env(e1, skip_render_check=True); check("gymnasium env_checker", True)
except Exception as ex:
    check("gymnasium env_checker", False, repr(ex))
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
