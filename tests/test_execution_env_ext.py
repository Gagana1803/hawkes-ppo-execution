"""tests/test_execution_env_ext.py - checks the 31 October extensions of execution_env.py (limit orders, fees,
market reaction) on a hand-built book with known answers.  Run from the project folder:
    python tests\\test_execution_env_ext.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "env"))
sys.path.insert(0, str(ROOT / "src" / "data"))
from execution_env import ExecutionEnv, reaction_matrices  # noqa: E402

ok = True


def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(f"[{'OK ' if cond else 'BAD'}] {name} {extra}")


def make_day(tmp, name, n=3000, buy_flow=0.0, sell_flow=0.0, edit=None):
    t = np.arange(60.0, 60.0 + n)
    bid_px = np.tile(100.00 - 0.01 * np.arange(10), (n, 1))
    ask_px = np.tile(100.01 + 0.01 * np.arange(10), (n, 1))
    bid_sz = np.full((n, 10), 10.0, np.float32)
    ask_sz = np.full((n, 10), 10.0, np.float32)
    feats = {c: np.zeros(n, np.float32) for c in ["spread_bps", "qimb", "ofi_10", "tfi_10", "ret_10", "hawkes_net_10",
                                                  "hawkes_imb", "ofi_1", "tfi_1", "ret_1", "hawkes_net_1"]}
    flow = {"mkt_buy_vol": np.full(n, buy_flow, np.float32), "mkt_sell_vol": np.full(n, sell_flow, np.float32),
            "mkt_buy_n": np.full(n, 1.0 if buy_flow else 0.0, np.float32),
            "mkt_sell_n": np.full(n, 1.0 if sell_flow else 0.0, np.float32)}
    arrs = dict(t_sec=t, bid_px=bid_px, bid_sz=bid_sz, ask_px=ask_px, ask_sz=ask_sz, fresh=np.ones(n, np.int8),
                mid=np.full(n, 100.005, np.float32), **feats, **flow)
    if edit:
        edit(arrs)
    np.savez_compressed(tmp / f"{name}.npz", **arrs)


tmp = Path(tempfile.mkdtemp())
mid = 100.005
bps = lambda px: (px - mid) / mid * 1e4

# 1. passive fill after the queue ahead: queue 10 at 100.01, buy flow 5 per second -> 2 s to clear the queue,
#    then 5 per second fills us; post 3 -> filled in the 3rd second at 100.01
make_day(tmp, "2026-01-01", buy_flow=5.0)
env = ExecutionEnv("x", ["2026-01-01"], Q=10.0, decision=10, limit_orders=True, data_dir=tmp)
env.reset(options={"start": 0})
out = env._passive(3.0, 0)
check("passive: queue ahead first, then us", len(out) == 1 and abs(out[0][0] - 3) < 1e-12 and out[0][2] == 3
      and abs(out[0][1] - 100.01) < 1e-12, f"{out}")
out = env._passive(20.0, 0)
filled = sum(q for q, _, _ in out)
check("passive: 10 s x 5 per second minus queue 10 = 40 available, 20 posted -> all 20 filled", abs(filled - 20) < 1e-9,
      f"(filled {filled})")

# 2. no flow -> nothing fills; the step leaves the inventory untouched; the last step sells everything at market
make_day(tmp, "2026-01-02", buy_flow=0.0)
env = ExecutionEnv("x", ["2026-01-02"], Q=5.0, decision=10, limit_orders=True, data_dir=tmp)
env.reset(options={"start": 0})
env.step([0.5, 1.0])
check("passive: unfilled order is cancelled, inventory unchanged", abs(env.inventory - 5.0) < 1e-12)
for _ in range(env.n_steps - 2):
    env.step([0.0, 0.0])
*_, done, _, info = env.step([0.0, 1.0])
check("last step completes the order with a market order", done and abs(env.inventory) < 1e-12
      and abs(info["shortfall_bps"] + bps(100.00)) < 1e-9, f"({info['shortfall_bps']:.4f} bps)")


# 3. trade-through: the best bid rises to our ask price in second 4 -> filled completely there
def through(a):
    a["bid_px"][4:] = np.tile(100.01 - 0.01 * np.arange(10), (len(a["bid_px"]) - 4, 1))
    a["ask_px"][4:] = np.tile(100.02 + 0.01 * np.arange(10), (len(a["ask_px"]) - 4, 1))


make_day(tmp, "2026-01-03", buy_flow=0.0, edit=through)
env = ExecutionEnv("x", ["2026-01-03"], Q=10.0, decision=10, limit_orders=True, data_dir=tmp)
env.reset(options={"start": 0})
out = env._passive(7.0, 0)
check("passive: other side reaches our price -> full fill", len(out) == 1 and out[0][2] == 4 and abs(out[0][0] - 7) < 1e-12,
      f"{out}")


# 4. a better-priced level appears below ours (100.005, size 4): flow 5 per second takes it first
def better(a):
    a["ask_px"][1:, :] = np.tile(np.r_[100.005, 100.01 + 0.01 * np.arange(9)], (len(a["ask_px"]) - 1, 1))
    a["ask_sz"][1:, :] = np.r_[4.0, np.full(9, 10.0)].astype(np.float32)


make_day(tmp, "2026-01-04", buy_flow=5.0, edit=better)
env = ExecutionEnv("x", ["2026-01-04"], Q=10.0, decision=10, limit_orders=True, data_dir=tmp)
env.reset(options={"start": 0})
out = env._passive(100.0, 0)
filled = sum(q for q, _, _ in out)
check("passive: better levels are taken first (1 per second reaches our queue of 10, then us)", abs(filled - 0) < 1e-9,
      f"(filled {filled}: 10 s x 1 = 10 = only the queue ahead)")

# 4b. cancellations: our level shrinks from 10 to 4 in second 1 with no trades. proportional: 6 of 10 cancelled,
#     The level GROWS to 30 (new orders join behind us), then shrinks to 15 with no trades:
#     proportional: 15 of 30 cancelled, half of the 10 ahead of us -> 5 ahead; min rule: min(10, 15) = 10 ahead.
def grow_shrink(a):
    a["ask_sz"][1, 0] = 30.0
    a["ask_sz"][2:, 0] = 15.0


make_day(tmp, "2026-01-07", buy_flow=0.0, edit=grow_shrink)
for fm, expect_ahead in (("proportional", 5.0), ("min", 10.0)):
    def flow_in_s3(a):
        grow_shrink(a)
        a["mkt_buy_vol"][3] = 7.0                                     # 7 arrive in second 3: 5 or 10 ahead first
    make_day(tmp, "2026-01-08", edit=flow_in_s3)
    env = ExecutionEnv("x", ["2026-01-08"], Q=10.0, decision=10, limit_orders=True, data_dir=tmp, fill_model=fm)
    env.reset(options={"start": 0})
    filled = sum(q for q, _, _ in env._passive(5.0, 0))
    check(f"cancellations ({fm}): queue ahead {expect_ahead:g} -> filled {max(0, 7 - expect_ahead):g}",
          abs(filled - max(0.0, 7 - expect_ahead)) < 1e-9, f"(filled {filled})")

# 5. fees: maker fee on passive fills, taker fee on market fills
make_day(tmp, "2026-01-05", buy_flow=5.0)
env = ExecutionEnv("x", ["2026-01-05"], Q=10.0, decision=10, limit_orders=True, maker_fee_bps=1.0, data_dir=tmp)
env.reset(options={"start": 0})
out = env._passive(3.0, 0)
check("maker fee lowers the net price by 1 bp", abs(out[0][1] - 100.01 * (1 - 1e-4)) < 1e-12)
env = ExecutionEnv("x", ["2026-01-05"], Q=1.0, decision=10, taker_fee_bps=2.5, data_dir=tmp)
env.reset(options={"start": 0})
_, r, *_ = env.step([1.0])
check("taker fee: small market order costs half the spread + 2.5 bps", abs(-r - (-bps(100.00) + 2.5 * 100.00 / mid)) < 1e-9,
      f"({-r:.5f} bps)")
for _ in range(env.n_steps - 1):
    *_, info = env.step([1.0])
check("fees reported in bps", abs(info["fees_bps"] - 2.5 * 100.00 / mid) < 1e-9, f"({info['fees_bps']:.5f})")

# 6. reaction propagator: one sell event, self-excitation alpha = 0.5 on one scale (beta = 1/s) -> expected
#    induced sells over a long time = 0.5 / (1 - 0.5) = 1; with cross-excitation buy<-sell 0.2 the induced buys
#    follow from the cascade: total = (I - A)^-1 - I applied to the unit event
betas = [1.0]
alpha = np.zeros((2, 2, 1))
alpha[1, 1, 0] = 0.5
P, jump = reaction_matrices(betas, alpha)
y = np.zeros(4)
y[:2] += jump[1]
for _ in range(200):
    y = P @ y
check("reaction: induced sells after one sell = a / (1 - a)", abs(y[3] - 1.0) < 1e-6, f"({y[3]:.6f})")
alpha[0, 1, 0] = 0.2
A = alpha.sum(axis=2)
expect = (np.linalg.inv(np.eye(2) - A) - np.eye(2))[:, 1]
P, jump = reaction_matrices(betas, alpha)
y = np.zeros(4)
y[:2] += jump[1]
for _ in range(400):
    y = P @ y
check("reaction: cascades with cross-excitation match (I - A)^-1", np.allclose(y[2:], expect, atol=1e-6),
      f"({y[2:].round(6)} vs {expect.round(6)})")

# 7. reaction in the environment: no excitation -> identical results; with excitation -> later market orders
#    pay more (induced sells deplete the bid and move prices by gamma per unit)
def thin(a):
    a["bid_sz"][:, 0] = 0.5                                          # thin best bid: depletion matters


make_day(tmp, "2026-01-06", buy_flow=1.0, sell_flow=1.0, edit=thin)


def run(reaction, alpha_, gamma=0.0, Q=20.0):
    e = ExecutionEnv("x", ["2026-01-06"], Q=Q, decision=10, reaction=reaction, data_dir=tmp,
                     reaction_model={"betas": [1.0], "alpha": alpha_}, reaction_gamma=gamma)
    e.reset(options={"start": 0})
    done = False
    while not done:
        *_, done, _, info = e.step([1.0 / (e.n_steps - e.k)])
    return info


def run_base(Q=20.0):
    e = ExecutionEnv("x", ["2026-01-06"], Q=Q, decision=10, data_dir=tmp)
    e.reset(options={"start": 0})
    done = False
    while not done:
        *_, done, _, info = e.step([1.0 / (e.n_steps - e.k)])
    return info


ib = run_base()
zero = run("count", np.zeros((2, 2, 1)).tolist())
check("reaction with zero excitation = no reaction", abs(zero["shortfall_bps"] - ib["shortfall_bps"]) < 1e-12)
a2 = np.zeros((2, 2, 1))
a2[1, 1, 0] = 0.6
r1 = run("count", a2.tolist())
check("reaction raises the cost through depletion of the bid", r1["shortfall_bps"] > ib["shortfall_bps"] + 1e-9,
      f"({ib['shortfall_bps']:.4f} -> {r1['shortfall_bps']:.4f} bps; induced sells {r1['induced_same_share']:.2f} x Q)")
# mean market sell in this book = 1 unit; child orders of Q/60: 'size' counts them as Q/60 events, 'count' as 1
big_c, big_s = run("count", a2.tolist(), Q=600.0), run("size", a2.tolist(), Q=600.0)
small_c, small_s = run("count", a2.tolist(), Q=6.0), run("size", a2.tolist(), Q=6.0)
check("'size' reacts more than 'count' for child orders above the mean order size",
      big_s["induced_same_share"] > big_c["induced_same_share"], f"({big_c['induced_same_share'] * 600:.1f} vs {big_s['induced_same_share'] * 600:.1f} units)")
check("... and less for child orders below it", small_s["induced_same_share"] < small_c["induced_same_share"],
      f"({small_c['induced_same_share'] * 6:.2f} vs {small_s['induced_same_share'] * 6:.2f} units)")
r3 = run("count", a2.tolist(), gamma=0.05)
check("price impact of induced flow adds cost", r3["shortfall_bps"] > r1["shortfall_bps"] + 1e-9 and r3["reaction_shift_bps"] > 0,
      f"({r1['shortfall_bps']:.4f} -> {r3['shortfall_bps']:.4f} bps, shift {r3['reaction_shift_bps']:.3f} bps)")
# shadow TWAP has its own reaction: with vs_twap reward, a TWAP agent earns exactly 0
e = ExecutionEnv("x", ["2026-01-06"], Q=20.0, decision=10, reaction="count", data_dir=tmp, reward_mode="vs_twap",
                 reaction_model={"betas": [1.0], "alpha": a2.tolist()}, reaction_gamma=0.05)
e.reset(options={"start": 0})
tot, done = 0.0, False
while not done:
    _, r, done, _, _ = e.step([1.0 / (e.n_steps - e.k)])
    tot += r
check("vs_twap reward of a TWAP agent is 0 under reaction", abs(tot) < 1e-9, f"({tot:.2e})")

# 8. risk-adjusted shortfall: realised variance of the inventory P&L, known path; TWAP agent earns 0 under vs_twap
def moving(a):
    n = len(a["bid_px"])
    shift = 0.01 * (np.arange(n) % 20 >= 10)                           # mid steps by 1 cent every 10 s
    a["bid_px"] = a["bid_px"] + shift[:, None]
    a["ask_px"] = a["ask_px"] + shift[:, None]


make_day(tmp, "2026-01-09", edit=moving)
e = ExecutionEnv("x", ["2026-01-09"], Q=1.0, decision=10, data_dir=tmp, risk_lambda=0.5)
e.reset(options={"start": 0})
done = False
qv = 0.0
while not done:
    k = e.k
    inv_after = 1 - (k + 1) / e.n_steps
    *_, done, _, info = e.step([1.0 / (e.n_steps - k)])
    if not done:
        qv += (inv_after * 0.01 / mid * 1e4) ** 2                       # every 10-s step the mid moves by 1 cent
check("risk_qv = sum of (inventory x mid move in bps)^2", abs(info["risk_qv"] - qv) < 1e-9, f"({info['risk_qv']:.4f})")
e = ExecutionEnv("x", ["2026-01-09"], Q=1.0, decision=10, data_dir=tmp, risk_lambda=0.5, reward_mode="vs_twap")
e.reset(options={"start": 0})
tot, done = 0.0, False
while not done:
    _, r, done, _, _ = e.step([1.0 / (e.n_steps - e.k)])
    tot += r
check("vs_twap reward of a TWAP agent is 0 with the risk penalty", abs(tot) < 1e-9, f"({tot:.2e})")
e = ExecutionEnv("x", ["2026-01-09"], Q=1.0, decision=10, data_dir=tmp, risk_lambda=0.5)
e.reset(options={"start": 0})
_, r, *_ = e.step([1.0])
check("selling everything at once carries no inventory risk", abs(-r - (mid - 100.00) / mid * 1e4) < 1e-9)

print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
