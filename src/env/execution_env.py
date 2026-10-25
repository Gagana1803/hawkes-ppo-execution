r"""
execution_env.py  -  tracker task 4.1: order-book replay environment for optimal execution (Gymnasium).

Task: sell (or buy) a parent order of Q units within a horizon (default 600 s), deciding every
DECISION seconds (default 10 s -> 60 decisions). Each decision sends a market order.

Action   a in [0, 1]: fraction of the REMAINING inventory to trade now. At the last decision the
         remainder is traded whatever the action (the order must be completed).
Fills    the market order walks the book at that second: 10 displayed levels (BTC: plus 13 depth buckets
         out to 30 bps rebuilt from the diff-depth stream, binance_deep_book.py). Liquidity the agent has
         already taken is removed from the best levels and recovers exponentially (half-life
         RESILIENCE_HALF_LIFE), so trading fast also hurts later fills. If the order is bigger than all
         the depth in the file, the rest fills EXHAUST_PENALTY_BPS beyond the last level.
         Permanent impact (optional, perm_impact_bps): every fill price is moved against us by
         perm_impact_bps x (volume already traded + half of this child order) / Q, i.e. a linear
         permanent impact that reaches perm_impact_bps when the whole order is done (Almgren-Chriss,
         Huberman-Stanzl no-arbitrage form). With the half-order convention it adds exactly
         perm_impact_bps / 2 to the shortfall of EVERY schedule: it sets realistic cost levels but
         cannot change which strategy wins. Rankings depend on the transient part (depletion and
         resilience), so robustness is checked over resilience_half_life (and size_mult).
         Replay assumption: apart from this, the agent's orders do not change the recorded market.
Reward   per step: - implementation shortfall of the fills in basis points of the arrival mid,
         per unit of the parent order:  for a sell  sum (fill_px - arrival_mid) / arrival_mid * 1e4 * q / Q
         The episode return is therefore minus the total implementation shortfall (bps), the standard
         execution cost. Optional risk term: - phi * (inventory / Q)^2 per step (phi = 0 by default).
         reward_mode="mtm" (for training): each step instead gets the fills measured against the current
         mid plus the mark-to-market change of the remaining inventory until the next decision. The
         episode sum is exactly the same implementation shortfall (so the same optimal policy), but each
         price move is credited to the step whose inventory was exposed to it, which lowers the
         variance of the learning signal.
Observation (all scaled with training-day statistics):
         base (7):   time left, inventory left, spread, queue imbalance, book OFI (10 s),
                     trade-flow imbalance (10 s), mid return (10 s)
         hawkes (2): expected net order flow over the next 10 s (hawkes_net_10), intensity imbalance
         use_hawkes=False gives the baseline agent; True adds the two Hawkes features. Nothing else differs.
Parent order size Q = size_mult x median displayed depth on the side being hit (first 10 levels, training
         days), so AAPL and BTC orders are comparable relative to their own liquidity. For validation /
         test environments pass Q= and stats= from the training environment, so nothing is re-estimated
         on held-out days.

Usage:
    from execution_env import ExecutionEnv, make_days
    env = ExecutionEnv("binance", make_days("binance", "train"), use_hawkes=True)
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data"))
import events as ev  # noqa: E402

ROOT = ev.ROOT
BASE_FEATURES = ["spread_bps", "qimb", "ofi_10", "tfi_10", "ret_10"]
HAWKES_FEATURES = ["hawkes_net_10", "hawkes_imb"]


def make_days(market, split, cfg=None):
    cfg = cfg or ev.load_config()
    sets = {"train": ("train",), "validation": ("validation",), "test": ("test",)}[split]
    folder = ROOT / "data" / "processed" / "env" / market
    return [d for d in ev.days(cfg, market, sets=sets, need_book=True) if (folder / f"{d}.npz").exists()]


class ExecutionEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, market, days, use_hawkes=False, side="sell", horizon=600, decision=10,
                 size_mult=2.0, resilience_half_life=30.0, exhaust_penalty_bps=50.0, phi=0.0,
                 perm_impact_bps=0.0, stats=None, Q=None, seed=None, data_dir=None, data=None,
                 reward_mode="is"):
        super().__init__()
        if not days:
            raise ValueError("no days given (run build_env_data.py first?)")
        self.market, self.days, self.use_hawkes, self.side = market, list(days), use_hawkes, side
        self.horizon, self.decision = int(horizon), int(decision)
        self.n_steps = self.horizon // self.decision
        self.half_life, self.exhaust_bps, self.phi = float(resilience_half_life), float(exhaust_penalty_bps), float(phi)
        self.perm_bps = float(perm_impact_bps)
        folder = Path(data_dir) if data_dir else ROOT / "data" / "processed" / "env" / market
        # data= lets several environments share one copy of the day files (vectorised training)
        self.data = {d: data[d] for d in self.days} if data is not None else \
            {d: dict(np.load(folder / f"{d}.npz")) for d in self.days}
        if reward_mode not in ("is", "mtm"):
            raise ValueError("reward_mode must be 'is' or 'mtm'")
        self.reward_mode = reward_mode
        self.feat_names = BASE_FEATURES + (HAWKES_FEATURES if use_hawkes else [])
        self.stats = stats or self.feature_stats()
        hit = "bid" if side == "sell" else "ask"
        depth = np.concatenate([d[f"{hit}_sz"][:, :10].sum(axis=1)[d["fresh"] == 1] for d in self.data.values()])
        self.Q = float(Q) if Q else float(size_mult * np.median(depth[depth > 0]))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2 + len(self.feat_names),), dtype=np.float32)
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)
        self._starts = {d: self._valid_starts(self.data[d]) for d in self.days}
        self.days = [d for d in self.days if len(self._starts[d])]
        if not self.days:
            raise ValueError("no valid episode start times")

    # ---------------- setup helpers ----------------
    def feature_stats(self):
        st = {}
        for c in BASE_FEATURES + HAWKES_FEATURES:
            x = np.concatenate([d[c][np.isfinite(d[c])] for d in self.data.values() if c in d])
            lo, hi = np.percentile(x, [1, 99]) if len(x) else (0, 1)
            x = np.clip(x, lo, hi)
            st[c] = (float(x.mean()), float(x.std() or 1.0), float(lo), float(hi))
        return st

    def _valid_starts(self, d):
        """Start indices whose whole horizon has fresh quotes and finite features."""
        n = len(d["t_sec"])
        good = (d["fresh"] == 1) & np.isfinite(d["bid_px"][:, 0]) & np.isfinite(d["ask_px"][:, 0]) \
            & (d["ask_px"][:, 0] > d["bid_px"][:, 0])
        for c in self.feat_names:
            good &= np.isfinite(d[c])
        bad = np.r_[0, np.cumsum(~good)]
        span = self.horizon + 1
        idx = np.arange(0, max(0, n - span))
        ok = (bad[idx + span] - bad[idx]) == 0
        return idx[ok]

    # ---------------- gym API ----------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = options or {}
        self.day = opts.get("day") or self.days[self._rng.integers(len(self.days))]
        starts = self._starts[self.day]
        self.i0 = int(opts["start"]) if "start" in opts else int(starts[self._rng.integers(len(starts))])
        self.d = self.data[self.day]
        self.k = 0
        self.inventory = self.Q
        # arrival mid from the full-precision book prices (stored features are float32, too coarse for prices)
        self.arrival_mid = 0.5 * (float(self.d["bid_px"][self.i0, 0]) + float(self.d["ask_px"][self.i0, 0]))
        self.used = np.zeros(self.d["bid_px"].shape[1])   # liquidity taken by us, per level of the hit side
        self.traded = 0.0                     # volume of the parent order already executed
        self.exhausted = 0.0                  # volume filled beyond the displayed depth
        self.last_t = float(self.d["t_sec"][self.i0])
        self.fills = []
        return self._obs(), {}

    def _obs(self):
        i = self.i0 + self.k * self.decision
        f = [1 - self.k / self.n_steps, self.inventory / self.Q]
        for c in self.feat_names:
            m, s, lo, hi = self.stats[c]
            f.append((np.clip(self.d[c][i], lo, hi) - m) / s)
        return np.asarray(f, dtype=np.float32)

    def _execute(self, qty, i):
        """Walk the book at grid index i. Returns (filled qty, cash)."""
        t = float(self.d["t_sec"][i])
        self.used *= 0.5 ** ((t - self.last_t) / self.half_life)      # resilience of taken liquidity
        self.last_t = t
        px = self.d["bid_px"][i] if self.side == "sell" else self.d["ask_px"][i]
        if self.perm_bps:                                            # permanent impact of our own trading
            shift = self.perm_bps * (self.traded + 0.5 * qty) / self.Q / 1e4
            px = px * (1 - shift if self.side == "sell" else 1 + shift)
        sz = (self.d["bid_sz"][i] if self.side == "sell" else self.d["ask_sz"][i]).astype(float)
        avail = sz.copy()
        taken = self.used.sum()                                      # our earlier takes eat the best levels first
        for L in range(len(avail)):
            cut = min(avail[L], taken)
            avail[L] -= cut
            taken -= cut
        cash, left = 0.0, qty
        for L in range(len(avail)):
            if left <= 0 or not np.isfinite(px[L]):
                break
            q = min(left, avail[L])
            if q > 0:
                cash += q * px[L]
                self.used[L] += q
                left -= q
        if left > 1e-12:                                             # beyond displayed depth
            worst = px[np.isfinite(px)][-1] if np.isfinite(px).any() else self.arrival_mid
            sign = -1 if self.side == "sell" else 1
            cash += left * worst * (1 + sign * self.exhaust_bps / 1e4)
            self.used[-1] += left
            self.exhausted += left
        self.traded += qty
        return qty, cash

    def step(self, action):
        a = float(np.clip(np.asarray(action).reshape(-1)[0], 0.0, 1.0))
        last = self.k == self.n_steps - 1
        qty = self.inventory if last else a * self.inventory
        i = self.i0 + self.k * self.decision
        reward = 0.0
        sign = 1 if self.side == "sell" else -1
        mid_i = 0.5 * (self.d["bid_px"][i, 0] + self.d["ask_px"][i, 0])
        if qty > 1e-12:
            q, cash = self._execute(qty, i)
            avg = cash / q
            ref = mid_i if self.reward_mode == "mtm" else self.arrival_mid
            reward = sign * (avg - ref) / self.arrival_mid * 1e4 * q / self.Q
            self.inventory -= q
            self.fills.append((self.k, q, avg))
        if self.reward_mode == "mtm" and not last:               # inventory marked to the next decision's mid
            j = i + self.decision
            mid_j = 0.5 * (self.d["bid_px"][j, 0] + self.d["ask_px"][j, 0])
            reward += sign * (mid_j - mid_i) / self.arrival_mid * 1e4 * self.inventory / self.Q
        reward -= self.phi * (self.inventory / self.Q) ** 2
        self.k += 1
        done = self.k >= self.n_steps
        info = {}
        if done:
            info = {"shortfall_bps": -self.episode_return_bps(), "day": self.day, "start": self.i0,
                    "beyond_depth_share": self.exhausted / self.Q}
        return (self._obs() if not done else np.zeros(self.observation_space.shape, np.float32)), reward, done, False, info

    def episode_return_bps(self):
        """Minus the implementation shortfall of all fills so far (bps of the arrival mid)."""
        sign = 1 if self.side == "sell" else -1
        return sum(sign * (p - self.arrival_mid) / self.arrival_mid * 1e4 * q / self.Q for _, q, p in self.fills)

    # ---------------- convenience ----------------
    def save_stats(self, path):
        with open(path, "w") as f:
            json.dump({"Q": self.Q, "stats": self.stats}, f, indent=2)
