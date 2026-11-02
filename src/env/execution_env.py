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
         reward_mode="vs_twap" (for training): the mark-to-market reward minus that of a shadow TWAP
         order executed on the same prices (with its own depletion, not affected by the agent). The
         episode sum is TWAP's shortfall minus ours; since TWAP's part does not depend on the agent's
         actions the optimal policy is unchanged, but most of the price noise cancels: what is left is
         the price risk of deviating from TWAP. The market itself is shared, so this is the paired
         comparison of the evaluation built into the learning signal.
Features feature_horizon=10 (default): OFI, trade-flow imbalance, mid return and Hawkes expected net flow
         over 10 s; feature_horizon=1: the same over 1 s (for 1-2 s decisions).
Observation (all scaled with training-day statistics):
         base (7):   time left, inventory left, spread, queue imbalance, book OFI (10 s),
                     trade-flow imbalance (10 s), mid return (10 s)
         hawkes (2): expected net order flow over the next 10 s (hawkes_net_10), intensity imbalance
         use_hawkes=False gives the baseline agent; True adds the two Hawkes features. Nothing else differs.
Parent order size Q = size_mult x median displayed depth on the side being hit (first 10 levels, training
         days), so AAPL and BTC orders are comparable relative to their own liquidity. For validation /
         test environments pass Q= and stats= from the training environment, so nothing is re-estimated
         on held-out days.

Extensions (31 Oct, all off by default, so earlier results are reproduced exactly):
 limit_orders=True   the action becomes 2-D: [fraction of remaining inventory to trade this interval,
         share of it posted as a passive limit order]. The passive part is posted at the best price on our
         own side (a seller at the best ask), joins the back of the queue (queue ahead = the displayed size at
         that price), and is filled during the interval by recorded market orders of the other side
         (mkt_buy_vol for a seller): each second, the incoming volume first takes any better-priced levels,
         then the queue ahead of us, then us; if the other side's best price reaches ours, the rest fills
         completely (trade-through). Cancellations: fill_model="proportional" (default) spreads the size that
         disappears from our price level beyond what trades explain evenly over the queue, so only the share
         ahead of us moves us forward (new orders join behind us); fill_model="min" only caps the queue ahead
         at the size still displayed (the first version of 31 Oct; kept as a robustness check).
         Whatever is not filled is cancelled at the next decision. The market part is a market order as
         before; at the last decision everything left is sold with a market order.
 maker_fee_bps, taker_fee_bps   exchange fees on passive / market fills (also for the shadow TWAP).
 reaction="count" | "size"   the market reacts to our market orders through the fitted Hawkes kernel
         (reaction_model: betas and alpha[i][j][k], buy = 0, sell = 1). Each child market order adds one
         event ("count", as in the fitted unmarked model) or size / mean event size events ("size", an
         upper bound) to the excitation of our side. The expected follow-on market orders of both sides,
         with their own cascades (exact linear dynamics of the sum-of-exponentials kernel, integrated second
         by second), are traded by other participants at the mean event size: same-side volume depletes the
         liquidity we hit (with resilience), opposite-side volume adds to the flow that fills our passive
         orders, and net induced volume moves all prices against us by reaction_gamma bps per unit
         (default perm_impact_bps / Q, the calibrated permanent impact per unit of net market volume).
         The shadow TWAP has its own reaction state. The observed features are those of the recorded
         market (the agent does not see the reaction in its Hawkes features).

Risk-adjusted shortfall (1 Nov, off by default): risk_lambda > 0 subtracts, every step, risk_lambda x
         (inventory left / Q x mid move until the next decision in bps)^2, the step's contribution to the
         realised variance of the inventory's mark-to-market P&L. Its expectation is risk_lambda x
         (inventory / Q)^2 x local variance, so a forecast of short-term volatility tells the agent when holding
         inventory is expensive (Almgren-Chriss with time-varying volatility). With reward_mode="vs_twap" the
         shadow TWAP's own term is added back, as for the price moves. info["risk_qv"] is the episode sum, so
         objective = shortfall + risk_lambda x risk_qv.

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


def feature_names(horizon=10):
    """Observation features whose look-back / forecast horizon matches the decision interval (1 or 10 s)."""
    h = int(horizon)
    if h not in (1, 10):
        raise ValueError("feature_horizon must be 1 or 10")
    return ["spread_bps", "qimb", f"ofi_{h}", f"tfi_{h}", f"ret_{h}"], [f"hawkes_net_{h}", "hawkes_imb"]


ALL_FEATURES = sorted(set(sum((sum(feature_names(h), []) for h in (1, 10)), [])))


def load_reaction_model(market=None, path=None):
    """Betas and alpha[i][j][k] of the Hawkes model used for the signal (results/hawkes/<market>_signal_model.json)."""
    p = Path(path) if path else ROOT / "results" / "hawkes" / f"{market}_signal_model.json"
    j = json.load(open(p))
    return {"betas": [float(b) for b in j["betas_per_second"]], "alpha": j["alpha[i][j][k]"], "source": str(p.name)}


def reaction_matrices(betas, alpha):
    """One-second propagator of the induced flow and the jump of one event per source side.
    State: z[j,k] = sum over induced/agent events of side j of beta_k exp(-beta_k (t - t_m)); induced intensity
    of side i = sum_{j,k} alpha[i,j,k] z[j,k]; plus the cumulative induced counts N_i (exact linear ODE)."""
    from scipy.linalg import expm
    b = np.asarray(betas, float)
    A = np.asarray(alpha, float)                                     # (2, 2, K): target i, source j, scale k
    K = len(b)
    n = 2 * K
    G = np.zeros((n + 2, n + 2))
    for j in (0, 1):
        for k in range(K):
            r = j * K + k
            G[r, r] -= b[k]                                          # decay of z[j,k]
            for jj in (0, 1):                                        # induced events of side j feed z[j,k]
                for kk in range(K):
                    G[r, jj * K + kk] += b[k] * A[j, jj, kk]
    for i in (0, 1):
        for jj in (0, 1):
            for kk in range(K):
                G[n + i, jj * K + kk] += A[i, jj, kk]                # dN_i/dt = induced intensity of side i
    P = expm(G)
    jump = np.zeros((2, n))
    for j in (0, 1):
        jump[j, j * K:(j + 1) * K] = b                               # one event of side j: z[j,k] += beta_k
    return P, jump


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
                 reward_mode="is", feature_horizon=10, extra_features=None, shuffle_features=None,
                 limit_orders=False, maker_fee_bps=0.0, taker_fee_bps=0.0, reaction=None, reaction_model=None,
                 reaction_sizes=None, reaction_gamma=None, fill_model="proportional", risk_lambda=0.0):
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
        self.extra_features = list(extra_features or [])
        self.shuffle_features = list(shuffle_features or [])
        if self.shuffle_features:                      # ablation: same values, wrong times (fixed per day)
            new = {}
            for d, arrs in self.data.items():
                arrs = dict(arrs)
                rng = np.random.default_rng(int(d.replace("-", "")))
                perm = rng.permutation(len(arrs["t_sec"]))
                for c in self.shuffle_features:
                    arrs[c] = arrs[c][perm]
                new[d] = arrs
            self.data = new
        if reward_mode not in ("is", "mtm", "vs_twap"):
            raise ValueError("reward_mode must be 'is', 'mtm' or 'vs_twap'")
        self.reward_mode = reward_mode
        base, hawkes = feature_names(feature_horizon)
        self.feat_names = base + (hawkes if use_hawkes else []) + [c for c in self.extra_features if c not in base]
        missing = [c for c in self.feat_names if c not in next(iter(self.data.values()))]
        if missing:
            raise ValueError(f"features not in the environment files: {missing} (rerun build_env_data.py)")
        self.stats = stats or self.feature_stats()
        hit = "bid" if side == "sell" else "ask"
        depth = np.concatenate([d[f"{hit}_sz"][:, :10].sum(axis=1)[d["fresh"] == 1] for d in self.data.values()])
        self.Q = float(Q) if Q else float(size_mult * np.median(depth[depth > 0]))
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(2 + len(self.feat_names),), dtype=np.float32)
        self.limit_orders = bool(limit_orders)
        if fill_model not in ("proportional", "min"):
            raise ValueError("fill_model must be 'proportional' or 'min'")
        self.fill_model = fill_model
        self.risk_lambda = float(risk_lambda)
        self.maker_fee, self.taker_fee = float(maker_fee_bps) / 1e4, float(taker_fee_bps) / 1e4
        self.action_space = spaces.Box(0.0, 1.0, shape=(2 if self.limit_orders else 1,), dtype=np.float32)
        self._hit = 1 if side == "sell" else 0                        # Hawkes dimension of our orders (sell = 1)
        need = (["mkt_buy_vol", "mkt_sell_vol", "mkt_buy_n", "mkt_sell_n"] if (self.limit_orders or reaction) else [])
        miss = [c for c in need if c not in next(iter(self.data.values()))]
        if miss:
            raise ValueError(f"{miss} not in the environment files: rerun build_env_data.py (31 Oct version)")
        self.reaction = reaction if reaction else None
        if self.reaction:
            if self.reaction not in ("count", "size"):
                raise ValueError("reaction must be None, 'count' or 'size'")
            if reaction_model is None:
                raise ValueError("reaction needs reaction_model (load_reaction_model(market))")
            rm = reaction_model if isinstance(reaction_model, dict) else load_reaction_model(path=reaction_model)
            self._react_P, self._react_jump = reaction_matrices(rm["betas"], rm["alpha"])
            self._react_K = len(rm["betas"])
            if reaction_sizes is None:
                v = {sd: sum(float(d[f"mkt_{sd}_vol"].sum()) for d in self.data.values()) for sd in ("buy", "sell")}
                n = {sd: sum(float(d[f"mkt_{sd}_n"].sum()) for d in self.data.values()) for sd in ("buy", "sell")}
                reaction_sizes = (v["buy"] / max(n["buy"], 1), v["sell"] / max(n["sell"], 1))
            self.reaction_sizes = np.asarray(reaction_sizes, float)
            self.reaction_gamma = float(reaction_gamma) if reaction_gamma is not None else self.perm_bps / self.Q
        self._rng = np.random.default_rng(seed)
        self._starts = {d: self._valid_starts(self.data[d]) for d in self.days}
        self.days = [d for d in self.days if len(self._starts[d])]
        if not self.days:
            raise ValueError("no valid episode start times")

    # ---------------- setup helpers ----------------
    def feature_stats(self):
        st = {}
        for c in list(dict.fromkeys(ALL_FEATURES + self.extra_features)):
            if not any(c in d for d in self.data.values()):
                continue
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
        self._st = self._new_book_state()     # our depletion / traded volume
        self._tw = self._new_book_state()     # the same for a shadow TWAP order (reward_mode="vs_twap")
        self.tw_inventory = self.Q
        self.fills, self.tw_fills = [], []
        self.risk_qv = 0.0
        return self._obs(), {}

    def _obs(self):
        i = self.i0 + self.k * self.decision
        f = [1 - self.k / self.n_steps, self.inventory / self.Q]
        for c in self.feat_names:
            m, s, lo, hi = self.stats[c]
            x = self.d[c][i]
            # a missing value (e.g. a rolling window not yet filled at the start of a day) reads as the training
            # mean, i.e. 0 after scaling; fixed evaluation episodes may start there for agents with extra features
            f.append((np.clip(x, lo, hi) - m) / s if np.isfinite(x) else 0.0)
        return np.asarray(f, dtype=np.float32)

    def _new_book_state(self):
        st = {"used": np.zeros(self.d["bid_px"].shape[1]),       # liquidity taken, per level of the hit side
              "last_t": float(self.d["t_sec"][self.i0]), "traded": 0.0, "exhausted": 0.0,
              "shift": 0.0, "induced_same": 0.0, "induced_opp": 0.0, "passive": 0.0, "fees": 0.0}
        if self.reaction:
            st["y"] = np.zeros(2 * self._react_K + 2)               # excitation states + cumulative counts
            st["yt"] = self.i0
        return st

    # ---------------- market reaction (Hawkes) ----------------
    def _react_to(self, j, st):
        """Advance the induced (expected) order flow of book state st to grid index j, second by second.
        Returns the induced opposite-side volume of the last second advanced (0 if none)."""
        if not self.reaction:
            return 0.0
        K = self._react_K
        opp_vol = 0.0
        while st["yt"] < j:
            st["yt"] += 1
            y0 = st["y"][2 * K:].copy()
            st["y"] = self._react_P @ st["y"]
            dn = np.maximum(st["y"][2 * K:] - y0, 0.0)                # induced orders per side in this second
            same = dn[self._hit] * self.reaction_sizes[self._hit]
            opp_vol = dn[1 - self._hit] * self.reaction_sizes[1 - self._hit]
            t = float(self.d["t_sec"][st["yt"]])
            st["used"] *= 0.5 ** ((t - st["last_t"]) / self.half_life)  # others' orders deplete what we hit
            st["last_t"] = t
            st["used"][0] += same
            st["shift"] += self.reaction_gamma * (same - opp_vol)    # net induced flow moves prices against us
            st["induced_same"] += same
            st["induced_opp"] += opp_vol
        return opp_vol

    def _react_order(self, qty, st):
        if not self.reaction or qty <= 0:
            return
        n = 1.0 if self.reaction == "count" else qty / self.reaction_sizes[self._hit]
        st["y"][:2 * self._react_K] += n * self._react_jump[self._hit]

    # ---------------- passive limit orders ----------------
    def _passive(self, qty, i):
        """Post qty at our best price at grid index i; fills during (i, i + decision]. Returns [(q, net price, s)]."""
        sell = self.side == "sell"
        own_px, own_sz = (self.d["ask_px"], self.d["ask_sz"]) if sell else (self.d["bid_px"], self.d["bid_sz"])
        opp_best = self.d["bid_px"][:, 0] if sell else self.d["ask_px"][:, 0]
        flow = self.d["mkt_buy_vol"] if sell else self.d["mkt_sell_vol"]
        sgn = -1.0 if sell else 1.0                                   # direction a shift against us moves prices
        st = self._st
        self._react_to(i, st)
        f0 = 1 + sgn * st["shift"] / 1e4
        p = float(own_px[i, 0]) * f0
        qa = float(own_sz[i, 0])
        prev_at = qa                                                  # displayed size at our price (others only)
        left, out = qty, []
        fee = (1 - self.maker_fee) if sell else (1 + self.maker_fee)
        for s in range(i + 1, i + self.decision + 1):
            opp_ind = self._react_to(s, st)
            f = 1 + sgn * st["shift"] / 1e4
            if (opp_best[s] * f >= p * (1 - 1e-12)) if sell else (opp_best[s] * f <= p * (1 + 1e-12)):
                out.append((left, p * fee, s))                        # the other side reached our price
                st["fees"] += left * p * self.maker_fee
                left = 0.0
                break
            px, sz = own_px[s] * f, own_sz[s].astype(float)
            tol = 1e-9 * p
            better = (px < p - tol) if sell else (px > p + tol)
            better &= np.isfinite(px)
            at = np.abs(px - p) <= tol
            at_p = float(sz[at].sum())
            if self.fill_model == "min":
                qa = min(qa, at_p)
            v = float(flow[s]) + opp_ind - float(sz[better].sum())
            traded_others = 0.0
            if v > 0:
                eat = min(v, qa)
                qa -= eat
                v -= eat
                q = min(v, left)
                if q > 1e-12:
                    out.append((q, p * fee, s))
                    st["fees"] += q * p * self.maker_fee
                    left -= q
                traded_others = eat + max(0.0, v - q)                 # ahead of us, and behind us after our fill
            if self.fill_model == "proportional":
                expect = max(prev_at - traded_others, 0.0)            # what trades alone would leave at our price
                if at_p < expect - 1e-12 and expect > 0:              # the rest disappeared through cancellations,
                    qa -= (expect - at_p) * min(qa, expect) / expect  # spread evenly over the queue
                qa = max(min(qa, at_p), 0.0)
                prev_at = at_p
            if left <= 1e-12:
                break
        return out

    def _execute(self, qty, i, st=None):
        """Walk the book at grid index i with book state st (default: ours). Returns (filled qty, cash)."""
        st = self._st if st is None else st
        self._react_to(i, st)
        t = float(self.d["t_sec"][i])
        st["used"] *= 0.5 ** ((t - st["last_t"]) / self.half_life)  # resilience of taken liquidity
        st["last_t"] = t
        px = self.d["bid_px"][i] if self.side == "sell" else self.d["ask_px"][i]
        shift = st["shift"] / 1e4                                    # market reaction to our earlier orders
        if self.perm_bps:                                            # permanent impact of our own trading
            shift += self.perm_bps * (st["traded"] + 0.5 * qty) / self.Q / 1e4
        if shift:
            px = px * (1 - shift if self.side == "sell" else 1 + shift)
        sz = (self.d["bid_sz"][i] if self.side == "sell" else self.d["ask_sz"][i]).astype(float)
        avail = sz.copy()
        taken = st["used"].sum()                                     # our earlier takes eat the best levels first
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
                st["used"][L] += q
                left -= q
        if left > 1e-12:                                             # beyond displayed depth
            worst = px[np.isfinite(px)][-1] if np.isfinite(px).any() else self.arrival_mid
            sign = -1 if self.side == "sell" else 1
            cash += left * worst * (1 + sign * self.exhaust_bps / 1e4)
            st["used"][-1] += left
            st["exhausted"] += left
        st["traded"] += qty
        if self.taker_fee:
            fee = cash * self.taker_fee
            st["fees"] += fee
            cash = cash - fee if self.side == "sell" else cash + fee
        self._react_order(qty, st)
        return qty, cash

    def step(self, action):
        act = np.asarray(action, dtype=float).reshape(-1)
        a = float(np.clip(act[0], 0.0, 1.0))
        share = float(np.clip(act[1], 0.0, 1.0)) if (self.limit_orders and len(act) > 1) else 0.0
        last = self.k == self.n_steps - 1
        qty = self.inventory if last else a * self.inventory
        q_pass = 0.0 if last else share * qty
        q_mkt = qty - q_pass
        i = self.i0 + self.k * self.decision
        reward = 0.0
        sign = 1 if self.side == "sell" else -1
        mid_i = 0.5 * (self.d["bid_px"][i, 0] + self.d["ask_px"][i, 0])
        mtm = self.reward_mode in ("mtm", "vs_twap")
        mid_j = 0.5 * (self.d["bid_px"][i + self.decision, 0] + self.d["ask_px"][i + self.decision, 0]) \
            if mtm and not last else mid_i
        scale = 1e4 / self.arrival_mid / self.Q
        ref = mid_i if mtm else self.arrival_mid
        if q_mkt > 1e-12:
            q, cash = self._execute(q_mkt, i)
            avg = cash / q
            reward += sign * (avg - ref) * q * scale
            self.inventory -= q
            self.fills.append((self.k, q, avg))
        if q_pass > 1e-12:
            for q, px, _ in self._passive(min(q_pass, self.inventory), i):
                reward += sign * (px - ref) * q * scale
                self.inventory -= q
                self._st["passive"] += q
                self.fills.append((self.k, q, px))
        elif self.reaction and not last:
            self._react_to(i + self.decision, self._st)
        if mtm and not last:                                     # inventory marked to the next decision's mid
            reward += sign * (mid_j - mid_i) * self.inventory * scale
        if not last:                                             # realised variance of the inventory's P&L
            mid_n = mid_j if mtm else 0.5 * (self.d["bid_px"][i + self.decision, 0] + self.d["ask_px"][i + self.decision, 0])
            dm = (mid_n - mid_i) / self.arrival_mid * 1e4
            qv = (self.inventory / self.Q * dm) ** 2
            self.risk_qv += qv
            reward -= self.risk_lambda * qv
        if self.reward_mode == "vs_twap":                        # minus the same for a shadow TWAP order
            qt = self.tw_inventory if last else self.tw_inventory / (self.n_steps - self.k)
            if qt > 1e-12:
                qt, cash_t = self._execute(qt, i, self._tw)
                reward -= sign * (cash_t / qt - mid_i) * qt * scale
                self.tw_inventory -= qt
                self.tw_fills.append((self.k, qt, cash_t / qt))
            if not last:
                reward -= sign * (mid_j - mid_i) * self.tw_inventory * scale
                if self.risk_lambda:
                    reward += self.risk_lambda * (self.tw_inventory / self.Q * dm) ** 2
        reward -= self.phi * (self.inventory / self.Q) ** 2
        self.k += 1
        done = self.k >= self.n_steps
        info = {}
        if done:
            fee_bps = self._st["fees"] / self.arrival_mid * 1e4 / self.Q
            info = {"shortfall_bps": -self.episode_return_bps(), "day": self.day, "start": self.i0,
                    "beyond_depth_share": self._st["exhausted"] / self.Q,
                    "passive_share": self._st["passive"] / self.Q, "fees_bps": fee_bps,
                    "induced_same_share": self._st["induced_same"] / self.Q,
                    "reaction_shift_bps": self._st["shift"], "risk_qv": self.risk_qv}
        return (self._obs() if not done else np.zeros(self.observation_space.shape, np.float32)), reward, done, False, info

    def episode_return_bps(self):
        """Minus the implementation shortfall of all fills so far (bps of the arrival mid)."""
        sign = 1 if self.side == "sell" else -1
        return sum(sign * (p - self.arrival_mid) / self.arrival_mid * 1e4 * q / self.Q for _, q, p in self.fills)

    # ---------------- convenience ----------------
    def save_stats(self, path):
        with open(path, "w") as f:
            json.dump({"Q": self.Q, "stats": self.stats}, f, indent=2)
