r"""
hawkes_mle.py  -  tracker task 2.1: maximum-likelihood fit of a bivariate Hawkes process
                  to buy (dimension 0) and sell (dimension 1) market orders.   (version 2: faster)

Model (per day, session time t in seconds)
    lambda_i(t) = mu_i(day, block(t)) + sum_j sum_k alpha_ijk * sum_{t_m < t, type j} beta_k exp(-beta_k (t - t_m))
  - mu: one constant per block of each day (default 30 minutes; handles the intraday pattern of task 1.2)
  - kernel: sum of exponentials with FIXED decay rates beta_k; alpha_ijk >= 0 is the expected number of
    type-i events directly triggered by one type-j event through decay k. Branching matrix A_ij = sum_k alpha_ijk.
  - with beta fixed the log-likelihood is concave in (mu, alpha): the MLE is the unique global optimum.
    Each target dimension i is fitted separately (the likelihood splits by i).

Models fitted on the training days
    poisson   alpha = 0 (same time-varying baseline)                 -> the "no clustering" reference
    exp       one exponential, beta chosen by profile likelihood on a grid
    sumexp    five exponentials, beta = 1000, 100, 10, 1, 0.1 per second (1 ms ... 10 s)
Out-of-sample: on validation days the kernel is held fixed and only mu is re-estimated, so all models
get the same baseline flexibility; the log-likelihood per event is compared.

Version 2: objective normalised per event with a sensible stopping rule, warm starts, float64 design,
and an optional numba fast path (pip install numba) for the excitation sums. Results are the same.

Run from the project folder (needs numpy, pandas, scipy; numba optional):
    python src\hawkes\hawkes_mle.py --market iex
    python src\hawkes\hawkes_mle.py --market binance
    python src\hawkes\hawkes_mle.py --market iex --include-midpoint      # robustness (task 1.1)
Outputs (results\hawkes\):
    <market>[_mid]_fit_summary.csv     one row per model: log-likelihoods, AIC, branching ratio
    <market>[_mid]_<model>.json        all parameters (alpha with standard errors, mu profile)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
import events as ev  # noqa: E402

ROOT = ev.ROOT
BLOCK = 1800.0
SUMEXP_BETAS = [1000.0, 100.0, 10.0, 1.0, 0.1]
EXP_GRID = list(np.logspace(-1, 3, 9))           # 0.1 ... 1000 per second
CHUNK_X = 500.0                                  # keeps exp() far from overflow (numpy path)

try:
    from numba import njit

    @njit(cache=True)
    def _exc_numba(t, mark, beta, out):
        s = 0.0
        for n in range(t.shape[0]):
            if n > 0:
                s = (s + beta * mark[n - 1]) * math.exp(-beta * (t[n] - t[n - 1]))
            out[n] = s
    HAVE_NUMBA = True
except ImportError:                              # pure numpy fallback below
    HAVE_NUMBA = False


# ------------------------------------------------------------------ excitation ----
def excitation(t, mark, beta):
    """S_n = sum_{m < n} mark_m * beta * exp(-beta (t_n - t_m)), computed in O(n) without overflow."""
    n = len(t)
    out = np.zeros(n)
    if n == 0:
        return out
    if HAVE_NUMBA:
        _exc_numba(np.ascontiguousarray(t, dtype=np.float64), np.ascontiguousarray(mark, dtype=np.float64),
                   float(beta), out)
        return out
    x = beta * (t - t[0])
    cid = np.floor(x / CHUNK_X).astype(np.int64)
    cuts = np.flatnonzero(np.diff(cid)) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [n]))
    carry, xref = 0.0, x[0]
    for s, e in zip(starts, ends):
        x0 = x[s]
        carry *= np.exp(-(x0 - xref))
        xs = x[s:e]
        w = mark[s:e] * beta * np.exp(xs - x0)
        c = np.cumsum(w) - w                          # strictly earlier events only
        out[s:e] = np.exp(-(xs - x0)) * (c + carry)
        carry += w.sum()
        xref = x0
    return out


def tail_mass(t, mark, beta, t_end):
    """sum_m mark_m * (1 - exp(-beta (t_end - t_m))): integral of the kernel up to the window end."""
    return float((mark * (1.0 - np.exp(-beta * (t_end - t)))).sum())


def merge_bursts(t, dim, window):
    """Merge a same-side event into the previous same-side event if it follows within `window` seconds."""
    if window <= 0:
        return t, dim
    keep = np.ones(len(t), dtype=bool)
    for j in (0, 1):
        idx = np.flatnonzero(dim == j)
        if len(idx) > 1:
            keep[idx[1:][np.diff(t[idx]) <= window]] = False
    return t[keep], dim[keep]


# ------------------------------------------------------------------ data ----
class DaySet:
    """Events of several days, arranged for the likelihood."""

    def __init__(self, cfg, market, day_list, include_midpoint=False, block=BLOCK, merge_ms=0.0):
        self.market, self.days, self.block = market, day_list, float(block)
        self.lo, self.hi = ev.session(market)
        self.nb = int(round((self.hi - self.lo) / self.block))
        self.t, self.dim = [], []
        for d in day_list:
            kw = {"include_midpoint": include_midpoint} if market == "iex" else {}
            e = ev.events(cfg, market, d, **kw)
            t = e["t_sec"].to_numpy(float)
            s = e["side"].to_numpy()
            keep = (t >= self.lo) & (t < self.hi)
            o = np.argsort(t[keep], kind="mergesort")
            t, dim = t[keep][o], np.where(s[keep][o] == 1, 0, 1)
            t, dim = merge_bursts(t, dim, merge_ms / 1000.0)
            self.t.append(t)
            self.dim.append(dim)
        self.n_events = sum(len(x) for x in self.t)

    def blocks(self):
        """Global block index of every event, per day list."""
        return [di * self.nb + np.clip(((t - self.lo) // self.block).astype(int), 0, self.nb - 1)
                for di, t in enumerate(self.t)]

    def design(self, betas, dtype=np.float64):
        """For each target i: (R features of its events, block index), plus kernel integrals G."""
        K = len(betas)
        R_all, G = [], np.zeros(2 * K)
        for t, d in zip(self.t, self.dim):
            R = np.empty((len(t), 2 * K), dtype=np.float64)
            for j in (0, 1):
                m = (d == j).astype(float)
                for k, b in enumerate(betas):
                    R[:, j * K + k] = excitation(t, m, b)
                    G[j * K + k] += tail_mass(t, m, b, self.hi)
            R_all.append(R)
        blk = self.blocks()
        out = []
        for i in (0, 1):
            Ri = np.ascontiguousarray(np.vstack([R[d == i] for R, d in zip(R_all, self.dim)]))
            bi = np.concatenate([b[d == i] for b, d in zip(blk, self.dim)])
            out.append((Ri, bi))
        return out, G


# ------------------------------------------------------------------ likelihood ----
def fit_target(R, blk, nb_total, G, block_len=BLOCK, alpha_fixed=None, mu0=None, alpha0=None):
    """Maximise sum log(lambda) - integral for one target dimension. Returns (mu, alpha, loglik, lam)."""
    L = np.full(nb_total, float(block_len))
    counts = np.bincount(blk, minlength=nb_total).astype(float)
    N = max(1, len(blk))
    P = R.shape[1]
    free_alpha = alpha_fixed is None and P > 0
    a_fix = np.zeros(P) if alpha_fixed is None else np.asarray(alpha_fixed, float)
    if not free_alpha and P == 0:                        # Poisson: closed form
        mu = np.maximum(counts / block_len, 1e-12)
        lam = mu[blk]
        return mu, a_fix, float(np.log(lam).sum() - L @ mu), lam
    base = None if free_alpha else R @ a_fix
    Gfix = 0.0 if free_alpha else float(G @ a_fix)

    def f(th):                                           # negative log-likelihood per event
        mu = th[:nb_total]
        if free_alpha:
            a = th[nb_total:]
            lam = mu[blk] + R @ a
        else:
            lam = mu[blk] + base
        lam = np.maximum(lam, 1e-300)
        inv = 1.0 / lam
        val = -np.log(lam).sum() + L @ mu + (G @ th[nb_total:] if free_alpha else Gfix)
        gmu = -np.bincount(blk, inv, minlength=nb_total) + L
        g = np.concatenate([gmu, -(R.T @ inv) + G]) if free_alpha else gmu
        return val / N, g / N

    if mu0 is None or len(mu0) != nb_total:
        mu0 = np.maximum(counts / block_len * (0.4 if free_alpha else 0.7), 1e-6)
    th0 = np.asarray(mu0, float)
    if free_alpha:
        a0 = np.full(P, 0.02) if alpha0 is None or len(alpha0) != P else np.maximum(np.asarray(alpha0, float), 1e-6)
        th0 = np.concatenate([th0, a0])
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(1e-12, None)] * len(th0),
                   options={"maxiter": 5000, "maxfun": 10000, "ftol": 1e-12, "gtol": 1e-8, "maxcor": 30})
    mu = res.x[:nb_total]
    a = res.x[nb_total:] if free_alpha else a_fix
    lam = mu[blk] + (R @ a)
    return mu, np.array(a, float), float(-res.fun * N), lam


def alpha_se(R, blk, nb_total, lam, alpha):
    """Standard errors of alpha from the observed information, with mu profiled out (Schur complement)."""
    P = R.shape[1]
    if P == 0:
        return np.zeros(0)
    w = 1.0 / np.maximum(lam, 1e-300) ** 2
    Hmm = np.bincount(blk, w, minlength=nb_total)
    Hma = np.zeros((nb_total, P))
    for p in range(P):
        Hma[:, p] = np.bincount(blk, w * R[:, p], minlength=nb_total)
    Haa = (R * w[:, None]).T @ R
    keep = Hmm > 0
    S = Haa - Hma[keep].T @ (Hma[keep] / Hmm[keep][:, None])
    se = np.full(P, np.nan)
    free = alpha > 1e-6                                # parameters on the boundary have no usual SE
    if free.any():
        try:
            cov = np.linalg.inv(S[np.ix_(free, free)])
            se[free] = np.sqrt(np.clip(np.diag(cov), 0, None))
        except np.linalg.LinAlgError:
            pass
    return se


def fit_model(train, val, betas, label, dtype=np.float64, warm=None, with_se=True):
    """Fit on train (both targets), score on validation with the kernel held fixed.
    warm: optional dict with "alpha" (2,2,K) used as the starting point."""
    K = len(betas)
    tr_design, Gt = train.design(betas)
    nbt = train.nb * len(train.days)
    res = {"model": label, "betas": list(map(float, betas)), "alpha": np.zeros((2, 2, K)),
           "alpha_se": np.full((2, 2, K), np.nan), "loglik_train": 0.0, "mu": [], "mu_val": [],
           "block": train.block}
    for i, (R, blk) in enumerate(tr_design):
        a0 = None if warm is None else np.asarray(warm["alpha"])[i].reshape(-1)
        mu, a, ll, lam = fit_target(R, blk, nbt, Gt, train.block, alpha_fixed=None if K else np.zeros(0), alpha0=a0)
        if K:
            res["alpha"][i] = a.reshape(2, K)
            if with_se:
                res["alpha_se"][i] = alpha_se(R, blk, nbt, lam, a).reshape(2, K)
        res["loglik_train"] += ll
        res["mu"].append(mu.reshape(len(train.days), train.nb))
    res["n_params"] = 2 * nbt + 4 * K + (1 if label == "exp" else 0)
    res["aic"] = 2 * res["n_params"] - 2 * res["loglik_train"]
    A = res["alpha"].sum(axis=2) if K else np.zeros((2, 2))
    res["branching"] = A
    res["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(A))))
    if val is not None and val.n_events:
        vd, Gv = val.design(betas)
        nbv = val.nb * len(val.days)
        llv = 0.0
        for i, (R, blk) in enumerate(vd):
            a = res["alpha"][i].reshape(-1) if K else np.zeros(0)
            mu, _, ll, _ = fit_target(R, blk, nbv, Gv, val.block, alpha_fixed=a)
            llv += ll
            res["mu_val"].append(mu.reshape(len(val.days), val.nb))
        res["loglik_val"] = llv
    return res


# ------------------------------------------------------------------ report ----
def to_json(res, train, val):
    a, se = res["alpha"], res["alpha_se"]
    mu = np.stack(res["mu"])                       # (2, days, blocks)
    return {
        "model": res["model"], "market": train.market, "betas_per_second": res["betas"],
        "timescales_seconds": [1 / b for b in res["betas"]],
        "dimensions": ["buy", "sell"],
        "alpha[i][j][k]": a.tolist(), "alpha_se[i][j][k]": np.where(np.isnan(se), None, se).tolist(),
        "branching_matrix[i][j]": res["branching"].tolist(), "spectral_radius": res["spectral_radius"],
        "mu_median_by_block[i][block]": np.median(mu, axis=1).tolist(),
        "block_seconds": res["block"], "train_days": train.days, "validation_days": val.days if val else [],
        "loglik_train": res["loglik_train"], "loglik_val": res.get("loglik_val"),
        "n_params": res["n_params"], "aic": res["aic"],
        "note": "alpha_ijk = expected number of type-i events triggered by one type-j event via decay k. "
                "i, j: 0 = buy, 1 = sell.",
    }


def load_sets(cfg, market, include_midpoint=False, max_days=None, block=BLOCK, merge_ms=0.0):
    tr_days = ev.days(cfg, market, sets=("train",))
    va_days = ev.days(cfg, market, sets=("validation",))
    if max_days:
        tr_days = tr_days[:max_days]
    if not tr_days:
        sys.exit("No training days found.")
    train = DaySet(cfg, market, tr_days, include_midpoint, block, merge_ms)
    val = DaySet(cfg, market, va_days, include_midpoint, block, merge_ms) if va_days else None
    return train, val


def main():
    ap = argparse.ArgumentParser(description="Bivariate Hawkes MLE (task 2.1)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--include-midpoint", action="store_true", help="IEX robustness: tick-signed midpoint trades")
    ap.add_argument("--max-days", type=int, default=None, help="use only the first N training days (memory)")
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    t0 = time.time()
    train, val = load_sets(cfg, a.market, a.include_midpoint, a.max_days)
    print(f"{a.market}: {len(train.days)} training days ({train.n_events:,} events), "
          f"{len(val.days) if val else 0} validation days ({val.n_events if val else 0:,} events)"
          f"   [numba {'on' if HAVE_NUMBA else 'off'}]")

    results = [fit_model(train, val, [], "poisson")]
    print(f"  poisson   done ({time.time() - t0:,.0f}s)")
    best = None
    for b in EXP_GRID:
        r = fit_model(train, val, [b], "exp", with_se=False)
        print(f"  exp beta={b:9.3f}/s  loglik {r['loglik_train']:,.1f}  branching {r['spectral_radius']:.3f}")
        if best is None or r["loglik_train"] > best["loglik_train"]:
            best = r
    best = fit_model(train, val, best["betas"], "exp", warm=best)          # with standard errors
    results.append(best)
    results.append(fit_model(train, val, SUMEXP_BETAS, "sumexp"))
    print(f"  sumexp    done ({time.time() - t0:,.0f}s)")

    tag = a.market + ("_mid" if a.include_midpoint else "")
    out = ROOT / "results" / "hawkes"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    n_tr, n_va = train.n_events, (val.n_events if val else 0)
    for r in results:
        with open(out / f"{tag}_{r['model']}.json", "w") as f:
            json.dump(to_json(r, train, val), f, indent=2)
        A = r["branching"]
        rows.append({"model": r["model"], "betas": " ".join(f"{b:g}" for b in r["betas"]),
                     "n_params": r["n_params"], "loglik_train": r["loglik_train"], "aic": r["aic"],
                     "loglik_train_per_event": r["loglik_train"] / n_tr,
                     "loglik_val_per_event": (r.get("loglik_val", np.nan) / n_va) if n_va else np.nan,
                     "buy<-buy": A[0, 0], "buy<-sell": A[0, 1], "sell<-buy": A[1, 0], "sell<-sell": A[1, 1],
                     "spectral_radius": r["spectral_radius"]})
    summ = pd.DataFrame(rows)
    base_tr = summ.loc[summ["model"] == "poisson", "loglik_train_per_event"].iloc[0]
    base_va = summ.loc[summ["model"] == "poisson", "loglik_val_per_event"].iloc[0]
    summ["gain_vs_poisson_train"] = summ["loglik_train_per_event"] - base_tr
    summ["gain_vs_poisson_val"] = summ["loglik_val_per_event"] - base_va
    summ.to_csv(out / f"{tag}_fit_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\n================ Hawkes MLE: {tag} ================")
    print(summ[["model", "betas", "n_params", "aic", "gain_vs_poisson_train", "gain_vs_poisson_val",
                "buy<-buy", "buy<-sell", "sell<-buy", "sell<-sell", "spectral_radius"]]
          .round(4).to_string(index=False))
    s = next(r for r in results if r["model"] == "sumexp")
    print("\nsum-of-exponentials kernel: alpha (standard error) by decay")
    names = ["buy", "sell"]
    for i in (0, 1):
        for j in (0, 1):
            cells = "  ".join(f"{1 / b:>6g}s: {s['alpha'][i, j, k]:.4f} ({s['alpha_se'][i, j, k]:.4f})"
                              for k, b in enumerate(s["betas"]))
            print(f"  {names[i]:>4} <- {names[j]:<4} {cells}")
    print("\nlog-likelihood gains are nats per event versus the Poisson model with the same baseline.")
    print("spectral radius < 1 means the process is stationary (each event triggers < 1 event on average).")
    print(f"Total time {time.time() - t0:,.0f}s. Files: {out}")


if __name__ == "__main__":
    main()
