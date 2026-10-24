r"""
hawkes_mle.py  -  tracker task 2.1: maximum-likelihood fit of a bivariate Hawkes process
                  to buy (dimension 0) and sell (dimension 1) market orders.

Model (per day, session time t in seconds)
    lambda_i(t) = mu_i(day, block(t)) + sum_j sum_k alpha_ijk * sum_{t_m < t, type j} beta_k exp(-beta_k (t - t_m))
  - mu: one constant per 30-minute block of each day (handles the intraday pattern found in task 1.2)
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

Run from the project folder (needs numpy, pandas, scipy):
    python src\hawkes\hawkes_mle.py --market iex
    python src\hawkes\hawkes_mle.py --market binance
    python src\hawkes\hawkes_mle.py --market iex --include-midpoint      # robustness (task 1.1)
Outputs (results\hawkes\):
    <market>[_mid]_fit_summary.csv     one row per model: log-likelihoods, AIC, branching ratio
    <market>[_mid]_<model>.json        all parameters (alpha with standard errors, mu profile)
"""
import argparse
import json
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
CHUNK_X = 500.0                                  # keeps exp() far from overflow


# ------------------------------------------------------------------ excitation ----
def excitation(t, mark, beta):
    """S_n = sum_{m < n} mark_m * beta * exp(-beta (t_n - t_m)), computed in O(n) without overflow."""
    n = len(t)
    out = np.zeros(n)
    if n == 0:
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


# ------------------------------------------------------------------ data ----
class DaySet:
    """Events of several days, arranged for the likelihood."""

    def __init__(self, cfg, market, day_list, include_midpoint=False):
        self.market, self.days = market, day_list
        self.lo, self.hi = ev.session(market)
        self.nb = int(round((self.hi - self.lo) / BLOCK))
        self.t, self.dim = [], []
        for d in day_list:
            kw = {"include_midpoint": include_midpoint} if market == "iex" else {}
            e = ev.events(cfg, market, d, **kw)
            t = e["t_sec"].to_numpy(float)
            s = e["side"].to_numpy()
            keep = (t >= self.lo) & (t < self.hi)
            o = np.argsort(t[keep], kind="mergesort")
            self.t.append(t[keep][o])
            self.dim.append(np.where(s[keep][o] == 1, 0, 1))
        self.n_events = sum(len(x) for x in self.t)

    def blocks(self):
        """Global block index of every event, per day list."""
        return [di * self.nb + np.clip(((t - self.lo) // BLOCK).astype(int), 0, self.nb - 1)
                for di, t in enumerate(self.t)]

    def design(self, betas, dtype=np.float64):
        """For each target i: (R features of its events, block index, kernel integrals G)."""
        K = len(betas)
        R_all, G = [], np.zeros(2 * K)
        for t, d in zip(self.t, self.dim):
            cols = []
            for j in (0, 1):
                m = (d == j).astype(float)
                for k, b in enumerate(betas):
                    cols.append(excitation(t, m, b).astype(dtype))
                    G[j * K + k] += tail_mass(t, m, b, self.hi)
            R_all.append(np.column_stack(cols) if cols else np.zeros((len(t), 0), dtype))
        blk = self.blocks()
        out = []
        for i in (0, 1):
            Ri = np.vstack([R[d == i] for R, d in zip(R_all, self.dim)])
            bi = np.concatenate([b[d == i] for b, d in zip(blk, self.dim)])
            out.append((Ri, bi))
        return out, G


# ------------------------------------------------------------------ likelihood ----
def fit_target(R, blk, nb_total, G, alpha_fixed=None, mu0=None):
    """Maximise sum log(lambda) - integral for one target dimension. Returns (mu, alpha, loglik, lam)."""
    L = np.full(nb_total, BLOCK)
    counts = np.bincount(blk, minlength=nb_total).astype(float)
    P = R.shape[1]
    free_alpha = alpha_fixed is None and P > 0
    a_fix = np.zeros(P) if alpha_fixed is None else np.asarray(alpha_fixed, float)
    base = None if free_alpha else (R @ a_fix if P else np.zeros(len(blk)))
    Gfix = float(G @ a_fix) if P else 0.0

    def unpack(th):
        return th[:nb_total], (th[nb_total:] if free_alpha else a_fix)

    def f(th):
        mu, a = unpack(th)
        lam = mu[blk] + (R @ a if free_alpha else base)
        lam = np.maximum(lam, 1e-300)
        inv = 1.0 / lam
        val = -np.log(lam).sum() + L @ mu + (G @ a if free_alpha else Gfix)
        gmu = -np.bincount(blk, inv, minlength=nb_total) + L
        if free_alpha:
            return val, np.concatenate([gmu, -(R.T @ inv) + G])
        return val, gmu

    mu_init = mu0 if mu0 is not None else np.maximum(counts / BLOCK * (0.5 if free_alpha else 1.0), 1e-6)
    th0 = np.concatenate([mu_init, np.full(P, 0.05)]) if free_alpha else mu_init
    if not free_alpha and P == 0:                        # Poisson: closed form
        mu = np.maximum(counts / BLOCK, 1e-12)
        lam = mu[blk]
        return mu, a_fix, float(np.log(lam).sum() - L @ mu), lam
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(1e-12, None)] * len(th0),
                   options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-13, "gtol": 1e-9})
    mu, a = unpack(res.x)
    lam = mu[blk] + (R @ a if free_alpha else base)
    return mu, np.array(a, float), float(-res.fun), lam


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


def fit_model(train, val, betas, label, dtype):
    """Fit on train (both targets), score on validation with the kernel held fixed."""
    K = len(betas)
    tr_design, Gt = train.design(betas, dtype)
    nbt = train.nb * len(train.days)
    res = {"model": label, "betas": list(map(float, betas)), "alpha": np.zeros((2, 2, K)),
           "alpha_se": np.full((2, 2, K), np.nan), "loglik_train": 0.0, "mu": []}
    for i, (R, blk) in enumerate(tr_design):
        if K:
            mu, a, ll, lam = fit_target(R, blk, nbt, Gt)
            se = alpha_se(R, blk, nbt, lam, a)
            res["alpha"][i] = a.reshape(2, K)
            res["alpha_se"][i] = se.reshape(2, K)
        else:
            mu, a, ll, lam = fit_target(R, blk, nbt, Gt, alpha_fixed=np.zeros(0))
        res["loglik_train"] += ll
        res["mu"].append(mu.reshape(len(train.days), train.nb))
    res["n_params"] = 2 * nbt + 4 * K + (1 if label == "exp" else 0)
    res["aic"] = 2 * res["n_params"] - 2 * res["loglik_train"]
    A = res["alpha"].sum(axis=2) if K else np.zeros((2, 2))
    res["branching"] = A
    res["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(A))))
    if val is not None and val.n_events:
        vd, Gv = val.design(betas, dtype)
        nbv = val.nb * len(val.days)
        llv = 0.0
        for i, (R, blk) in enumerate(vd):
            a = res["alpha"][i].reshape(-1) if K else np.zeros(0)
            llv += fit_target(R, blk, nbv, Gv, alpha_fixed=a)[2]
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
        "block_seconds": BLOCK, "train_days": train.days, "validation_days": val.days if val else [],
        "loglik_train": res["loglik_train"], "loglik_val": res.get("loglik_val"),
        "n_params": res["n_params"], "aic": res["aic"],
        "note": "alpha_ijk = expected number of type-i events triggered by one type-j event via decay k. "
                "i, j: 0 = buy, 1 = sell.",
    }


def main():
    ap = argparse.ArgumentParser(description="Bivariate Hawkes MLE (task 2.1)")
    ap.add_argument("--market", required=True, choices=["iex", "binance"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--include-midpoint", action="store_true", help="IEX robustness: tick-signed midpoint trades")
    ap.add_argument("--max-days", type=int, default=None, help="use only the first N training days (memory)")
    a = ap.parse_args()
    cfg = ev.load_config(a.config)
    tr_days = ev.days(cfg, a.market, sets=("train",))
    va_days = ev.days(cfg, a.market, sets=("validation",))
    if a.max_days:
        tr_days = tr_days[: a.max_days]
    if not tr_days:
        sys.exit("No training days found.")
    dtype = np.float32 if a.market == "binance" else np.float64
    t0 = time.time()
    train = ev_set = DaySet(cfg, a.market, tr_days, a.include_midpoint)
    val = DaySet(cfg, a.market, va_days, a.include_midpoint) if va_days else None
    print(f"{a.market}: {len(tr_days)} training days ({train.n_events:,} events), "
          f"{len(va_days)} validation days ({val.n_events if val else 0:,} events)")

    results = [fit_model(train, val, [], "poisson", dtype)]
    print(f"  poisson   done ({time.time() - t0:,.0f}s)")
    best = None
    for b in EXP_GRID:
        r = fit_model(train, val, [b], "exp", dtype)
        print(f"  exp beta={b:9.3f}/s  loglik {r['loglik_train']:,.1f}  branching {r['spectral_radius']:.3f}")
        if best is None or r["loglik_train"] > best["loglik_train"]:
            best = r
    results.append(best)
    results.append(fit_model(train, val, SUMEXP_BETAS, "sumexp", dtype))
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
    print(f"\nlog-likelihood gains are nats per event versus the Poisson model with the same baseline.")
    print(f"spectral radius < 1 means the process is stationary (each event triggers < 1 event on average).")
    print(f"Files: {out}")


if __name__ == "__main__":
    main()
