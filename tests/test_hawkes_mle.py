"""tests/test_hawkes_mle.py - checks hawkes_mle.py: excitation sums against brute force, and recovery of
known parameters from a simulated bivariate sum-of-exponentials Hawkes process.
Run from the project folder:  python tests\test_hawkes_mle.py"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "hawkes")); sys.path.insert(0, str(ROOT / "src" / "data"))
import hawkes_mle as H

rng = np.random.default_rng(42)
# 1) excitation vs brute force
t = np.sort(rng.uniform(0, 50, 400)); m = (rng.random(400) < .5).astype(float)
for b in (1000, 10, 0.1):
    bf = np.array([np.sum(m[:n] * b * np.exp(-b * (t[n] - t[:n]))) for n in range(len(t))])
    err = np.max(np.abs(H.excitation(t, m, b) - bf)) / b
    print(f"excitation beta {b:g}: max abs error / beta = {err:.1e}", "OK" if err < 1e-9 else "BAD")

# 2) simulate bivariate sum-exp Hawkes with piecewise mu (session 23400 s, 13 blocks)
betas = np.array(H.SUMEXP_BETAS); K = len(betas)
A = np.zeros((2, 2, K))
A[0, 0, 2], A[0, 0, 4] = 0.30, 0.10      # buy<-buy: 0.1 s and 10 s
A[1, 1, 2], A[1, 1, 3] = 0.25, 0.10      # sell<-sell
A[0, 1, 1] = 0.05                         # buy<-sell at 10 ms
A[1, 0, 3] = 0.05                         # sell<-buy at 1 s
def simulate(T=23400.0, seed=0):
    r = np.random.default_rng(seed)
    mu = r.uniform(0.15, 0.45, size=(2, 13))
    S = np.zeros((2, K)); t = 0.0; out_t, out_d = [], []
    while True:
        blk = min(int(t // 1800), 12)
        M = mu[:, blk:].max(axis=1).sum() + np.einsum("ijk,jk->", A, S)
        dt = r.exponential(1 / M); S *= np.exp(-betas * dt); t += dt
        if t >= T: break
        blk = min(int(t // 1800), 12)
        lam = mu[:, blk] + np.einsum("ijk,jk->i", A, S)
        u = r.random() * M
        if u < lam.sum():
            d = 0 if u < lam[0] else 1
            out_t.append(t); out_d.append(d); S[d] += betas
    return np.array(out_t), np.array(out_d), mu
class Fake(H.DaySet):
    def __init__(self, days):
        self.market, self.days, self.lo, self.hi, self.nb, self.block = "iex", [f"d{i}" for i in range(len(days))], 0.0, 23400.0, 13, 1800.0
        self.t = [d[0] for d in days]; self.dim = [d[1] for d in days]; self.n_events = sum(len(x) for x in self.t)
t0 = time.time()
sims = [simulate(seed=s) for s in range(4)]
train, val = Fake([s[:2] for s in sims[:3]]), Fake([s[:2] for s in sims[3:]])
print(f"simulated {train.n_events:,} train / {val.n_events:,} val events in {time.time()-t0:.0f}s")
r0 = H.fit_model(train, val, [], "poisson", np.float64)
r1 = H.fit_model(train, val, list(betas), "sumexp", np.float64)
re = max((H.fit_model(train, val, [b], "exp", np.float64) for b in H.EXP_GRID), key=lambda r: r["loglik_train"])
print(f"fits done {time.time()-t0:.0f}s")
names = ["buy", "sell"]
for i in (0, 1):
    for j in (0, 1):
        print(f"{names[i]}<-{names[j]}  true", np.round(A[i, j], 3), " fit", np.round(r1["alpha"][i, j], 3), " se", np.round(r1["alpha_se"][i, j], 3))
print("true branching\n", A.sum(2), "\nfit branching\n", np.round(r1["branching"], 3))
mu_true = np.stack([s[2] for s in sims[:3]], axis=1)   # (2, days, 13)
mu_fit = np.stack(r1["mu"])
print("mu: mean abs error", np.abs(mu_fit - mu_true).mean().round(4), " (true mean", mu_true.mean().round(3), ")")
nv = val.n_events
for r in (r0, re, r1):
    print(f"{r['model']:8s} betas {np.round(r['betas'],3)}  val loglik/event {r['loglik_val']/nv:.4f}  spectral {r['spectral_radius']:.3f}")
# coverage check: |fit-true|/se for nonzero true params
z = [(r1["alpha"][i,j,k]-A[i,j,k])/r1["alpha_se"][i,j,k] for i in (0,1) for j in (0,1) for k in range(K) if A[i,j,k]>0 and np.isfinite(r1["alpha_se"][i,j,k])]
print("z-scores of true nonzero alphas:", np.round(z, 2))
