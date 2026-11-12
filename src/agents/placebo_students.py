r"""
placebo_students.py  -  EXPLORATORY: do RL students taught by placebo teachers behave like the placebo schedules?

The 200-placebo permutation test (placebo_permutation.py) was run on the volatility-adaptive schedule (the teacher).
This script checks whether it carries over to the students of teacher.py: for the standard forecast, the real
Hawkes forecast and the first K of the same placebos (shuffle k, seed (day, k), shuffle 0 = the placebo of the test
plans), it builds the teacher, trains an imitation-only student exactly as teacher.py does (4,000 demonstration
episodes on the 13 training days, demonstration seed 777, 30 epochs, network 64-64, seed 0, action range 30x), and
evaluates the student on the 2,271 episodes of validation, second and third test (lambda 0.02). Every student uses
the same input slot (lrv_hshuf_<h>), filled with its own teacher's forecast on its own level, so the students
differ only in the forecast. No RL fine-tuning (the fine-tuning changed the students by -0.009 to +0.006 bps).

Output: results\tables\placebo_students_{episodes,summary}.csv and the comparison with the schedule placebos
(results\tables\placebo_permutation_validation_test2_test3_shuffles.csv, written earlier).
Run from the project folder:  python src\agents\placebo_students.py --placebos 20
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for sub in ("data", "env", "benchmarks", "eval", "signal"):
    sys.path.insert(0, str(HERE.parent / sub))
sys.path.insert(0, str(HERE))
import train_ppo as T  # noqa: E402
from train_ppo import ExecutionEnv, TwapRelative, PPO, torch, ev  # noqa: E402
from teacher import demonstrations, fit  # noqa: E402
from adaptive_ac import adaptive_policy  # noqa: E402
from evaluate import run_batched, model_policy  # noqa: E402
import risk_horizons as RH  # noqa: E402
from forecast_decomposition import predict_z  # noqa: E402
from placebo_permutation import shuffled_forecast  # noqa: E402
from pooled_risk import stat  # noqa: E402

ROOT = ev.ROOT
MARKET = "binance"
SPLITS = ["validation", "test2", "test3"]
COLS = [f"lrv_hshuf_{h}" for h in (10, 60, 300)]
BATCH = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebos", type=int, default=20)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--action-range", type=float, default=30.0)
    a = ap.parse_args()
    torch.set_num_threads(2)
    t0 = time.time()
    cfg = ev.load_config(None)
    c, gamma, _ = T.load_calibration(MARKET)
    sig = ROOT / "data" / "processed" / "signal" / MARKET
    train_days = c["calibration_days"]
    eval_sets = {s: (c["evaluation_days"] if s == "validation" else ev.days(cfg, MARKET, (s,), need_book=True))
                 for s in SPLITS}
    eval_days = sum(eval_sets.values(), [])

    def frame(d):
        head = pd.read_csv(sig / f"{d}.csv.gz", nrows=0).columns
        return pd.read_csv(sig / f"{d}.csv.gz", usecols=["t_sec", "mid"] + [x for x in RH.BASE + RH.HAWKES if x in head])

    frames = {d: frame(d) for d in train_days + eval_days}
    A = pd.concat([frames[d] for d in train_days], ignore_index=True)
    base = [x for x in RH.BASE if x in A]
    hawk = base + [x for x in RH.HAWKES if x in A]
    names = ["base", "hawkes"] + [f"shuf{k}" for k in range(a.placebos)]
    models, fc = {}, {n: {} for n in names}          # fc[name][(day, h)] = forecast
    for h in RH.HORIZONS:
        yA = np.concatenate([RH.realised(frames[d], h) for d in train_days])
        cc = 0.01 * np.nanmean(yA)
        mb = RH.LogModel(base, RH.LOG_BASE, A, yA, cc)
        mh = RH.LogModel(hawk, RH.LOG_BASE + RH.LOG_HAWKES, A, yA, cc)
        cols = mh.cols + mh.logs
        hk = np.array([i for i, cn in enumerate(cols)
                       if (i < len(mh.cols) and cn not in base) or (i >= len(mh.cols) and cn in RH.LOG_HAWKES)])
        models[h] = (mb, mh, hk)
        for d, f in frames.items():
            Z = mh.z(f)
            fc["base"][(d, h)] = mb.predict(f)
            fc["hawkes"][(d, h)] = predict_z(mh, Z)
            for k in range(a.placebos):
                fc[f"shuf{k}"][(d, h)] = shuffled_forecast(mh, Z, hk, d, k)
    del A
    sigma2 = c["sigma_bps_per_sqrt_sec"] ** 2
    eta = max(c["temporary_impact"]["eta_bps"], 1e-9)
    scale = {}
    for n in names:
        scale[n] = {}
        for h in RH.HORIZONS:
            num = den = 0.0
            for d in train_days:
                ok = np.isfinite(RH.realised(frames[d], h))
                num += fc[n][(d, h)][ok].sum()
                den += ok.sum()
            scale[n][h] = sigma2 / (num / den)
    del frames
    print(f"forecasts of {len(names)} teachers on {len(train_days)} training and {len(eval_days)} evaluation days "
          f"({time.time() - t0:.0f} s)", flush=True)

    env_dir = ROOT / "data" / "processed" / "env" / MARKET
    data = {d: dict(np.load(env_dir / f"{d}.npz")) for d in train_days + eval_days}
    train = {d: data[d] for d in train_days}
    evald = {d: data[d] for d in eval_days}
    Q = 2.0 * c["median_depth"]
    kw = dict(horizon=c["horizon_sec"], decision=10, Q=Q, perm_impact_bps=gamma * Q, phi=0.0, feature_horizon=10,
              risk_lambda=a.lam, use_hawkes=False, extra_features=COLS, shuffle_features=[])
    episodes = []
    for s in SPLITS:
        ep = f"{MARKET}_eval_episodes.csv" if s == "validation" else f"{MARKET}_{s}_episodes.csv"
        episodes += list(pd.read_csv(ROOT / "results" / "benchmarks" / ep).itertuples(index=False, name=None))
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    res, fits = {}, []
    for n in names:
        t1 = time.time()
        for d in data:                                # the teacher's forecast into the shared slot
            for h in RH.HORIZONS:
                f_ = fc[n][(d, h)]
                data[d][f"rvf_hshuf_{h}"] = f_.astype(np.float32)
                data[d][f"lrv_hshuf_{h}"] = np.log(np.maximum(f_ * scale[n][h], 1e-12)).astype(np.float32)
        sc = {"hshuf": scale[n]}
        stats_ = ExecutionEnv(MARKET, train_days, data=train, **kw).stats
        env = TwapRelative(ExecutionEnv(MARKET, train_days, data=train, seed=12345, stats=stats_, **kw), a.action_range)
        teacher = adaptive_policy("hshuf", a.lam, eta, sigma2, sc)
        O, Ac, G, clip = demonstrations(env, teacher, a.episodes, a.action_range, np.random.default_rng(777))
        venv = T.DummyVecEnv([lambda: T.Monitor(TwapRelative(ExecutionEnv(MARKET, train_days, data=train, seed=0,
                                                                          stats=stats_, **kw), a.action_range))])
        model = PPO("MlpPolicy", venv, seed=0, device="cpu", verbose=0,
                    policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.5))
        r2a, r2v = fit(model, O, Ac, G, a.epochs, 1e-3, 0, -1.5)
        envs = [ExecutionEnv(MARKET, eval_days, data=evald, stats=stats_, **kw) for _ in range(BATCH)]
        r, _ = run_batched(envs, episodes, model_policy(model, a.action_range))
        rt, _ = run_batched(envs, episodes, teacher)
        res[n] = r["objective_bps"].to_numpy()
        res[n + "_teacher"] = rt["objective_bps"].to_numpy()
        res["day"] = r["day"].to_numpy()
        fits.append(dict(name=n, R2_actor=r2a, R2_critic=r2v, clipped=clip, student=res[n].mean(),
                         teacher=res[n + "_teacher"].mean()))
        print(f"  {n:7s}: student copies teacher with R2 {100 * r2a:.1f}%; objective student {res[n].mean():.4f}, "
              f"teacher {res[n + '_teacher'].mean():.4f} ({time.time() - t1:.0f} s)", flush=True)
        pd.DataFrame(res).to_csv(out / "placebo_students_episodes.csv", index=False)
        pd.DataFrame(fits).to_csv(out / "placebo_students_fit.csv", index=False)

    day = res["day"]
    b = res["base"]
    real = res["hawkes"] - b
    S = np.array([(res[f"shuf{k}"] - b).mean() for k in range(a.placebos)])
    Tch = np.array([(res[f"shuf{k}_teacher"] - res["base_teacher"]).mean() for k in range(a.placebos)])
    avg = np.mean([res[f"shuf{k}"] for k in range(a.placebos)], axis=0)
    st_real, st_avg = stat(real, day), stat(res["hawkes"] - avg, day)
    p = (1 + int((S <= real.mean()).sum())) / (1 + a.placebos)
    print(f"\n================ imitation students, lambda {a.lam:g}, {len(b)} episodes, {len(np.unique(day))} days ================")
    print(f"  Hawkes-taught minus standard-taught student: {real.mean():+.4f} bps (t {st_real['t']:.2f}, days "
          f"[{st_real['ci_day_lo']:+.4f}, {st_real['ci_day_hi']:+.4f}], {st_real['days_same_sign']} of {st_real['days']} days); "
          f"teachers {(res['hawkes_teacher'] - res['base_teacher']).mean():+.4f}")
    print(f"  {a.placebos} placebo-taught students minus standard-taught: mean {S.mean():+.4f}, sd {S.std(ddof=1):.4f}, "
          f"range {S.min():+.4f} to {S.max():+.4f}")
    print(f"  placebo students at least as good as the Hawkes-taught student: {int((S <= real.mean()).sum())} of "
          f"{a.placebos} -> permutation p = {p:.4f}")
    print(f"  Hawkes-taught minus the AVERAGE placebo-taught student: {st_avg['diff']:+.4f} (t {st_avg['t']:.2f}, days "
          f"[{st_avg['ci_day_lo']:+.4f}, {st_avg['ci_day_hi']:+.4f}], {st_avg['days_same_sign']} of {st_avg['days']} days)")
    print(f"  student gain vs its teacher's gain, over the {a.placebos} placebos: correlation {np.corrcoef(S, Tch)[0, 1]:.3f}, "
          f"mean absolute difference {np.abs(S - Tch).mean():.4f} bps")
    pd.DataFrame([dict(comparison="Hawkes-taught - standard-taught", **st_real),
                  dict(comparison="Hawkes-taught - average placebo-taught", **st_avg),
                  dict(comparison="permutation", diff=real.mean(), p=p, episodes=len(b)),
                  dict(comparison="placebo students vs their teachers", diff=float(np.abs(S - Tch).mean()),
                       p=float(np.corrcoef(S, Tch)[0, 1]))]).to_csv(out / "placebo_students_summary.csv", index=False)
    pd.DataFrame({"placebo": range(a.placebos), "student_gain": S, "teacher_gain": Tch}).to_csv(
        out / "placebo_students_shuffles.csv", index=False)
    print(f"\nFiles: {out}\\placebo_students_*.csv; {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
