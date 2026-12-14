"""Does the planner's in-range gain survive longer SAC training?  (exploratory, outside the proposal and the report)

For each stopping time T it prints SAC's in-range return, the paired gain of the zero-step control and of the
planner with 6 and 12 Langevin steps (two-level bootstrap over agents and episodes, as in the report), and
SAC's own rate of improvement around T, so a gain can be read as "this many more training steps".
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis

R = "runs_long"
LABELS = [("SAC via planner (K=0)", "zero-step control"), ("Langevin-Ens+Pen", "planner, 6 steps"), ("Ens+Pen K=12", "planner, 12 steps")]


def paired(df, label, ref):
    """Mean paired difference label - ref over the in-range conditions, with a 95% interval and per-agent means."""
    per_seed = []
    for seed, g in df[df.label == label].groupby("seed"):
        s = df[(df.label == ref) & (df.seed == seed)].set_index("cond")
        per_seed.append(np.stack([r.returns - s.loc[r.cond, "returns"] for _, r in g.iterrows()]).mean(0))
    m, lo, hi = analysis.hierarchical_ci(per_seed)
    return m, lo, hi, [float(x.mean()) for x in per_seed]


def slope(T, seeds, window=100_000):
    """SAC's own improvement around T: least-squares slope of the training-time evaluations, return per 1,000 steps."""
    out = []
    for s in seeds:
        log = pd.read_csv(f"{R}/train/halfcheetah/seed{s}/train_log.csv"); w = log[(log.step > T - window - 1) & (log.step <= T)]
        y = (w.eval_nominal + 4 * w.eval_corner_mean) / 5            # nominal and the four corners, equally weighted
        out.append(np.polyfit(w.step / 1000, y, 1)[0])
    return float(np.mean(out)), [float(x) for x in out]


rows = []
for T in (300, 600, 1000):
    files = glob.glob(f"results/halfcheetah_longrun{T}.*.jsonl")
    if not files:
        continue
    df = analysis.load(f"results/halfcheetah_longrun{T}.*.jsonl")
    need = ["SAC"] + [l for l, _ in LABELS]      # only agents whose four controllers have all five conditions finished
    seeds = [int(s) for s in sorted(df.seed.unique()) if all(len(df[(df.seed == s) & (df.label == l)]) == 5 for l in need)]
    df = df[df.seed.isin(seeds)]
    if not seeds:
        continue
    sac = df[df.label == "SAC"]
    sac_mean = float(np.mean([np.mean([r.mean() for r in g.returns]) for _, g in sac.groupby("seed")]))
    sel = [json.load(open(f"{R}/T{T * 1000}/halfcheetah/seed{s}/selection.json"))["selected"][4:12].lstrip("0") for s in seeds]
    mse = [json.load(open(f"{R}/T{T * 1000}/halfcheetah/seed{s}/model_metrics.json"))["val_mse_ensemble"] for s in seeds]
    sl, per = slope(T * 1000, seeds)
    print(f"\n=== stop at {T}k steps | agents {seeds} | selected checkpoints {sel} | SAC in range {sac_mean:.0f} "
          f"(per agent {[round(float(np.mean([r.mean() for r in g.returns]))) for _, g in sac.groupby('seed')]})")
    print(f"    SAC's own improvement over the last 100k steps: {sl:+.2f} return per 1,000 steps (per agent {[round(x, 2) for x in per]})"
          f" | model validation error {np.round(mse, 4).tolist()}")
    for label, name in LABELS:
        if label not in set(df.label):
            continue
        m, lo, hi, ps = paired(df, label, "SAC")
        eq = f"about {m / sl:,.0f}k more training steps" if sl > 0 else "n/a (SAC not improving)"
        print(f"    {name:18s} {m:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]  {100 * m / sac_mean:+5.2f}% of SAC  per agent {[round(x) for x in ps]}  = {eq}")
        rows.append(dict(stop_at_k=T, method=name, gain=m, lo=lo, hi=hi, pct_of_sac=100 * m / sac_mean, sac_return=sac_mean,
                         sac_slope_per_1k=sl, per_agent=json.dumps([round(x, 1) for x in ps])))
    if {"Ens+Pen K=12", "Langevin-Ens+Pen"} <= set(df.label):
        m, lo, hi, ps = paired(df, "Ens+Pen K=12", "Langevin-Ens+Pen")
        print(f"    12 steps minus 6   {m:+7.1f} [{lo:+7.1f}, {hi:+7.1f}]  per agent {[round(x) for x in ps]}")
if rows:
    os.makedirs("results/summary", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/summary/halfcheetah_longrun.csv", index=False)
