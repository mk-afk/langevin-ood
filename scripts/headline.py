"""Headline numbers for the write-up: in-range and out-of-range averages of (planner - SAC)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

p = argparse.ArgumentParser(); p.add_argument("--env", default="halfcheetah"); a = p.parse_args()
LO, HI = experiments.TRAIN_RANGE
frames = [analysis.load(f"results/{a.env}_{e}.*.jsonl") for e in ("main", "adapt", "floor")]
df = pd.concat([f for f in frames if len(f)])
df["axis"] = df.apply(analysis.axis_of, axis=1)
df["shift"] = df.apply(lambda r: 1.0 if r.axis == "nominal" else r[r.axis], axis=1)
df["in_range"] = (df["shift"] >= LO - 1e-9) & (df["shift"] <= HI + 1e-9)
groups = {"in range (0.9-1.1)": df.in_range,
          "out of range, all": ~df.in_range,
          "out of range, mass": ~df.in_range & (df.axis == "mass"),
          "out of range, gear": ~df.in_range & (df.axis == "gear"),
          "out of range, under-powered (mass up or gear down)": ~df.in_range & (((df.axis == "mass") & (df["shift"] > 1)) | ((df.axis == "gear") & (df["shift"] < 1))),
          "out of range, over-powered (mass down or gear up)": ~df.in_range & (((df.axis == "mass") & (df["shift"] < 1)) | ((df.axis == "gear") & (df["shift"] > 1)))}
out = {}
sac = df[df.label == "SAC"]
for gname, mask in groups.items():
    conds = list(dict.fromkeys(df[mask].cond))
    s = sac[sac.cond.isin(conds)]
    sac_mean = float(np.mean([r.mean() for r in s.returns]))
    out[gname] = dict(n_conditions=len(conds), sac_mean=sac_mean, methods={})
    print(f"\n{gname}: {len(conds)} conditions, SAC mean return {sac_mean:,.0f}")
    for label in [l for l in dict.fromkeys(df.label) if l != "SAC"]:
        d = df[(df.label == label) & df.cond.isin(conds)]
        per_seed = []
        for seed, g in d.groupby("seed"):
            sg = s[s.seed == seed].set_index("cond")
            diffs = np.stack([r.returns - sg.loc[r.cond, "returns"] for _, r in g.iterrows()])     # [conditions, episodes]
            per_seed.append(diffs.mean(0))                                                          # per episode index, averaged over conditions
        mean, lo, hi = analysis.hierarchical_ci(per_seed)
        out[gname]["methods"][label] = dict(diff=mean, lo=lo, hi=hi, pct_of_sac=100 * mean / sac_mean, per_seed=[float(x.mean()) for x in per_seed])
        print(f"   {label:22s} {mean:+7.0f}  [{lo:+6.0f}, {hi:+6.0f}]   ({100 * mean / sac_mean:+5.1f}% of SAC)   per agent: {[round(float(x.mean())) for x in per_seed]}")
os.makedirs("results/summary", exist_ok=True)
json.dump(out, open(f"results/summary/{a.env}_headline.json", "w"), indent=1)
