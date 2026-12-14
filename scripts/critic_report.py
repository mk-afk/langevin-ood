"""Critic-only control: the same Langevin refinement on SAC's critic alone (no dynamics model).

Gains over SAC are computed exactly as in scripts/headline.py (per episode index, averaged over the conditions in a
group, two-level bootstrap), against the SAC and Langevin-Ens+Pen episodes of the main experiment, which start
from the same initial states (eval seed 2026).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

LO, HI = experiments.TRAIN_RANGE
df = pd.concat([analysis.load("results/halfcheetah_main.*.jsonl"), analysis.load("results/halfcheetah_critic.*.jsonl")])
df["axis"] = df.apply(analysis.axis_of, axis=1)
df["shift"] = df.apply(lambda r: 1.0 if r.axis == "nominal" else r[r.axis], axis=1)
df["in_range"] = (df["shift"] >= LO - 1e-9) & (df["shift"] <= HI + 1e-9)
groups = {"in range": df.in_range,
          "under-powered": ~df.in_range & (((df.axis == "mass") & (df["shift"] > 1)) | ((df.axis == "gear") & (df["shift"] < 1))),
          "over-powered": ~df.in_range & (((df.axis == "mass") & (df["shift"] < 1)) | ((df.axis == "gear") & (df["shift"] > 1))),
          "out of range, all": ~df.in_range}
out = {}
for gname, mask in groups.items():
    conds = list(dict.fromkeys(df[mask].cond)); out[gname] = {}
    sac_mean = float(np.mean([r.mean() for r in df[(df.label == "SAC") & df.cond.isin(conds)].returns]))
    print(f"\n{gname}: {len(conds)} conditions, SAC {sac_mean:,.0f}")
    for label, ref in [("Langevin-Critic", "SAC"), ("Langevin-Ens+Pen", "SAC"), ("Langevin-Ens+Pen", "Langevin-Critic")]:
        per_seed = []
        for seed in sorted(df.seed.unique()):
            a = df[(df.label == label) & (df.seed == seed) & df.cond.isin(conds)].set_index("cond")
            b = df[(df.label == ref) & (df.seed == seed) & df.cond.isin(conds)].set_index("cond")
            per_seed.append(np.stack([np.asarray(a.loc[c, "returns"]) - np.asarray(b.loc[c, "returns"]) for c in conds]).mean(0))
        m, lo, hi = analysis.hierarchical_ci(per_seed)
        key = f"{label} - {ref}"; out[gname][key] = dict(diff=m, lo=lo, hi=hi, pct_of_sac=100 * m / sac_mean, per_seed=[float(x.mean()) for x in per_seed])
        print(f"   {key:36s} {m:+7.0f} [{lo:+6.0f}, {hi:+6.0f}]  ({100 * m / sac_mean:+.1f}% of SAC)  per agent {[round(float(x.mean())) for x in per_seed]}")
json.dump(out, open("results/summary/halfcheetah_critic.json", "w"), indent=1)
