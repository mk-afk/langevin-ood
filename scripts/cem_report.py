"""Cross-entropy baseline against SAC and against the Langevin planner, on the main experiment's agents and episodes."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

LO, HI = experiments.TRAIN_RANGE
df = pd.concat([analysis.load("results/halfcheetah_main.*.jsonl"), analysis.load("results/halfcheetah_cem.*.jsonl")])
df["axis"] = df.apply(analysis.axis_of, axis=1)
df["shift"] = df.apply(lambda r: 1.0 if r.axis == "nominal" else r[r.axis], axis=1)
df["in_range"] = (df["shift"] >= LO - 1e-9) & (df["shift"] <= HI + 1e-9)
groups = {"in range": df.in_range,
          "under-powered": ~df.in_range & (((df.axis == "mass") & (df["shift"] > 1)) | ((df.axis == "gear") & (df["shift"] < 1))),
          "over-powered": ~df.in_range & (((df.axis == "mass") & (df["shift"] < 1)) | ((df.axis == "gear") & (df["shift"] > 1))),
          "out of range, all": ~df.in_range}
out = {}
for g, mask in groups.items():
    conds = list(dict.fromkeys(df[mask].cond)); out[g] = {}
    for label, ref in [("CEM-Ens+Pen", "SAC"), ("Langevin-Ens+Pen", "SAC"), ("Langevin-Ens+Pen", "CEM-Ens+Pen")]:
        per_seed = []
        for s in sorted(df.seed.unique()):
            a = df[(df.label == label) & (df.seed == s) & df.cond.isin(conds)].drop_duplicates("cond").set_index("cond")
            b = df[(df.label == ref) & (df.seed == s) & df.cond.isin(conds)].drop_duplicates("cond").set_index("cond")
            if len(a) < len(conds) or len(b) < len(conds): continue
            per_seed.append(np.stack([np.asarray(a.loc[c, "returns"]) - np.asarray(b.loc[c, "returns"]) for c in conds]).mean(0))
        m, lo, hi = analysis.hierarchical_ci(per_seed)
        out[g][f"{label} - {ref}"] = dict(diff=m, lo=lo, hi=hi, n_agents=len(per_seed), per_agent=[round(float(x.mean())) for x in per_seed])
        print(f"{g:18s} {label + ' - ' + ref:34s} {m:+6.0f} [{lo:+5.0f}, {hi:+5.0f}]  agents {len(per_seed)}  {out[g][f'{label} - {ref}']['per_agent']}")
json.dump(out, open("results/summary/halfcheetah_cem.json", "w"), indent=1)
