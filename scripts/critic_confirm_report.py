"""Critic-only control: replication on fresh episodes (eval seed 2027, 20 per agent and condition), and pooled with
the first run (eval seed 2026, 10 per agent and condition).  In-range conditions only, all agents."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis

first = pd.concat([analysis.load("results/halfcheetah_main.*.jsonl"), analysis.load("results/halfcheetah_critic.*.jsonl")])
rep = analysis.load("results/halfcheetah_critic_confirm.*.jsonl")
conds = list(dict.fromkeys(rep.cond))
first = first[first.cond.isin(conds)]
out = {}
def per_seed_diffs(df, label, ref):
    res = {}
    for s in sorted(df.seed.unique()):
        a = df[(df.label == label) & (df.seed == s)].drop_duplicates("cond").set_index("cond")
        b = df[(df.label == ref) & (df.seed == s)].drop_duplicates("cond").set_index("cond")
        if len(a) < len(conds) or len(b) < len(conds): continue
        res[s] = np.stack([np.asarray(a.loc[c, "returns"]) - np.asarray(b.loc[c, "returns"]) for c in conds]).mean(0)
    return res
for label, ref in [("Langevin-Critic", "SAC"), ("Langevin-Ens+Pen", "SAC"), ("Langevin-Ens+Pen", "Langevin-Critic")]:
    r2, r1 = per_seed_diffs(rep, label, ref), per_seed_diffs(first, label, ref)
    m, lo, hi = analysis.hierarchical_ci(list(r2.values()))
    pooled = [np.concatenate([r1[s], r2[s]]) for s in sorted(r2) if s in r1]
    mp, lop, hip = analysis.hierarchical_ci(pooled)
    key = f"{label} - {ref}"
    out[key] = dict(replication=dict(diff=m, lo=lo, hi=hi, per_agent=[round(float(v.mean())) for v in r2.values()]),
                    pooled=dict(diff=mp, lo=lop, hi=hip, per_agent=[round(float(v.mean())) for v in pooled]))
    print(f"{key:36s} replication {m:+6.0f} [{lo:+5.0f}, {hi:+5.0f}] per agent {out[key]['replication']['per_agent']}"
          f" | pooled {mp:+6.0f} [{lop:+5.0f}, {hip:+5.0f}] per agent {out[key]['pooled']['per_agent']}")
sac = rep[rep.label == "SAC"]; print("SAC in-range mean (replication):", round(float(np.mean([r.mean() for r in sac.returns]))))
json.dump(out, open("results/summary/halfcheetah_critic_confirm.json", "w"), indent=1)
