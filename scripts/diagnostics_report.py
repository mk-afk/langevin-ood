"""What the optimizer expected versus what it got: model-predicted improvement of the plan against realized return gain.

For every planner decision the harness logs J(SAC's plan) and J(executed plan) under the planner's own model
(ret_sac, ret_plan; episode means).  Expected gain = mean over decisions of J(plan) - J(SAC's plan), as a % of
J(SAC's plan).  Realized gain = return minus SAC's return on the same initial state, as a % of SAC's return.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis

rows = []
for exp in ("main", "shifts"):
    for f in sorted(__import__("glob").glob(f"results/halfcheetah_{exp}.*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r["label"] not in ("SAC", "Langevin-Ens+Pen"): continue
            key = json.dumps(r["phys"], sort_keys=True)
            info = r.get("info") or {}
            rows.append(dict(exp=exp, seed=r["seed"], cond=key, label=r["label"], returns=np.asarray(r["returns"], float),
                             jp=np.asarray(info.get("ret_plan", [np.nan] * len(r["returns"])), float),
                             js=np.asarray(info.get("ret_sac", [np.nan] * len(r["returns"])), float)))
df = pd.DataFrame(rows)
err = pd.read_csv("results/summary/halfcheetah_model_error.csv")
e0 = float(err[err.axis == "nominal"].err_frozen.iloc[0])
def err_of(phys):
    p = {**dict(mass=1.0, gear=1.0, friction=1.0, slope=0.0, damping=1.0, integrator="default", dt_mult=1.0), **json.loads(phys)}
    m = err
    for k, v in p.items():
        m = m[m[k].astype(str) == str(v)] if k == "integrator" else m[np.isclose(m[k].astype(float), float(v))]
    return float(m.err_frozen.iloc[0]) / e0
out = []
for (exp, cond), g in df.groupby(["exp", "cond"]):
    if '"implicitfast"' in cond: continue
    if exp == "shifts" and cond == "{}": continue
    exp_gain, real_gain, per_seed = [], [], []
    for s, gs in g.groupby("seed"):
        p = gs[gs.label == "Langevin-Ens+Pen"]; q = gs[gs.label == "SAC"]
        if p.empty or q.empty: continue
        p, q = p.iloc[0], q.iloc[0]
        exp_gain.append(np.mean(100 * (p.jp - p.js) / np.abs(p.js)))
        per_seed.append(100 * (p.returns - q.returns) / q.returns.mean())
    m, lo, hi = analysis.hierarchical_ci(per_seed)
    ph = {**dict(mass=1.0, gear=1.0, friction=1.0, slope=0.0, damping=1.0, integrator="default", dt_mult=1.0), **json.loads(cond)}
    out.append(dict(exp=exp, cond=cond, **ph, err=err_of(cond), expected=float(np.mean(exp_gain)), realized=m, lo=lo, hi=hi, n=len(per_seed)))
o = pd.DataFrame(out).sort_values("err")
pd.set_option("display.width", 200)
print(o.to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
for name, sel in [("error < 1.25x", o.err < 1.25), ("1.25-2x", (o.err >= 1.25) & (o.err < 2)), ("> 2x", o.err >= 2)]:
    print(f"{name:14s} expected {o[sel].expected.mean():5.2f}%  realized {o[sel].realized.mean():5.2f}%  n={sel.sum()}")
from scipy.stats import spearmanr
print("Spearman expected vs error:", spearmanr(o.err, o.expected))
o.to_csv("results/summary/halfcheetah_expected_vs_realized.csv", index=False)
