"""Every number the final report quotes from the main HalfCheetah experiments, for all agents present."""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

LO, HI = experiments.TRAIN_RANGE
seeds = sorted(int(d.rsplit("seed", 1)[1]) for d in glob.glob("runs/halfcheetah/seed*"))
print("agents:", seeds)
for s in seeds:
    sel = json.load(open(f"runs/halfcheetah/seed{s}/selection.json")); mm = json.load(open(f"runs/halfcheetah/seed{s}/model_metrics.json"))
    cand = sel["candidates"]; pick = next((c for c in cand if isinstance(c, dict) and sel["selected"] in str(c.get("path", c.get("ckpt", "")))), None)
    print(f"  seed {s}: selected {sel['selected']} | candidates {cand if pick is None else pick} | model val mse ens {mm['val_mse_ensemble']:.4f} single {mm['val_mse_single']:.4f}")

df = pd.concat([analysis.load(f"results/halfcheetah_{e}.*.jsonl") for e in ("main", "adapt", "floor", "critic")])
df["axis"] = df.apply(analysis.axis_of, axis=1)
df["shift"] = df.apply(lambda r: 1.0 if r.axis == "nominal" else r[r.axis], axis=1)
df["in_range"] = (df["shift"] >= LO - 1e-9) & (df["shift"] <= HI + 1e-9)
groups = {"in": df.in_range,
          "under": ~df.in_range & (((df.axis == "mass") & (df["shift"] > 1)) | ((df.axis == "gear") & (df["shift"] < 1))),
          "over": ~df.in_range & (((df.axis == "mass") & (df["shift"] < 1)) | ((df.axis == "gear") & (df["shift"] > 1)))}

def diff(label, ref, conds):
    per_seed = []
    for s in sorted(df.seed.unique()):
        a = df[(df.label == label) & (df.seed == s) & df.cond.isin(conds)]; b = df[(df.label == ref) & (df.seed == s) & df.cond.isin(conds)]
        if a.empty or b.empty: continue
        a, b = a.drop_duplicates("cond").set_index("cond"), b.drop_duplicates("cond").set_index("cond")
        per_seed.append(np.stack([np.asarray(a.loc[c, "returns"]) - np.asarray(b.loc[c, "returns"]) for c in conds]).mean(0))
    m, lo, hi = analysis.hierarchical_ci(per_seed)
    return m, lo, hi, [round(float(x.mean())) for x in per_seed]

print("\npairwise differences (method - reference):")
for g, mask in groups.items():
    conds = list(dict.fromkeys(df[mask].cond))
    for lab, ref in [("Langevin-Ens", "Langevin-Det"), ("Langevin-Ens+Pen", "Langevin-Ens"), ("Langevin-Critic", "SAC"), ("Langevin-Ens+Pen", "Langevin-Critic"),
                     ("Langevin-Ens+Pen", "SAC"), ("Langevin-Ens+Adapt", "SAC"), ("SAC via planner (K=0)", "SAC")]:
        m, lo, hi, ps = diff(lab, ref, conds)
        print(f"  {g:5s} {lab + ' - ' + ref:40s} {m:+7.0f} [{lo:+6.0f}, {hi:+6.0f}]  per agent {ps}")
# per-condition signs for the adapting planner on the under-powered conditions
conds = list(dict.fromkeys(df[groups['under']].cond))
for c in conds:
    m, lo, hi, ps = diff("Langevin-Ens+Adapt", "SAC", [c]); print(f"  adapt, {c:28s} {m:+6.0f} [{lo:+.0f}, {hi:+.0f}]")

err = pd.read_csv("results/summary/halfcheetah_model_error.csv")
nom = err[err.axis == "nominal"].iloc[0]; e0, d0 = nom.err_frozen, nom.disagreement
print("\nmodel error and disagreement, ratio to nominal:")
for ax, v in [("mass", 0.3), ("mass", 3.0), ("gear", 0.4), ("gear", 0.5), ("gear", 1.5), ("gear", 2.0), ("mass", 1.5), ("mass", 2.0), ("gear", 0.7)]:
    r = err[(err.axis == ax) & np.isclose(err[ax], v)].iloc[0]
    print(f"  {ax} {v}: error {r.err_frozen:.3f} ({r.err_frozen / e0:.2f}x), adapted {r.err_adapted:.3f} (-{100 * (1 - r.err_adapted / r.err_frozen):.0f}%), disagreement {r.disagreement / d0:.2f}x")
