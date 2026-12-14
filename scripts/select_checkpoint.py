"""Early stopping on in-distribution validation return.

Evaluates the periodic SAC checkpoints of a run under nominal physics and the four corners of the
training range (validation episodes use their own seed, never reused for testing) and installs the
best one as ``sac.pkl``.  The final-step parameters are kept as ``sac_final.pkl``.
"""
import argparse, glob, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lood import evaluate as ev, experiments, nets
from lood.envs import Phys

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--env", required=True)
p.add_argument("--last", type=int, default=6, help="how many of the most recent checkpoints to consider")
p.add_argument("--episodes", type=int, default=4)
a = p.parse_args()
ckpts = sorted(glob.glob(os.path.join(a.run, "checkpoints", "sac_*.pkl")))[-a.last:]
if not os.path.exists(os.path.join(a.run, "sac_final.pkl")):
    shutil.copy(os.path.join(a.run, "sac.pkl"), os.path.join(a.run, "sac_final.pkl"))
agent = ev.Agent(a.run, a.env)
table = []
for c in ckpts:
    agent.params = nets.load_tree(c)
    ctrl = ev.Controller(agent, dict(name="sac"))
    res = [ev.run_condition(a.env, Phys(**cond), ctrl, a.episodes, 555) for cond in experiments.ID_CONDITIONS]
    per_cond = [float(np.mean(r["returns"])) for r in res]
    full = float(np.mean([np.mean(np.array(r["lengths"]) == agent.spec.max_steps) for r in res]))
    table.append(dict(checkpoint=os.path.basename(c), mean=float(np.mean(per_cond)), worst_condition=float(np.min(per_cond)),
                      per_condition=per_cond, frac_full_length=full))
    print(f"{os.path.basename(c)}  mean {np.mean(per_cond):7.1f}  worst condition {np.min(per_cond):7.1f}  full-length episodes {full:.2f}", flush=True)
best = max(table, key=lambda r: r["mean"])
shutil.copy(os.path.join(a.run, "checkpoints", best["checkpoint"]), os.path.join(a.run, "sac.pkl"))
json.dump(dict(selected=best["checkpoint"], candidates=table), open(os.path.join(a.run, "selection.json"), "w"), indent=1)
print("selected", best["checkpoint"], f"(mean {best['mean']:.1f}, worst condition {best['worst_condition']:.1f})")
