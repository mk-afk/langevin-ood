"""Positive control for the planner.

Halve the SAC actor's pre-tanh mean (a deliberately weakened prior) while keeping the critic and
the dynamics model.  If the planner works, refining this weakened policy's actions through the
model should recover a good part of the lost return, because here the model and the critic are
both right and only the prior is wrong.  Writes results/<env>_sanity_handicap.json.
"""
import argparse, copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lood import evaluate as ev, experiments
from lood.envs import Phys

p = argparse.ArgumentParser()
p.add_argument("--env", default="halfcheetah"); p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--episodes", type=int, default=5); p.add_argument("--scale", type=float, default=0.5)
a = p.parse_args()
cfg = experiments.config(a.env)
P = cfg["planner"]
methods = [("SAC (weakened prior)", dict(name="sac"))]
methods += [(f"Langevin tau_scale={ts:g}", dict(name="langevin", model="ens", **{**P, "tau_scale": ts})) for ts in sorted({P["tau_scale"], 1.0, 0.1})]
rows = []
for seed in a.seeds:
    agent = ev.Agent(os.path.join("runs", a.env, f"seed{seed}"), a.env)
    base = np.mean(ev.run_condition(a.env, Phys(), ev.Controller(agent, dict(name="sac")), a.episodes, 99)["returns"])
    weak = copy.copy(agent)
    weak.params = dict(agent.params)
    actor = [dict(l) for l in agent.params["actor"]]
    act_dim = agent.spec.act_dim
    actor[-1]["W"] = actor[-1]["W"].at[:, :act_dim].multiply(a.scale)
    actor[-1]["b"] = actor[-1]["b"].at[:act_dim].multiply(a.scale)
    weak.params["actor"] = actor
    print(f"seed {seed}: intact SAC {base:.0f}", flush=True)
    for label, m in methods:
        r = ev.run_condition(a.env, Phys(), ev.Controller(weak, m), a.episodes, 99)
        rows.append(dict(seed=seed, label=label, method=m, intact_sac=float(base), mean_return=float(np.mean(r["returns"])), returns=r["returns"]))
        print(f"   {label:28s} {np.mean(r['returns']):8.0f}", flush=True)
json.dump(dict(env=a.env, scale=a.scale, rows=rows), open(os.path.join("results", f"{a.env}_sanity_handicap.json"), "w"), indent=1)
