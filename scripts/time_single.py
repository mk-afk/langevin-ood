"""Latency of one control decision for a single environment (batch of 1): SAC and the default planner.

    PYTHONPATH=. python3 scripts/time_single.py --env halfcheetah
"""
import argparse, json, os
import numpy as np
from lood import evaluate as ev, experiments
from lood.envs import VecEnv

p = argparse.ArgumentParser()
p.add_argument("--env", default="halfcheetah"); p.add_argument("--seed", type=int, default=0); p.add_argument("--repeats", type=int, default=200)
a = p.parse_args()
cfg = experiments.config(a.env); P = cfg["planner"]
agent = ev.Agent(os.path.join("runs", a.env, f"seed{a.seed}"), a.env)
obs = np.asarray(agent.calib_obs[:1])
env = VecEnv(a.env, 1)
rows = []
for label, m in [("SAC", dict(name="sac")), ("default (ensemble + penalty)", dict(name="langevin", model="ens", lam=cfg["penalty"], **P))]:
    sec = ev.time_controller(ev.Controller(agent, m), obs, repeats=a.repeats)
    rows.append(dict(label=label, ms_per_decision=1e3 * sec))
    print(f"{label:32s} {1e3 * sec:7.3f} ms per decision (one environment)", flush=True)
json.dump(dict(env=a.env, batch=1, control_dt_ms=1e3 * env.control_dt, rows=rows),
          open(os.path.join("results", f"{a.env}_timing_single.json"), "w"), indent=1)
