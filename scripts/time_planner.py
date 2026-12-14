"""Wall-clock cost of one control decision for SAC and for planner variants (single CPU core, batch of 64 states)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lood import evaluate as ev, experiments
from lood.envs import VecEnv

p = argparse.ArgumentParser()
p.add_argument("--env", default="halfcheetah"); p.add_argument("--seed", type=int, default=0); p.add_argument("--batch", type=int, default=64)
a = p.parse_args()
cfg = experiments.config(a.env); P = cfg["planner"]
agent = ev.Agent(os.path.join("runs", a.env, f"seed{a.seed}"), a.env)
obs = np.asarray(agent.calib_obs[: a.batch])
env = VecEnv(a.env, 1)
base = dict(name="langevin", model="ens", lam=cfg["penalty"], **P)
variants = [("SAC", dict(name="sac")), ("default (ensemble + penalty)", base), ("deterministic model", {**base, "model": "det", "lam": 0.0}),
            ("ensemble + online adaptation", {**base, "lam": 0.0, "adapt": cfg["adapt"]})]
variants += [(f"K={k}", {**base, "K": k}) for k in (0, 1, 2, 4, 12, 24)]
variants += [(f"N={n}", {**base, "N": n}) for n in (1, 2, 8)]
variants += [(f"H={h}", {**base, "H": h}) for h in (2, 8)]
rows = []
for label, m in variants:
    sec = ev.time_controller(ev.Controller(agent, m), obs, repeats=15)
    rows.append(dict(label=label, method=m, ms_per_decision=1e3 * sec / a.batch, ms_per_batch=1e3 * sec))
    print(f"{label:32s} {1e3 * sec / a.batch:7.3f} ms/decision  ({1e3 * sec:6.1f} ms per batch of {a.batch})", flush=True)
json.dump(dict(env=a.env, batch=a.batch, control_dt_ms=1e3 * env.control_dt, rows=rows),
          open(os.path.join("results", f"{a.env}_timing.json"), "w"), indent=1)
