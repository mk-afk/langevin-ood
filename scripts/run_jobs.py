"""Run one experiment's evaluation jobs (resumable; shard across processes with --shard i/n)."""
import argparse, dataclasses, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lood import evaluate as ev, experiments
from lood.envs import Phys

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)
p.add_argument("--env", default="hopper")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--episodes", type=int, default=10)
p.add_argument("--eval-seed", type=int, default=1234)
p.add_argument("--shard", default="0/1")
p.add_argument("--out", default=None)
p.add_argument("--max-conditions", type=int, default=16, help="conditions per batch")
p.add_argument("--runs-root", default="runs", help="agents are read from <runs-root>/<env>/seed<k>")
a = p.parse_args()
shard, n_shards = map(int, a.shard.split("/"))
out = a.out or os.path.join("results", f"{a.env}_{a.exp}.s{shard}.jsonl")
os.makedirs(os.path.dirname(out), exist_ok=True)

def key_of(seed, job):
    return json.dumps([a.env, seed, job["phys"], job["method"], a.episodes, a.eval_seed], sort_keys=True)

done = set()
stem = os.path.join("results", f"{a.env}_{a.exp}.")
for f in os.listdir("results"):
    if os.path.join("results", f).startswith(stem) and f.endswith(".jsonl"):
        for line in open(os.path.join("results", f)):
            r = json.loads(line)
            done.add(json.dumps([r["env"], r["seed"], r["phys"], r["method"], r["episodes"], r["eval_seed"]], sort_keys=True))

jobs = experiments.build(a.exp, a.env)
# Group by (agent, method): all of a method's physics conditions run as one batch of parallel episodes.
groups = {}
for j in jobs:
    for s in a.seeds:
        groups.setdefault((s, json.dumps(j["method"], sort_keys=True)), []).append(j)
# Shards are assigned on the full job list, so they stay disjoint however far another shard has got.
mine = sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0]))[shard::n_shards]
todo = [(k, [j for j in g if key_of(k[0], j) not in done]) for k, g in mine]
todo = [(k, g) for k, g in todo if g]
print(f"[{a.exp} shard {shard}/{n_shards}] {len(todo)} (agent, method) groups, {sum(len(v) for _, v in todo)} conditions", flush=True)
agents, t_start = {}, time.time()
with open(out, "a") as f:
    for n, ((seed, _), group) in enumerate(todo):
        if seed not in agents:
            agents[seed] = ev.Agent(os.path.join(a.runs_root, a.env, f"seed{seed}"), a.env)
        method, label = group[0]["method"], group[0].get("label", "")
        ctrl = ev.Controller(agents[seed], method)
        for start in range(0, len(group), a.max_conditions):
            chunk = group[start:start + a.max_conditions]
            phys = [Phys(**j["phys"]) for j in chunk for _ in range(a.episodes)]
            t0 = time.time()
            res = ev.run_batch(a.env, phys, list(range(a.episodes)) * len(chunk), ctrl, a.eval_seed)
            wall = time.time() - t0
            for c, j in enumerate(chunk):
                sl = slice(c * a.episodes, (c + 1) * a.episodes)
                rec = dict(env=a.env, seed=seed, exp=a.exp, phys=j["phys"], method=method, label=label, episodes=a.episodes,
                           eval_seed=a.eval_seed, wall_seconds=wall / len(chunk), policy_seconds=res["policy_seconds"] / len(chunk),
                           returns=res["returns"][sl].tolist(), lengths=res["lengths"][sl].tolist(),
                           info={k: v[sl].tolist() for k, v in res["info"].items()})
                f.write(json.dumps(rec) + "\n")
            f.flush()
            means = " ".join(f"{np.mean(res['returns'][c * a.episodes:(c + 1) * a.episodes]):.0f}" for c in range(len(chunk)))
            print(f"[{a.exp} {shard}] {n + 1}/{len(todo)} seed {seed} {label:28s} {len(chunk)} conds in {wall:5.1f}s "
                  f"(elapsed {(time.time() - t_start) / 60:.1f} min) returns: {means}", flush=True)
