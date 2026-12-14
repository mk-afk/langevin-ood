"""Do MuJoCo's C engine and MJX agree on these tasks?

1. Open loop: the same random action sequence from the same initial state, compared step by step.
2. Closed loop: return of a trained SAC policy from the same initial states under each engine.
Writes results/<env>_mjx_parity.json.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp, numpy as np
from lood import evaluate as ev, mjx_backend
from lood.envs import Phys, VecEnv, SPECS

p = argparse.ArgumentParser()
p.add_argument("--env", default="hopper"); p.add_argument("--seed", type=int, default=0)
p.add_argument("--episodes", type=int, default=8); p.add_argument("--open-loop-steps", type=int, default=100)
p.add_argument("--conditions", default='[{}, {"mass": 1.5}, {"gear": 1.5}]')
a = p.parse_args()
spec = SPECS[a.env]
agent = ev.Agent(os.path.join("runs", a.env, f"seed{a.seed}"), a.env)
out = dict(env=a.env, seed=a.seed, conditions=[])
for cond in json.loads(a.conditions):
    phys = Phys(**cond)
    fns = mjx_backend.make_functions(a.env, phys)
    env = VecEnv(a.env, a.episodes)
    qpos, qvel = [], []
    for i in range(a.episodes):
        env.set_phys(i, phys); env.reset(i, np.random.default_rng([4321, i]))
        qpos.append(env.datas[i].qpos.copy()); qvel.append(env.datas[i].qvel.copy())
    qpos, qvel = np.array(qpos), np.array(qvel)

    # 1. open loop from episode 0's initial state
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (a.open_loop_steps, spec.act_dim))
    obs_c, alive = [], True
    for t in range(a.open_loop_steps):
        o, r, term, _ = env.step_one(0, actions[t]); obs_c.append(o)
    t0 = time.time()
    obs_x, _, _ = fns["replay_actions"](jnp.asarray(qpos[0], jnp.float32), jnp.asarray(qvel[0], jnp.float32), jnp.asarray(actions, jnp.float32))
    gap = np.abs(np.asarray(obs_x) - np.array(obs_c)).max(axis=1)
    open_loop = {f"max_abs_obs_diff_after_{k}_steps": float(gap[:k].max()) for k in (1, 10, 50, a.open_loop_steps)}

    # 2. closed loop with the SAC policy
    ctrl = ev.Controller(agent, dict(name="sac"))
    res_c = ev.run_condition(a.env, phys, ctrl, a.episodes, 4321)       # same reset seeds as above
    t0 = time.time()
    ret_x, len_x = fns["policy_returns"](agent.params["actor"], jnp.asarray(qpos, jnp.float32), jnp.asarray(qvel, jnp.float32))
    ret_x, len_x = np.asarray(ret_x), np.asarray(len_x); t_mjx = time.time() - t0
    rec = dict(phys=cond, open_loop=open_loop,
               c_return_mean=float(np.mean(res_c["returns"])), c_return_std=float(np.std(res_c["returns"])), c_length_mean=float(np.mean(res_c["lengths"])),
               mjx_return_mean=float(ret_x.mean()), mjx_return_std=float(ret_x.std()), mjx_length_mean=float(len_x.mean()),
               mjx_seconds_incl_compile=t_mjx, episodes=a.episodes)
    out["conditions"].append(rec)
    print(json.dumps(rec), flush=True)
os.makedirs("results", exist_ok=True)
json.dump(out, open(os.path.join("results", f"{a.env}_mjx_parity.json"), "w"), indent=1)
