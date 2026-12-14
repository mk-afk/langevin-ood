"""Check that lood.envs reproduces Gymnasium's v5 tasks step for step."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, gymnasium as gym
from lood.envs import VecEnv, Phys

for name, gid in [("hopper", "Hopper-v5"), ("walker2d", "Walker2d-v5"), ("halfcheetah", "HalfCheetah-v5")]:
    ref = gym.make(gid)
    env = VecEnv(name, 1)
    rng = np.random.default_rng(0)
    worst, steps, episodes = 0.0, 0, 0
    for ep in range(5):
        o_ref, _ = ref.reset(seed=ep)
        u = ref.unwrapped
        o = env.set_state(0, u.data.qpos.copy(), u.data.qvel.copy())
        worst = max(worst, np.abs(o - o_ref).max())
        for t in range(300):
            a = rng.uniform(-1, 1, env.spec.act_dim)
            o_ref, r_ref, term_ref, _, _ = ref.step(a)
            o, r, term, _ = env.step(a[None])
            worst = max(worst, np.abs(o[0] - o_ref).max(), abs(r[0] - r_ref))
            assert bool(term[0]) == bool(term_ref), (name, ep, t)
            steps += 1
            if term_ref:
                break
        episodes += 1
    print(f"{name:12s} vs {gid:15s}: {steps} steps over {episodes} episodes, max |obs/reward difference| = {worst:.2e}")

# Physics knobs actually change the model, and reset to nominal restores it.
env = VecEnv("hopper", 1)
m = env.models[0]
base = (m.body_mass.sum(), m.actuator_gear[0, 0], m.geom_friction[4, 0], m.body_subtreemass[1], m.dof_invweight0.copy())
env.set_phys(0, Phys(mass=2.0, gear=0.5, friction=0.5, slope=10.0, integrator="Euler", dt_mult=0.5))
print("shifted : mass", m.body_mass.sum(), "gear", m.actuator_gear[0, 0], "foot friction", m.geom_friction[4, 0],
      "subtree", m.body_subtreemass[1], "gravity", np.round(m.opt.gravity, 3), "integrator", m.opt.integrator, "dt", m.opt.timestep, "skip", env.skip[0])
print("dof_invweight0 nominal", np.round(base[4], 4), "-> shifted", np.round(m.dof_invweight0, 4))
env.set_phys(0, Phys())
assert np.isclose(m.body_mass.sum(), base[0]) and np.allclose(m.dof_invweight0, base[4]) and env.skip[0] == 4
print("restored to nominal OK; tag examples:", Phys().tag(), "|", Phys(mass=2.0, slope=5.0).tag())
