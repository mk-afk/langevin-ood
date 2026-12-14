"""Train one SAC agent with domain randomisation over body mass and actuator strength."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lood import sac

p = argparse.ArgumentParser()
p.add_argument("--env", default="hopper")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=1_000_000)
p.add_argument("--num-envs", type=int, default=8)
p.add_argument("--utd", type=float, default=0.5, help="gradient updates per environment step")
p.add_argument("--width", type=int, default=128)
p.add_argument("--batch", type=int, default=256)
p.add_argument("--start-steps", type=int, default=10_000)
p.add_argument("--dr", type=float, nargs=2, default=(0.8, 1.2), help="training range for mass and gear scales")
p.add_argument("--eval-every", type=int, default=50_000)
p.add_argument("--out", default=None)
a = p.parse_args()
out = a.out or os.path.join("runs", a.env, f"seed{a.seed}")
sac.train(a.env, a.seed, out, total_steps=a.steps, num_envs=a.num_envs, utd=a.utd, width=a.width, batch=a.batch,
          start_steps=a.start_steps, dr_mass=tuple(a.dr), dr_gear=tuple(a.dr), eval_every=a.eval_every,
          log=lambda s: print(s, flush=True))
