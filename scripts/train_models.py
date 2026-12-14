"""Fit the dynamics-model ensemble to a SAC run's replay buffer."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from lood import models, nets

p = argparse.ArgumentParser()
p.add_argument("--run", required=True, help="SAC run directory containing replay.npz")
p.add_argument("--members", type=int, default=5)
p.add_argument("--width", type=int, default=128)
p.add_argument("--depth", type=int, default=3)
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="model", help="output file stem")
p.add_argument("--max-samples", type=int, default=0)
a = p.parse_args()
data = dict(np.load(os.path.join(a.run, "replay.npz")))
if a.max_samples:
    data = {k: v[-a.max_samples:] for k, v in data.items()}
print(f"{a.run}: {len(data['obs']):,} transitions", flush=True)
model, metrics = models.train_ensemble(data, n_members=a.members, width=a.width, depth=a.depth, epochs=a.epochs,
                                       batch=a.batch, seed=a.seed, log=lambda s: print(s, flush=True))
nets.save_tree(os.path.join(a.run, f"{a.tag}.pkl"), model)
with open(os.path.join(a.run, f"{a.tag}_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=1)
# In-distribution states for calibrating the planner's disagreement scale: a sample of the
# last 100k replay states, i.e. states visited by the near-final policy under training physics.
if a.tag == "model":
    rng = np.random.default_rng(a.seed)
    recent = data["obs"][-100_000:]
    np.save(os.path.join(a.run, "calib_obs.npy"), recent[rng.choice(len(recent), min(2048, len(recent)), replace=False)])
print(f"val MSE (normalised): single {metrics['val_mse_single']:.5f}  ensemble-mean {metrics['val_mse_ensemble']:.5f}  "
      f"median disagreement {metrics['dis_ref']:.4f}  train {metrics['train_seconds']:.0f}s")
