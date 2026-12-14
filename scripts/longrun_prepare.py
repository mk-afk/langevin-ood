"""Build the agent directory "as if SAC training had stopped at --steps" from one long training run.

Copies the checkpoints up to that step, keeps the first --steps replay transitions (the buffer is
append-only, so that is exactly the buffer at that time), and starts from the checkpoint at that step.
train_models.py and select_checkpoint.py then run on the result unchanged.
Exploratory: outside the proposal and the report.
"""
import argparse, glob, json, os, shutil
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--train", required=True, help="the long training run")
p.add_argument("--dst", required=True)
p.add_argument("--steps", type=int, required=True)
a = p.parse_args()

os.makedirs(os.path.join(a.dst, "checkpoints"), exist_ok=True)
kept = 0
for c in sorted(glob.glob(os.path.join(a.train, "checkpoints", "sac_*.pkl"))):
    if int(os.path.basename(c)[4:12]) <= a.steps:
        shutil.copy(c, os.path.join(a.dst, "checkpoints", os.path.basename(c)))
        kept += 1
data = np.load(os.path.join(a.train, "replay.npz"))
assert len(data["obs"]) >= a.steps, "training run is shorter than the requested stopping time"
np.savez(os.path.join(a.dst, "replay.npz"), **{k: data[k][:a.steps] for k in data.files})
shutil.copy(os.path.join(a.dst, "checkpoints", f"sac_{a.steps:08d}.pkl"), os.path.join(a.dst, "sac.pkl"))
cfg = json.load(open(os.path.join(a.train, "config.json")))
cfg["stopped_at"] = a.steps
json.dump(cfg, open(os.path.join(a.dst, "config.json"), "w"), indent=1)
print(f"{a.dst}: {kept} checkpoints, {a.steps:,} transitions")
