"""Images of the robot for the talk slides (not part of the report).

Rolls out one trained SAC agent from the same start under the trained physics and under two shifted
physics, then renders one second of each run as a strobe: the robot at 0, 0.25, 0.5, 0.75 and 1.0 s,
older poses fainter, on a transparent background with a ground line and one tick per metre.
All strips share one camera and one scale, so the distances can be compared by eye.

    MUJOCO_GL=egl PYTHONPATH=. python3 scripts/make_talk_images.py OUT_DIR
"""
import json, os, sys
import numpy as np, mujoco, jax
from PIL import Image, ImageDraw
from lood import evaluate as ev
from lood.envs import Phys, SPECS, VecEnv

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
CONDS = {"trained": Phys(), "weak": Phys(gear=0.4), "heavy": Phys(mass=3.0)}
T0, T1, EVERY = 200, 220, 5                      # control steps (50 ms each): one second, a pose every 0.25 s
SS = 2                                           # render at twice the saved size, then shrink: smooth edges
S = 240.0                                        # saved pixels per metre (drawn at half that on the slide)
X_LEFT, WIDTH_M, Z_LOW, Z_HIGH = -1.2, 11.1, -0.13, 1.55   # the view, in metres
DIST = 30.0                                      # camera distance (m): far, so the side view is almost flat
LINE = (183, 195, 214, 170)                      # ground line and ticks: the deck's soft-on-dark tone

# ---- roll the conditions out together from the same start with the same controller ------------------------
agent = ev.Agent("runs/halfcheetah/seed0", "halfcheetah")
ctrl = ev.Controller(agent, dict(name="sac"))
names = list(CONDS); n = len(names)
env = VecEnv("halfcheetah", n); obs = np.zeros((n, SPECS["halfcheetah"].obs_dim))
for i, k in enumerate(names):
    env.set_phys(i, CONDS[k]); obs[i] = env.reset(i, np.random.default_rng([2026, 0]))
ctrl.reset(n); key = jax.random.PRNGKey(0); idx = np.arange(n); Q = []
for t in range(T1 + 1):
    Q.append(np.stack([d.qpos.copy() for d in env.datas]))
    key, k = jax.random.split(key)
    act, _ = ctrl.act(obs, idx, k)
    obs, rew, term, _ = env.step(np.asarray(act)[:n], idx)
Q = np.stack(Q)                                   # (steps, condition, nq)
dist = {k: float(Q[T1, i, 0] - Q[T0, i, 0]) for i, k in enumerate(names)}


def renderer_for(model, w, h, px_per_m):
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    model.vis.global_.fovy = float(np.degrees(2 * np.arctan((h / 2 / px_per_m) / DIST)))
    return mujoco.Renderer(model, h, w)


def robot_layer(r, model, data, qpos, cam):
    """RGB image and a mask of the robot (every geom except the floor) for one pose."""
    data.qpos[:] = qpos; data.qvel[:] = 0; mujoco.mj_forward(model, data)
    r.disable_segmentation_rendering(); r.update_scene(data, camera=cam); rgb = r.render().astype(np.float32)
    r.enable_segmentation_rendering(); r.update_scene(data, camera=cam); seg = r.render()
    mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 1)
    return rgb, mask.astype(np.float32)


def over(canvas, rgb, alpha):
    """Composite rgb with per-pixel alpha over an RGBA float canvas (straight alpha)."""
    a0 = canvas[..., 3:4]; a = alpha[..., None]
    out_a = a + a0 * (1 - a)
    canvas[..., :3] = np.where(out_a > 0, (rgb * a + canvas[..., :3] * a0 * (1 - a)) / np.maximum(out_a, 1e-6), 0)
    canvas[..., 3:4] = out_a
    return canvas


def to_image(canvas):
    return Image.fromarray(np.clip(np.concatenate([canvas[..., :3], canvas[..., 3:] * 255], -1), 0, 255).astype(np.uint8), "RGBA")


s = S * SS; W = int(round(WIDTH_M * s)); H = int(round((Z_HIGH - Z_LOW) * s))
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [X_LEFT + WIDTH_M / 2, 0, (Z_HIGH + Z_LOW) / 2]; cam.distance = DIST; cam.azimuth = 90; cam.elevation = 0
ground = int(round(Z_HIGH * s)); meta = {}
for i, k in enumerate(names):
    model, data = env.models[i], mujoco.MjData(env.models[i])
    r = renderer_for(model, W, H, s)
    canvas = np.zeros((H, W, 4), np.float32); top = H
    steps = list(range(T0, T1 + 1, EVERY)); alphas = np.linspace(0.32, 1.0, len(steps))
    for step, a in zip(steps, alphas):
        q = Q[step, i].copy(); q[0] -= Q[T0, i, 0]                                       # start every strip at x = 0
        rgb, mask = robot_layer(r, model, data, q, cam)
        canvas = over(canvas, rgb, mask * a); rows = np.flatnonzero(mask.any(1)); top = min(top, rows[0] if len(rows) else H)
    base = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(base)          # ground line and metre ticks
    dr.line([(0, ground + 3 * SS), (W, ground + 3 * SS)], fill=LINE, width=3 * SS)
    for mtr in range(0, 10):
        x = int(round((mtr - X_LEFT) * s)); dr.line([(x, ground + 3 * SS), (x, ground + 0.09 * s)], fill=LINE, width=3 * SS)
    img = Image.alpha_composite(base, to_image(canvas))
    crop_top = max(0, int(top - 0.10 * s)); img = img.crop((0, crop_top, W, H))          # keep the scale, drop empty sky
    img = img.resize((W // SS, img.height // SS), Image.LANCZOS)
    img.save(os.path.join(OUT, f"strobe_{k}.png")); meta[k] = dict(distance_m=round(dist[k], 2), size=list(img.size))
    del r

# ---- one pose, close up, for the method slide --------------------------------------------------------------
s2 = 400.0 * SS; w2, h2 = int(3.6 * s2), int(2.4 * s2)
model = env.models[0]; data = mujoco.MjData(model); r = renderer_for(model, w2, h2, s2)
q = Q[T0 + 15, 0].copy(); q[0] = 0.0
cam.lookat[:] = [0.0, 0, 0.7]
rgb, mask = robot_layer(r, model, data, q, cam)
ys, xs = np.nonzero(mask); pad = int(0.06 * s2)
box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, w2), min(ys.max() + pad, h2))
pose = Image.fromarray(np.concatenate([rgb, mask[..., None] * 255], -1).astype(np.uint8), "RGBA").crop(box)
pose = pose.resize((pose.width // SS, pose.height // SS), Image.LANCZOS); pose.save(os.path.join(OUT, "pose.png"))
meta["pose"] = dict(size=list(pose.size)); meta["px_per_m"] = S; meta["window_s"] = (T1 - T0) * 0.05
json.dump(meta, open(os.path.join(OUT, "strobe_meta.json"), "w"), indent=1)
print(json.dumps(meta))
os._exit(0)                                       # skip the renderer's noisy teardown at interpreter exit
