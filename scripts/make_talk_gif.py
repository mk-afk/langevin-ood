"""Animated strips for the talk's cover slide (not part of the report).

One second of the same SAC controller from the same start under several physics, one lane each, in one side
view at one scale.  The robot leaves a faint copy of itself every 0.25 s, so the last frame is the still strobe
picture; the GIF opens on that picture, holds it, then replays the second at 0.4x speed.

    MUJOCO_GL=egl PYTHONPATH=. python3 scripts/make_talk_gif.py OUT_DIR [light|dark] [lane,lane,...]
"""
import os, subprocess, sys
import numpy as np, mujoco, jax
from PIL import Image, ImageDraw
from lood import evaluate as ev
from lood.envs import Phys, SPECS, VecEnv

OUT = sys.argv[1]; THEME = sys.argv[2] if len(sys.argv) > 2 else "light"
FR = os.path.join(OUT, "gif_frames_" + THEME); os.makedirs(FR, exist_ok=True)
ALL = {"trained": (Phys(), 190), "heavy": (Phys(mass=3.0), 130), "strong": (Phys(gear=2.0), 150),      # physics, lane height in final pixels
       "weak": (Phys(gear=0.4), 130), "light": (Phys(mass=0.3), 190)}
LANES = [(k, *ALL[k]) for k in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["trained", "heavy", "strong"])]
T0, T1 = 200, 220                         # control steps (50 ms each): one second of running
SHOW_EVERY, GHOST_EVERY = 2, 25           # physics steps (10 ms each): a frame every 20 ms, a ghost every 0.25 s
FPS, HOLD_FRAMES = 20, 24                 # 20 ms of motion per 50 ms frame = 0.4x speed; hold the finished picture 1.2 s
SS, S = 2, 120.0                          # render at twice the final size; final pixels per metre
X_LEFT, WIDTH_M, Z_LOW, DIST, GAP = -1.2, 11.1, -0.13, 30.0, 30
BG, LINE, LINE_A = {"dark": ([15, 27, 45], [183, 195, 214], 170 / 255),          # slide background, ground line and its opacity
                    "light": ([255, 255, 255], [95, 104, 117], 0.8)}[THEME]
BG, LINE = np.array(BG, np.float32), np.array(LINE, np.float32)

# ---- roll both lanes out together, keeping every physics step of the chosen second --------------------------
agent = ev.Agent("runs/halfcheetah/seed0", "halfcheetah")
ctrl = ev.Controller(agent, dict(name="sac"))
n = len(LANES); env = VecEnv("halfcheetah", n); obs = np.zeros((n, SPECS["halfcheetah"].obs_dim))
for i, (_, phys, _) in enumerate(LANES):
    env.set_phys(i, phys); obs[i] = env.reset(i, np.random.default_rng([2026, 0]))
ctrl.reset(n); key = jax.random.PRNGKey(0); idx = np.arange(n); Q = [[] for _ in range(n)]
for t in range(T1):
    key, k = jax.random.split(key)
    act, _ = ctrl.act(obs, idx, k); act = np.clip(np.asarray(act)[:n], -1.0, 1.0)
    for i in range(n):
        m, d = env.models[i], env.datas[i]
        if t == T0: Q[i].append(d.qpos.copy())
        d.ctrl[:] = act[i]
        for _ in range(env.skip[i]):
            mujoco.mj_step(m, d, 1)
            if t >= T0: Q[i].append(d.qpos.copy())
        obs[i] = env._obs(i)
Q = [np.stack(q) for q in Q]              # per lane: (101, nq), the state every 10 ms
for i in range(n): Q[i][:, 0] -= Q[i][0, 0]
print("distance in one second (m):", [round(float(q[-1, 0]), 2) for q in Q])

W = int(round(WIDTH_M * S)); H = sum(h for _, _, h in LANES) + GAP * (n - 1)
s = S * SS; w = W * SS
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = DIST; cam.azimuth = 90; cam.elevation = 0
shown = list(range(0, len(Q[0]), SHOW_EVERY)); ghosts = [g for g in range(0, len(Q[0]) - 1, GHOST_EVERY)]
ghost_alpha = dict(zip(ghosts, np.linspace(0.32, 1.0, len(ghosts) + 1)[:-1]))
lanes = []                                 # per lane: background strip and the robot layer for every pose needed
for i, (name, _, hpx) in enumerate(LANES):
    model = env.models[i]; data = mujoco.MjData(model); h = hpx * SS; z_high = Z_LOW + hpx / S
    model.vis.global_.offwidth, model.vis.global_.offheight = w, h
    model.vis.global_.fovy = float(np.degrees(2 * np.arctan((h / 2 / s) / DIST)))
    r = mujoco.Renderer(model, h, w); cam.lookat[:] = [X_LEFT + WIDTH_M / 2, 0, (z_high + Z_LOW) / 2]
    ground = int(round(z_high * s))
    strip = Image.new("RGB", (w, h), tuple(int(c) for c in BG)); dr = ImageDraw.Draw(strip)
    col = tuple(int(c) for c in BG * (1 - LINE_A) + LINE * LINE_A)
    dr.line([(0, ground + 3 * SS), (w, ground + 3 * SS)], fill=col, width=3 * SS)
    for mtr in range(0, 10):
        x = int(round((mtr - X_LEFT) * s)); dr.line([(x, ground + 3 * SS), (x, ground + 0.09 * s)], fill=col, width=3 * SS)
    layers = {}
    for step in sorted(set(shown) | set(ghosts)):
        data.qpos[:] = Q[i][step]; data.qvel[:] = 0; mujoco.mj_forward(model, data)
        r.disable_segmentation_rendering(); r.update_scene(data, camera=cam); rgb = r.render().astype(np.float32)
        r.enable_segmentation_rendering(); r.update_scene(data, camera=cam); seg = r.render()
        mask = ((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 1))
        ys, xs = np.nonzero(mask); box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)   # keep only the robot's patch
        layers[step] = (box, rgb[box[1]:box[3], box[0]:box[2]], mask[box[1]:box[3], box[0]:box[2], None].astype(np.float32))
    lanes.append((np.asarray(strip, np.float32), layers)); del r
    print(name, "lane: clear space above the highest pose (final px):", min(b[1] for b, _, _ in layers.values()) // SS)


def frame(step):
    """The picture at physics step ``step``: ghosts already passed, plus the robot where it is now."""
    out = np.empty((H * SS, w, 3), np.float32); out[:] = BG; y = 0
    for (strip, layers), (_, _, hpx) in zip(lanes, LANES):
        img = strip.copy()
        for g in [g for g in ghosts if g < step] + [step]:
            (x0, y0, x1, y1), rgb, mask = layers[g]; a = mask * (1.0 if g == step else ghost_alpha[g])
            img[y0:y1, x0:x1] = rgb * a + img[y0:y1, x0:x1] * (1 - a)
        out[y:y + hpx * SS] = img; y += (hpx + GAP) * SS
    return Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)


final = frame(shown[-1]); final.save(os.path.join(OUT, f"cover_runs_{THEME}_still.png")); k = 0
for _ in range(HOLD_FRAMES):
    final.save(os.path.join(FR, f"f_{k:03d}.png")); k += 1
for step in shown[:-1]:
    frame(step).save(os.path.join(FR, f"f_{k:03d}.png")); k += 1
gif = os.path.join(OUT, f"cover_runs_{THEME}.gif")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", os.path.join(FR, "f_%03d.png"), "-filter_complex",
                "[0:v]split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                "-loop", "0", gif], check=True)
print("frames", k, "| size", (W, H), "| gif bytes", os.path.getsize(gif), "| loop seconds", k / FPS)
os._exit(0)
