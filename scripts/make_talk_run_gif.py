"""Looping side view of the trained controller running, with its next move drawn ahead of it as a see-through
grey copy, for the talk's method slide (not part of the report).

The camera follows the robot, so it stays in the middle of the picture while the ground ticks slide past.  The
see-through copy is the same run one control step (50 ms) later: the pose that the controller's action leads to.
The loop is cut where the motion of both comes closest to repeating, and the ticks are spaced so they line up
again at the cut.  Replayed at 0.2x speed, half the speed of the lanes on the first slide.  The loop opens on the
frame where the copy is least hidden behind the robot, so a frozen first frame still shows both.

    MUJOCO_GL=egl PYTHONPATH=. python3 scripts/make_talk_run_gif.py OUT_DIR [OPACITY [grey|same [SUFFIX]]]

The simulated states are kept in OUT_DIR/run_states.npz, so a second run only redraws.
"""
import glob, os, subprocess, sys
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from lood.envs import Phys, SPECS, VecEnv

OUT = sys.argv[1]; FR = os.path.join(OUT, "run_frames"); os.makedirs(FR, exist_ok=True)
W, H, SS, S = 996, 568, 2, 360.0           # saved size (shown at half that on the slide), supersampling, saved pixels per metre
Z_LOW, DIST, AHEAD = -0.13, 30.0, 0.24     # view bottom (m), camera distance (m), how far ahead of the hip the view is centred (m)
T0, T1 = 200, 420                          # control steps recorded: eleven seconds of steady running, to choose the loop from
STRIDE, FPS = 1, 20                        # physics steps (10 ms) per frame and frames per second: 0.2x speed
LOOP = (45, 80)                            # loop lengths tried, in physics steps: 2.2 to 4 s on screen
GHOST = float(sys.argv[2]) if len(sys.argv) > 2 else 0.55   # opacity of the see-through copy
GREY = len(sys.argv) < 4 or sys.argv[3] != "same"           # draw the copy in grey; "same" keeps the robot's colours
SUFFIX = sys.argv[4] if len(sys.argv) > 4 else ""           # added to the output names, for trying variants
LABEL, LABEL_AT, MUTE = "proposed move", (752, 38), (92, 92, 92)   # its text, centre in saved pixels, colour
LINE = (95, 104, 117)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf", 48 * SS)
AXES = [ax["name"] if isinstance(ax["name"], str) else ax["name"].decode() for ax in FONT.get_variation_axes()]
FONT.set_variation_by_axes([600 if "eight" in n else 100 for n in AXES])

env = VecEnv("halfcheetah", 1); m, d = env.models[0], env.datas[0]; LEAD = int(env.skip[0])   # one control step
cache = os.path.join(OUT, "run_states.npz")
if os.path.exists(cache):
    z = np.load(cache); Q, V = z["Q"], z["V"]
else:
    import jax
    from lood import evaluate as ev
    agent = ev.Agent("runs/halfcheetah/seed0", "halfcheetah"); ctrl = ev.Controller(agent, dict(name="sac"))
    obs = np.zeros((1, SPECS["halfcheetah"].obs_dim))
    env.set_phys(0, Phys()); obs[0] = env.reset(0, np.random.default_rng([2026, 0]))
    ctrl.reset(1); key = jax.random.PRNGKey(0); idx = np.arange(1); Q, V = [], []
    for t in range(T1):
        key, k = jax.random.split(key)
        act, _ = ctrl.act(obs, idx, k); act = np.clip(np.asarray(act)[:1], -1.0, 1.0)
        d.ctrl[:] = act[0]
        for _ in range(env.skip[0]):
            mujoco.mj_step(m, d, 1)
            if t >= T0: Q.append(d.qpos.copy()); V.append(d.qvel.copy())
        obs[0] = env._obs(0)
    Q, V = np.stack(Q), np.stack(V); np.savez(cache, Q=Q, V=V)

# ---- cut the loop where the motion comes closest to repeating, for the robot and for its copy ------------------------
gap = lambda i, L: np.sum((Q[i + L, 1:] - Q[i, 1:]) ** 2) + 0.002 * np.sum((V[i + L] - V[i]) ** 2)
per_length = {L: min((gap(a, L) + gap(a + LEAD, L), a) for a in range(len(Q) - L - LEAD)) for L in range(20, 151)}
print("closest repeats by loop length (steps: mismatch):", ", ".join(f"{L}: {per_length[L][0]:.3f}" for L in sorted(per_length, key=lambda L: per_length[L][0])[:10]))
L = min(range(LOOP[0], LOOP[1] + 1), key=lambda L: per_length[L][0]); cost, a = per_length[L]
dist = float(Q[a + L, 0] - Q[a, 0]); spacing = dist / max(1, round(dist)); lead = float(np.mean(Q[a + LEAD:a + L + LEAD, 0] - Q[a:a + L, 0]))
ordinary = float(np.mean([gap(i, 1) for i in range(len(Q) - 1)]))   # how much the pose changes in one 10 ms step
print(f"loop: starts {a * 10} ms in, lasts {L * 10} ms, mismatch {cost:.4f}, covers {dist:.2f} m ({dist / (L * 0.01):.2f} m/s); "
      f"tick spacing {spacing:.3f} m; the copy runs {LEAD * 10} ms = {lead:.2f} m ahead; the jump at the cut is {np.sqrt(cost / 2 / ordinary):.2f} of an ordinary 10 ms step")

w, h, s = W * SS, H * SS, S * SS; z_high = Z_LOW + H / S; ground = int(round(z_high * s))
m.vis.global_.offwidth, m.vis.global_.offheight = w, h
m.vis.global_.fovy = float(np.degrees(2 * np.arctan((h / 2 / s) / DIST)))
r = mujoco.Renderer(m, h, w); data = mujoco.MjData(m)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = DIST; cam.azimuth = 90; cam.elevation = 0


def shot(q, cx):
    """The robot at pose ``q`` seen by a camera centred at ``cx``: its picture and the pixels it covers."""
    data.qpos[:] = q; data.qvel[:] = 0; mujoco.mj_forward(m, data); cam.lookat[:] = [cx, 0, (z_high + Z_LOW) / 2]
    r.disable_segmentation_rendering(); r.update_scene(data, camera=cam); rgb = r.render().astype(np.float32)
    r.enable_segmentation_rendering(); r.update_scene(data, camera=cam); seg = r.render()
    return rgb, ((seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 1))[..., None].astype(np.float32)


box = FONT.getbbox(LABEL, anchor="mm"); box = [LABEL_AT[0] * SS + box[0], LABEL_AT[1] * SS + box[1], LABEL_AT[0] * SS + box[2], LABEL_AT[1] * SS + box[3]]
frames, hidden, covered = [], [], np.zeros((h, w), bool)
for step in range(a, a + L, STRIDE):
    cx = float(Q[step, 0]) + AHEAD
    strip = Image.new("RGB", (w, h), (255, 255, 255)); dr = ImageDraw.Draw(strip)
    dr.line([(0, ground + 3 * SS), (w, ground + 3 * SS)], fill=LINE, width=3 * SS)
    left = cx - W / (2 * S); k0 = int(np.floor((left - Q[a, 0]) / spacing)) - 1
    for k in range(k0, k0 + int(W / S / spacing) + 4):
        x = int(round((Q[a, 0] + k * spacing - left) * s))
        if -10 < x < w + 10: dr.line([(x, ground + 3 * SS), (x, ground + int(0.07 * s))], fill=LINE, width=3 * SS)
    dr.text((LABEL_AT[0] * SS, LABEL_AT[1] * SS), LABEL, font=FONT, fill=MUTE, anchor="mm")
    img = np.asarray(strip, np.float32)
    rgb, mask = shot(Q[step + LEAD], cx); covered |= mask[..., 0] > 0; copy = mask
    if GREY: rgb = np.repeat((rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None], 3, 2) * 0.9
    img = img * (1 - GHOST * mask) + rgb * GHOST * mask
    rgb, mask = shot(Q[step], cx); img = img * (1 - mask) + rgb * mask; covered |= mask[..., 0] > 0
    hidden.append(float((copy * mask).sum() / copy.sum()))
    frames.append(Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS))
cols, rows = np.nonzero(covered.any(0))[0], np.nonzero(covered.any(1))[0]
under = np.nonzero(covered[:, int(box[0]):int(box[2])].any(1))[0]
print(f"frames {len(frames)} | space left of the robot {cols.min() // SS} px, right of its copy {W - cols.max() // SS} px, above the highest pose {rows.min() // SS} px"
      f" | label spans x {box[0] / SS:.0f} to {box[2] / SS:.0f}, y {box[1] / SS:.0f} to {box[3] / SS:.0f}, and stays {(under.min() - box[3]) / SS:.0f} px above anything under it")
first = int(np.argmin(hidden)); frames = frames[first:] + frames[:first]
print(f"the loop opens {first * STRIDE * 10} ms after the cut, where {hidden[first]:.0%} of the copy is hidden (most hidden: {max(hidden):.0%})")
for f in glob.glob(os.path.join(FR, "f_*.png")): os.remove(f)
for i, f in enumerate(frames): f.save(os.path.join(FR, f"f_{i:03d}.png"))
frames[0].save(os.path.join(OUT, f"run_proposed{SUFFIX}_still.png"))
gif = os.path.join(OUT, f"run_proposed{SUFFIX}.gif")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", os.path.join(FR, "f_%03d.png"), "-filter_complex",
                "[0:v]split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                "-loop", "0", gif], check=True)
print("gif bytes", os.path.getsize(gif), "| loop seconds", len(frames) / FPS)
os._exit(0)
