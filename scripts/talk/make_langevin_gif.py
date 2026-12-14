"""Schematic animation for the method slide: four Langevin chains refine SAC's action.

Not data.  A two-dimensional stand-in for the planner's objective, log p(e) = predicted return / tau - |e|^2 / 2,
with the planner's real structure: 4 chains start at SAC's action, each takes 6 noisy gradient steps, and the chain
that ends highest is executed.  The GIF opens on the finished picture, holds it, then replays the steps.

    python3 make_langevin_gif.py OUT_DIR
"""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]; FR = os.path.join(OUT, "langevin_frames"); os.makedirs(FR, exist_ok=True)
W, H, SS = 980, 560, 2                       # saved size (shown at half that on the slide); drawn at twice, then shrunk
FONT = ImageFont.truetype("/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf", 48 * SS)
AXES = [ax["name"] if isinstance(ax["name"], str) else ax["name"].decode() for ax in FONT.get_variation_axes()]
FONT.set_variation_by_axes([600 if "eight" in n else 100 for n in AXES])        # semibold, normal width
BLUE, ORANGE, SLATE, INK = (29, 78, 216), (194, 65, 12), (51, 65, 85), (17, 20, 24)
N_CHAINS, N_STEPS = 4, 6
PEAK, START = np.array([660.0, 190.0]), np.array([165.0, 400.0])                  # pixels of the saved picture
AX_LONG, AX_SHORT, TILT = 300.0, 150.0, np.radians(-14)                           # the stand-in objective: one tilted ridge
ETA, NOISE = 0.2 * AX_LONG ** 2, 17.0                                             # step size; noise per step and coordinate, pixels
R = np.array([[np.cos(TILT), -np.sin(TILT)], [np.sin(TILT), np.cos(TILT)]])
M = R @ np.diag([1 / AX_LONG ** 2, 1 / AX_SHORT ** 2]) @ R.T
logp = lambda u: -0.5 * (u - PEAK) @ M @ (u - PEAK)
grad = lambda u: -M @ (u - PEAK)

best_seed, best_score = None, -1e9
for seed in range(600):                      # pick a draw whose four chains spread visibly and stay in the frame
    rng = np.random.default_rng(seed); chains = np.zeros((N_CHAINS, N_STEPS + 1, 2)); chains[:, 0] = START
    for k in range(N_STEPS):
        for c in range(N_CHAINS):
            chains[c, k + 1] = chains[c, k] + ETA * grad(chains[c, k]) + NOISE * rng.standard_normal(2)
    ends = chains[:, -1]; lp = np.array([logp(e) for e in ends]); order = np.sort(lp)
    inside = ((chains[..., 0] > 60) & (chains[..., 0] < W - 250) & (chains[..., 1] > 50) & (chains[..., 1] < H - 60)).all()
    gaps = [np.linalg.norm(ends[i] - ends[j]) for i in range(N_CHAINS) for j in range(i)]
    score = min(min(gaps), 45) + 300 * min(order[-1] - order[-2], 0.05) if inside else -1e9
    if score > best_score: best_seed, best_score, CH, LP = seed, score, chains.copy(), lp
best = int(LP.argmax()); print("seed", best_seed, "| best chain", best, "| ends", np.round(CH[:, -1]).tolist(), "| axes", AXES)
px = lambda p: (p[0] * SS, p[1] * SS)

# ---- the landscape: filled bands from light to less light towards the peak, with thin rings ------------------------
yy, xx = np.mgrid[0:H * SS, 0:W * SS]; D = np.stack([xx / SS, yy / SS], -1) - PEAK
Q = np.einsum("...i,ij,...j->...", D, M, D)
levels = [0.16, 0.62, 1.4, 2.5, 3.9, 5.6]
tints = [(208, 222, 252), (219, 230, 253), (229, 237, 254), (238, 243, 254), (245, 248, 255), (250, 251, 255)]
base = np.full((H * SS, W * SS, 3), 255, np.uint8)
for lv, t in sorted(zip(levels, tints), reverse=True): base[Q < lv] = t
ring = np.zeros((H * SS, W * SS), bool)
for lv in levels:
    inside = Q < lv; edge = inside ^ np.roll(inside, 1, 0) | inside ^ np.roll(inside, 1, 1)
    for d in range(1, SS + 1): edge |= np.roll(edge, d, 0) | np.roll(edge, d, 1)
    ring |= edge
base[ring] = (176, 196, 240)
BASE = Image.fromarray(base)


def picture(progress, finished):
    """Chains drawn up to ``progress`` steps (a float); ``finished`` adds the winner's highlight and its label."""
    im = BASE.copy(); d = ImageDraw.Draw(im, "RGBA")
    for c in sorted(range(N_CHAINS), key=lambda c: c == best):          # the winner is drawn last, on top
        strong = finished and c == best
        col = (BLUE + (255,)) if c == best else ORANGE + ((255,) if not finished else (150,))   # the executed chain is blue, the others orange
        full = int(np.floor(progress)); pts = [CH[c, k] for k in range(full + 1)]
        if progress > full and full < N_STEPS: pts.append(CH[c, full] + (progress - full) * (CH[c, full + 1] - CH[c, full]))
        if len(pts) > 1: d.line([px(p) for p in pts], fill=col, width=(8 if strong else 5) * SS, joint="curve")
        for k in range(1, full + 1):
            x, y = px(CH[c, k]); r = (10 if strong else 7) * SS; d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    x, y = px(START); r = 15 * SS
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=SLATE + (255,), width=5 * SS)
    d.text((x - 18 * SS, y + 26 * SS), "SAC’s action", font=FONT, fill=INK + (255,), anchor="la")
    if finished:
        x, y = px(CH[best, -1]); r = 19 * SS
        d.ellipse([x - r, y - r, x + r, y + r], fill=BLUE + (255,), outline=(255, 255, 255, 255), width=5 * SS)
        d.text((x + 34 * SS, y), "executed", font=FONT, fill=INK + (255,), anchor="lm")
    return im.resize((W, H), Image.LANCZOS)


frames = [picture(N_STEPS, True)] * 14 + [picture(0, False)] * 4
SUB = 4
for k in range(N_STEPS):
    frames += [picture(k + (j + 1) / SUB, False) for j in range(SUB)]
frames += [picture(N_STEPS, False)] * 2
for i, f in enumerate(frames): f.save(os.path.join(FR, f"f_{i:03d}.png"))
frames[0].save(os.path.join(OUT, "langevin_still.png"))
gif = os.path.join(OUT, "langevin.gif")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", os.path.join(FR, "f_%03d.png"), "-filter_complex",
                "[0:v]split[a][b];[a]palettegen=max_colors=64:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                "-loop", "0", gif], check=True)
print("frames", len(frames), "| gif bytes", os.path.getsize(gif), "| loop seconds", len(frames) / 10)
