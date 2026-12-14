"""Schematic animation for the method slide: five learned models predict four steps ahead and drift apart.

Not data.  Five paths leave the current state together and are drawn out one step at a time, spreading as they go,
to show an ensemble looking ahead.  The GIF opens on the finished picture, holds it, then replays the four steps.

    python3 make_fan_gif.py OUT_DIR
"""
import os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]; FR = os.path.join(OUT, "fan_frames"); os.makedirs(FR, exist_ok=True)
W, H, SS, K = 996, 568, 2, 2.0                # saved size (shown at half that), supersampling, scale from the 498 x 284 drawing
FONT = ImageFont.truetype("/usr/share/fonts/truetype/google-fonts/ofl/opensans/OpenSans[wdth,wght].ttf", int(24 * K * SS))
AXES = [ax["name"] if isinstance(ax["name"], str) else ax["name"].decode() for ax in FONT.get_variation_axes()]
FONT.set_variation_by_axes([400 if "eight" in n else 100 for n in AXES])
BLUE, SLATE, MUTE, LINE = (29, 78, 216), (51, 65, 85), (92, 92, 92), (217, 221, 227)
S0, CX, EX = np.array([84.0, 150.0]), 250.0, 410.0
paths = [(np.array([CX, 132.0 + 20.0 * j]), np.array([EX, 130.0 + 44.0 * j])) for j in range(-2, 3)]
bez = lambda C, E, t: (1 - t) ** 2 * S0 + 2 * (1 - t) * t * C + t * t * E
px = lambda p: (p[0] * K * SS, p[1] * K * SS)
steps_x = [bez(paths[0][0], paths[0][1], t)[0] for t in (0.25, 0.5, 0.75, 1.0)]


def picture(progress):
    """The five paths drawn out to ``progress`` steps (0 to 4)."""
    im = Image.new("RGB", (W * SS, H * SS), (255, 255, 255)); d = ImageDraw.Draw(im, "RGBA")
    for x in steps_x: d.line([px((x, 24)), px((x, 236))], fill=LINE + (255,), width=int(2 * K * SS))
    for label, x in zip(["now", "+1", "+2", "+3", "+4"], [S0[0]] + steps_x):
        d.text(px((x, 257)), label, font=FONT, fill=MUTE + (255,), anchor="mm")
    t_end = progress / 4
    for C, E in paths:
        if t_end > 0:
            pts = [px(bez(C, E, t)) for t in np.linspace(0, t_end, max(2, int(60 * t_end)))]
            d.line(pts, fill=(153, 175, 237, 255), width=int(4 * K * SS), joint="curve")
    for C, E in paths:
        for k in range(1, int(np.floor(progress + 1e-9)) + 1):
            x, y = px(bez(C, E, k / 4)); r = 6.5 * K * SS; d.ellipse([x - r, y - r, x + r, y + r], fill=BLUE + (255,))
    x, y = px(S0); r = 13 * K * SS
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=SLATE + (255,), width=int(5 * K * SS))
    return im.resize((W, H), Image.LANCZOS)


SUB = 5
frames = [picture(4)] * 12 + [picture(0)] * 4
for k in range(4): frames += [picture(k + (j + 1) / SUB) for j in range(SUB)]
frames += [picture(4)] * 2
for i, f in enumerate(frames): f.save(os.path.join(FR, f"f_{i:03d}.png"))
gif = os.path.join(OUT, "fan.gif")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", os.path.join(FR, "f_%03d.png"), "-filter_complex",
                "[0:v]split[a][b];[a]palettegen=max_colors=48:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                "-loop", "0", gif], check=True)
print("fan frames", len(frames), "| gif bytes", os.path.getsize(gif), "| loop seconds", len(frames) / 10)
