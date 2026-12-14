"""Two plain matplotlib figures for the talk slides, drawn from the results files (not part of the report).

    PYTHONPATH=. python3 scripts/make_talk_figures.py OUT_DIR
"""
import math, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); RES = "results/summary"
BLUE, ORANGE = "#1D4ED8", "#C2410C"          # in the training range / outside it
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "axes.labelsize": 20, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17})

# ---- figure A: model error and planner gain against body mass ------------------------------------------------------
m = pd.read_csv(f"{RES}/halfcheetah_main.csv")
m = m[(m.label == "Langevin-Ens+Pen") & (m.gear == 1.0) & (m.friction == 1.0) & (m.slope == 0.0) & (m.damping == 1.0) & (m.integrator == "default") & (m.dt_mult == 1.0)].sort_values("mass")
e = pd.read_csv(f"{RES}/halfcheetah_model_error.csv"); e = e[(e.gear == 1.0) & e.axis.isin(["mass", "nominal"])].sort_values("mass")
e["ratio"] = e.err_frozen / float(e[e.mass == 1.0].err_frozen.iloc[0])
inside = lambda v: 0.9 - 1e-9 <= v <= 1.1 + 1e-9
fig, (a, b) = plt.subplots(2, 1, figsize=(10.4, 6.8), sharex=True, gridspec_kw={"height_ratios": [1, 1.45], "hspace": 0.12})
for ax in (a, b):
    ax.axvspan(0.9, 1.1, color="0.88", zorder=0); ax.grid(True, color="0.9", zorder=0)
a.plot(e.mass, e.ratio, "-", color="0.3", lw=2.5, zorder=2)
a.scatter(e.mass, e.ratio, s=90, color=[BLUE if inside(v) else ORANGE for v in e.mass], zorder=3)
a.set_ylabel("model error\n(× nominal)"); a.set_yticks([1, 2, 3, 4]); a.set_ylim(0.6, 4.5)
a.text(1.0, 4.05, "training\nrange", ha="center", va="top", fontsize=16, color="0.25")
LIM = 450
b.axhline(0, color="0.3", lw=1.2, zorder=1)
for mask, colour, label in ((m.mass.map(inside), BLUE, "in range"), (~m.mass.map(inside), ORANGE, "out of range")):
    s = m[mask]
    b.errorbar(s.mass, s["diff"], yerr=[s["diff"] - s.diff_lo, s.diff_hi - s["diff"]], fmt="o", ms=10, color=colour, elinewidth=3, capsize=6, capthick=2.5, label=label, zorder=3)
for r in m.itertuples():                      # intervals that run past the axis get an arrowhead at the edge
    if r.diff_hi > LIM: b.plot([r.mass], [LIM - 18], marker="^", ms=11, color=ORANGE, clip_on=False, zorder=4)
    if r.diff_lo < -LIM: b.plot([r.mass], [-LIM + 18], marker="v", ms=11, color=ORANGE, clip_on=False, zorder=4)
b.set_ylim(-LIM, LIM); b.set_ylabel("planner gain over SAC\n(return)"); b.set_xlabel("body mass (× nominal)")
b.set_xscale("log"); b.set_xticks([0.3, 0.5, 1, 2, 3]); b.set_xticklabels(["0.3", "0.5", "1", "2", "3"]); b.minorticks_off(); b.set_xlim(0.26, 3.45)
b.legend(loc="lower right", framealpha=1)
fig.savefig(os.path.join(OUT, "fig_mass.png"), dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)

# ---- figure B: the in-range gain after 300k, 600k and 1M training steps ---------------------------------------------
lr = pd.read_csv(f"{RES}/halfcheetah_longrun.csv"); lr = lr[lr.method == "planner, 6 steps"].set_index("stop_at_k").loc[[300, 600, 1000]]
fig, ax = plt.subplots(figsize=(9.0, 6.0))
x = ["300k", "600k", "1M"]
ax.grid(True, axis="y", color="0.9", zorder=0)
ax.bar(x, lr.gain, width=0.55, color=BLUE, zorder=2)
ax.errorbar(x, lr.gain, yerr=[lr.gain - lr.lo, lr.hi - lr.gain], fmt="none", ecolor="0.15", elinewidth=3, capsize=10, capthick=2.5, zorder=3)
for i, r in enumerate(lr.itertuples()): ax.text(i, r.hi + 8, f"+{r.gain:.0f}", ha="center", va="bottom", fontsize=20, fontweight="bold")
ax.axhline(0, color="0.3", lw=1.2); ax.set_ylim(0, 280); ax.set_xlabel("SAC training steps"); ax.set_ylabel("planner gain over SAC (return)")
fig.savefig(os.path.join(OUT, "fig_training.png"), dpi=200, bbox_inches="tight", pad_inches=0.08, facecolor="white"); plt.close(fig)
from PIL import Image
for n in ("fig_mass.png", "fig_training.png"): print(n, Image.open(os.path.join(OUT, n)).size)
