"""Figures for the final report (vector PDFs), built only from results/summary/*.csv.

    PYTHONPATH=. python3 scripts/make_report_figures.py OUT_DIR

Also prints the numbers quoted in the report's text (error-vs-gain counts, rank correlation, model error
across training lengths), so every figure and sentence comes from the same files.
"""
import csv, json, os, sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import spearmanr

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
S = "results/summary/"
BLUE, ORANGE, GREY, BAND = "#1D4ED8", "#C2410C", "#6B7280", "#EEF0F3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "lines.linewidth": 1.3, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
read = lambda f: list(csv.DictReader(open(S + f)))
fl = lambda x: float(x)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Fig. 1: the problem (three lanes, last frame)
img = Image.open("figures/talk/cover_runs_light.gif"); img.seek(img.n_frames - 1); img = np.asarray(img.convert("RGB"))
fig = plt.figure(figsize=(3.4, 1.22))
ax = fig.add_axes([0.285, 0.0, 0.715, 1.0]); ax.imshow(img, interpolation="lanczos"); ax.axis("off")
lanes = [("As trained", "8.8 m/s", BLUE), ("3× body mass", "1.9 m/s", ORANGE), ("2× motor torque", "0 m/s, flipped", ORANGE)]
h = img.shape[0]
for i, (name, speed, col) in enumerate(lanes):
    y = 1.0 - (i + 0.58) / 3.0
    fig.text(0.0, y + 0.06, name, ha="left", va="center", fontsize=7.5, color="#111111")
    fig.text(0.0, y - 0.08, speed, ha="left", va="center", fontsize=7.5, color=col, fontweight="bold")
save(fig, "fig_teaser.pdf")

# ---------------------------------------------------------------- data for the mass / motor-strength sweep
main, adapt, err = read("halfcheetah_main.csv"), read("halfcheetah_adapt.csv"), read("halfcheetah_model_error.csv")
nom = next(r for r in err if r["axis"] == "nominal"); e0, d0 = fl(nom["err_frozen"]), fl(nom["disagreement"])


def sweep(rows, label, axis):
    out = []
    for r in rows:
        if r.get("label", label) != label: continue
        if r["axis"] == "nominal" or r["axis"] == axis:
            x = fl(r[axis]) if r["axis"] == axis else 1.0
            out.append((x, r))
    return sorted(out, key=lambda t: t[0])


fig, axs = plt.subplots(2, 2, figsize=(7.0, 2.95), sharex="col", gridspec_kw=dict(hspace=0.12, wspace=0.22, height_ratios=[1, 1.35]))
YLIM = (-650, 1150)
for c, (axis, xlabel) in enumerate([("mass", "body mass (× nominal)"), ("gear", "motor strength (× nominal)")]):
    top, bot = axs[0, c], axs[1, c]
    for a in (top, bot):
        a.axvspan(0.9, 1.1, color=BAND, zorder=0, lw=0); a.set_xscale("log")
    E = sweep(err, None, axis)
    xs = np.array([x for x, _ in E])
    top.plot(xs, [fl(r["err_frozen"]) / e0 for _, r in E], "-o", color=BLUE, ms=3, label="model error, frozen")
    top.plot(xs, [fl(r["err_adapted"]) / e0 for _, r in E], "-o", color=ORANGE, ms=3, label="model error, adapted online")
    top.plot(xs, [fl(r["disagreement"]) / d0 for _, r in E], "--", color=GREY, lw=1.0, label="ensemble disagreement")
    top.axhline(1, color="#9CA3AF", lw=0.6, ls=":")
    top.set_yscale("log"); top.set_yticks([0.5, 1, 2, 4, 8]); top.set_yticklabels(["0.5", "1", "2", "4", "8"])
    top.set_ylim(0.4, 13)
    if c == 0: top.set_ylabel("ratio to nominal")
    top.set_title("Body mass" if c == 0 else "Motor strength", loc="left", fontweight="bold")
    for k, (label, rows, col, dx, mk, ls) in enumerate([
            ("zero-step control", main, GREY, 0.955, "s", "--"), ("frozen planner", main, BLUE, 1.0, "o", "-"),
            ("adapting planner", adapt, ORANGE, 1.047, "D", "-")]):
        lab = {"zero-step control": "SAC via planner (K=0)", "frozen planner": "Langevin-Ens+Pen", "adapting planner": "Langevin-Ens+Adapt"}[label]
        P = sweep(rows, lab, axis)
        x = np.array([v for v, _ in P]) * dx
        m = np.array([fl(r["diff"]) for _, r in P]); lo = np.array([fl(r["diff_lo"]) for _, r in P]); hi = np.array([fl(r["diff_hi"]) for _, r in P])
        bot.errorbar(x, m, yerr=[m - np.maximum(lo, YLIM[0]), np.minimum(hi, YLIM[1]) - m], fmt=mk, ms=3, color=col, ecolor=col,
                     elinewidth=0.8, capsize=1.6, lw=0.9, ls=ls, label=label, zorder=3 + k)
        for xi, l, hh in zip(x, lo, hi):
            if hh > YLIM[1]: bot.annotate("", (xi, YLIM[1]), (xi, YLIM[1] - 70), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=6))
            if l < YLIM[0]: bot.annotate("", (xi, YLIM[0]), (xi, YLIM[0] + 70), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, mutation_scale=6))
    bot.axhline(0, color="#111111", lw=0.6)
    bot.set_ylim(*YLIM); bot.set_xlabel(xlabel)
    ticks = [0.3, 0.5, 0.7, 1, 1.5, 2, 3] if axis == "mass" else [0.4, 0.5, 0.7, 1, 1.5, 2]
    bot.set_xticks(ticks); bot.set_xticklabels([f"{t:g}" for t in ticks]); bot.minorticks_off(); top.minorticks_off()
    top.set_yticks([0.5, 1, 2, 4, 8]); top.set_yticklabels(["0.5", "1", "2", "4", "8"])
    if c == 0: bot.set_ylabel("return − SAC return")
axs[0, 1].legend(loc="lower center", ncol=3, bbox_to_anchor=(-0.11, 1.2), handlelength=1.8, columnspacing=1.2)
axs[1, 1].legend(loc="upper center", ncol=3, bbox_to_anchor=(-0.11, -0.25), handlelength=1.8, columnspacing=1.2)
for a in axs[0]: a.text(1.0, 0.46, "training\nrange", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color="#4B5563")
save(fig, "fig_shift_sweep.pdf")

# ---------------------------------------------------------------- Fig. 4: gain against model error, every condition
shifts = read("halfcheetah_shifts.csv"); err_by = {}
for r in err:
    key = (r["mass"], r["gear"], r["friction"], r["slope"], r["damping"], r["integrator"], r["dt_mult"]); err_by[key] = fl(r["err_frozen"]) / e0
pts = []
fam = dict(nominal="in range", mass="body mass", gear="motor strength", friction="friction", slope="slope", damping="joint damping", integrator="simulator", dt_mult="simulator")
for rows in (main, shifts):
    for r in rows:
        if r["label"] != "Langevin-Ens+Pen": continue
        if r["integrator"] == "implicitfast": continue          # identical to nominal physics for this model: same SAC returns, same model error
        key = (r["mass"], r["gear"], r["friction"], r["slope"], r["damping"], r["integrator"], r["dt_mult"])
        inr = 0.899 <= fl(r["mass"]) <= 1.101 and 0.899 <= fl(r["gear"]) <= 1.101 and r["axis"] in ("nominal", "mass", "gear")
        pts.append(dict(e=err_by[key], key=key, m=fl(r["diff"]), lo=fl(r["diff_lo"]), hi=fl(r["diff_hi"]), fam="in range" if inr else fam[r["axis"]],
                        name=f"{r['axis']} {key}"))
print(f"\nerror-vs-gain: {len(pts)} distinct conditions (implicitfast left out: it reproduces nominal exactly)")
for lo_e, hi_e in [(0, 1.25), (1.25, 2.0), (2.0, 99)]:
    sel = [p for p in pts if lo_e <= p["e"] < hi_e]
    print(f"  error {lo_e}-{hi_e}x: {len(sel)} conditions, CI above zero in {sum(p['lo'] > 0 for p in sel)}, below zero in {sum(p['hi'] < 0 for p in sel)}"
          f" | mean gain {np.mean([p['m'] for p in sel]):+.0f}")
    for p in sorted(sel, key=lambda p: p["e"]): print(f"      {p['e']:5.2f}x  {p['m']:+6.0f} [{p['lo']:+.0f}, {p['hi']:+.0f}]  {p['fam']:15s} {p['name']}")
rho = spearmanr([p["e"] for p in pts], [p["lo"] for p in pts])
rho_m = spearmanr([p["e"] for p in pts], [p["m"] for p in pts])
print(f"  Spearman: error vs lower CI bound {rho.statistic:+.2f} (p={rho.pvalue:.4f}); error vs mean gain {rho_m.statistic:+.2f} (p={rho_m.pvalue:.3f})")

diag = pd.read_csv(S + "halfcheetah_expected_vs_realized.csv")
dkey = lambda m, g, f, sl, d, i, t: (round(float(m), 3), round(float(g), 3), round(float(f), 3), round(float(sl), 3), round(float(d), 3), str(i), round(float(t), 3))
expected = {dkey(r.mass, r.gear, r.friction, r.slope, r.damping, r.integrator, r.dt_mult): r.expected for r in diag.itertuples()}
fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.4, 3.85), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=0.12))
YL = (-1100, 1300)
for a_ in (ax, bx):
    a_.axvspan(0.5, 1.25, color=BAND, lw=0, zorder=0); a_.axvline(2.0, color="#9CA3AF", lw=0.6, ls=":")
markers = {"in range": "o", "body mass": "s", "motor strength": "D", "slope": "^", "friction": "v", "joint damping": "P", "simulator": "X"}
for p in pts:
    clear = p["lo"] > 0
    col = BLUE if clear else GREY
    ax.errorbar(p["e"], p["m"], yerr=[[p["m"] - max(p["lo"], YL[0])], [min(p["hi"], YL[1]) - p["m"]]], fmt=markers[p["fam"]], ms=4,
                mfc=col if clear else "white", mec=col, ecolor=col, elinewidth=0.7, capsize=1.4, mew=0.9, zorder=3)
    if p["hi"] > YL[1]: ax.annotate("", (p["e"], YL[1]), (p["e"], YL[1] - 90), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5))
    if p["lo"] < YL[0]: ax.annotate("", (p["e"], YL[0]), (p["e"], YL[0] + 90), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.7, mutation_scale=5))
    k = dkey(*[v for v in p["key"]])
    bx.plot(p["e"], expected[k], markers[p["fam"]], ms=4, mfc=col if clear else "white", mec=col, mew=0.9, zorder=3)
ax.axhline(0, color="#111111", lw=0.6)
ax.set_xscale("log"); ax.set_xlim(0.8, 14); ax.set_ylim(*YL)
ax.set_ylabel("realized gain:\nreturn \u2212 SAC return")
bx.set_yscale("log"); bx.set_ylim(0.2, 40); bx.set_yticks([0.3, 1, 3, 10, 30]); bx.set_yticklabels(["0.3%", "1%", "3%", "10%", "30%"])
bx.set_ylabel("expected gain:\nmodel-predicted, % of $J$")
bx.set_xticks([1, 1.25, 2, 4, 8]); bx.set_xticklabels(["1", "1.25", "2", "4", "8"]); bx.minorticks_off(); ax.minorticks_off()
bx.set_xlabel("model one-step error (\u00d7 nominal)")
for t_, l_ in zip("ab", (ax, bx)): l_.text(0.015, 0.97, f"({t_})", transform=l_.transAxes, ha="left", va="top", fontsize=7.5, fontweight="bold")
h = [Line2D([], [], ls="", marker=m, color="#374151", mfc="white", ms=4, mew=0.9, label=k) for k, m in markers.items()]
h += [Line2D([], [], ls="", marker="o", color=BLUE, ms=4, label="realized gain clear"), Line2D([], [], ls="", marker="o", color=GREY, mfc="white", ms=4, mew=0.9, label="CI includes 0")]
bx.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=3, fontsize=6.3, handletextpad=0.3, columnspacing=0.9)
for x0, x1, lo_e, hi_e in [(0.8, 1.25, 0, 1.25), (1.25, 2.0, 1.25, 2.0), (2.0, 14, 2.0, 99)]:
    sel = [p for p in pts if lo_e <= p["e"] < hi_e]
    ax.text(np.sqrt(x0 * x1), 1.02, f"{sum(p['lo'] > 0 for p in sel)}/{len(sel)}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5, color="#374151")
save(fig, "fig_error_vs_gain.pdf")

# ---------------------------------------------------------------- Fig. 5: three training lengths
lr, lo_ = read("halfcheetah_longrun.csv"), read("halfcheetah_longood.csv")
me = [r for r in read("halfcheetah_longood_model_error.csv") if r["stop_at_k"]]
T = [300, 600, 1000]; xt = np.array([0.3, 0.6, 1.0])
fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.8), gridspec_kw=dict(wspace=0.38))


def line(ax, rows, pick, col, mk, ls, label, dx):
    m = np.array([fl(pick(t)["gain"]) for t in T]); lo = np.array([fl(pick(t)["lo"]) for t in T]); hi = np.array([fl(pick(t)["hi"]) for t in T])
    ax.errorbar(xt + dx, m, yerr=[m - lo, hi - m], fmt=mk + ls, color=col, ms=3.2, elinewidth=0.8, capsize=1.8, lw=1.1, label=label)


g = lambda method: (lambda t: next(r for r in lr if r["stop_at_k"] == str(t) and r["method"] == method))
line(axs[0], lr, g("zero-step control"), GREY, "s", "--", "zero-step control", -0.025)
line(axs[0], lr, g("planner, 6 steps"), BLUE, "o", "-", "planner, K = 6", 0.0)
line(axs[0], lr, g("planner, 12 steps"), BLUE, "^", ":", "planner, K = 12", 0.025)
grp = "heavier body or weaker motors (6)"
g2 = lambda method: (lambda t: next(r for r in lo_ if r["stop_at_k"] == str(t) and r["group"] == grp and r["method"] == method))
line(axs[1], lo_, g2("zero-step control"), GREY, "s", "--", "zero-step control", -0.025)
line(axs[1], lo_, g2("frozen planner"), BLUE, "o", "-", "frozen planner", 0.0)
line(axs[1], lo_, g2("adapting planner"), ORANGE, "D", "-", "adapting planner", 0.025)
for a, title in zip(axs[:2], ["(a) In training range", "(b) Heavier or weaker"]):
    a.axhline(0, color="#111111", lw=0.6); a.set_title(title, loc="left", fontweight="bold", fontsize=7.6); a.set_ylim(-120, 440)
    a.set_ylabel("return − SAC return")
    a.legend(loc="upper right", fontsize=6.3, handlelength=1.8, borderaxespad=0.1)
avg = lambda t, kind, col: np.mean([fl(r[col]) for r in me if r["stop_at_k"] == str(t) and r["kind"] == kind])
series = [("in range, frozen", "in", "err_frozen", BLUE, "o", "-"), ("heavier/weaker, frozen", "under", "err_frozen", BLUE, "s", "--"),
          ("heavier/weaker, adapted", "under", "err_adapted", ORANGE, "D", "-")]
print("\nmodel one-step error by training length (300k / 600k / 1M):")
for label, kind, col, c, mk, ls in series:
    ys = [avg(t, kind, col) for t in T]; print(f"  {label:26s} " + " / ".join(f"{y:.3f}" for y in ys))
    axs[2].plot(xt, ys, mk + ls, color=c, ms=3.2, lw=1.1, label=label)
axs[2].set_ylim(0, 0.27); axs[2].set_ylabel("one-step error"); axs[2].set_title("(c) Model one-step error", loc="left", fontweight="bold", fontsize=7.6)
axs[2].legend(loc="center right", fontsize=6.3, handlelength=1.8, bbox_to_anchor=(1.0, 0.62), borderaxespad=0.1)
for a in axs:
    a.set_xticks(xt); a.set_xticklabels(["300k", "600k", "1M"]); a.set_xlim(0.2, 1.1); a.set_xlabel("SAC training steps")
save(fig, "fig_training_length.pdf")
print("\nSAC in-range return by training length:", [round(fl(g("planner, 6 steps")(t)["sac_return"])) for t in T])
print("SAC heavier/weaker return by training length:", [round(fl(g2("frozen planner")(t)["sac_return"])) for t in T])

# ---------------------------------------------------------------- full-width Figure 1 in the example paper's style: problem | method | result
lanes = Image.open("figures/talk/cover_runs_light.gif"); lanes.seek(lanes.n_frames - 1); lanes = np.asarray(lanes.convert("RGB"))
lang = Image.open("figures/talk/langevin.gif"); lang.seek(0); lang = np.asarray(lang.convert("RGB"))
fig = plt.figure(figsize=(7.0, 1.62))
gs = fig.add_gridspec(3, 3, width_ratios=[2.45, 2.25, 2.0], wspace=0.12, hspace=0.55, left=0.0, right=0.995, top=0.93, bottom=0.2)
lane_h = lanes.shape[0] // 3
for i, (name, speed) in enumerate([("As trained", "8.8 m/s"), ("3× body mass", "1.9 m/s"), ("2× motor torque", "flipped, 0 m/s")]):
    a = fig.add_subplot(gs[i, 0]); a.imshow(lanes[i * lane_h:(i + 1) * lane_h], interpolation="lanczos", aspect="equal"); a.axis("off")
    a.set_title(f"{name}: {speed}", loc="left", fontsize=7, pad=1.5)
a = fig.add_subplot(gs[:, 1]); a.imshow(lang, interpolation="lanczos"); a.axis("off")
a = fig.add_subplot(gs[:, 2])
HL = json.load(open(S + "halfcheetah_headline.json"))
g_in, g_under = HL["in range (0.9-1.1)"], HL["out of range, under-powered (mass up or gear down)"]
pick = lambda g, lab: (g["methods"][lab]["diff"], g["methods"][lab]["lo"], g["methods"][lab]["hi"], g["sac_mean"])
bars = [("in\nrange", *pick(g_in, "Langevin-Ens+Pen"), BLUE), ("heavier\nor weaker", *pick(g_under, "Langevin-Ens+Pen"), BLUE),
        ("heavier\nor weaker", *pick(g_under, "Langevin-Ens+Adapt"), ORANGE)]
print("teaser bars:", [(round(b[1]), round(b[2]), round(b[3]), round(100 * b[1] / b[4], 1)) for b in bars])
for k, (lab, m, lo, hi, sac, col) in enumerate(bars):
    a.bar(k, m, width=0.62, color=col, alpha=0.9, zorder=2)
    a.errorbar(k, m, yerr=[[m - lo], [hi - m]], color="#111111", elinewidth=0.8, capsize=2, zorder=3)
    a.text(k, hi + 10, f"{100 * m / sac:+.1f}%", ha="center", va="bottom", fontsize=7, color="#111111")
a.axhline(0, color="#111111", lw=0.6); a.set_ylim(min(-40, min(b[2] for b in bars) - 30), max(b[3] for b in bars) + 115); a.set_xlim(-0.55, 2.55)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=BLUE, label="frozen model"), Patch(color=ORANGE, label="adapted online")], loc="upper center", ncol=2, fontsize=6.3, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)
a.set_xticks(range(3)); a.set_xticklabels([b[0] for b in bars], fontsize=6.5); a.tick_params(axis="x", length=0)
a.set_ylabel("return − SAC return", fontsize=7); a.tick_params(axis="y", labelsize=6.5)
save(fig, "fig_teaser_wide.pdf")
