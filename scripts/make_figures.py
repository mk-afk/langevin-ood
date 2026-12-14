"""Summary tables (results/summary/*.csv) and figures (figures/*.png) from the evaluation logs."""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lood import analysis, experiments

p = argparse.ArgumentParser()
p.add_argument("--env", default="halfcheetah")
a = p.parse_args()
ENV = a.env
os.makedirs("figures", exist_ok=True)
os.makedirs("results/summary", exist_ok=True)

# -- style: quiet chrome, 2px lines, ringed markers; one fixed colour and marker per method -----------
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
STYLE = {   # label: (colour, marker)   colours are the validated categorical slots, in fixed order
    "SAC": ("#257de0", "o"),
    "Langevin-Det": ("#f47230", "s"),
    "Langevin-Ens": ("#00b894", "^"),
    "Langevin-Ens+Pen": ("#f2a600", "D"),
    "Langevin-Ens+Adapt": ("#ee7fac", "v"),
    "SAC via planner (K=0)": ("#8a8a8a", "P"),    # control: zero Langevin steps, i.e. SAC's own action
}
CONTROL = "SAC via planner (K=0)"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 170})
LO, HI = experiments.TRAIN_RANGE


def load(exp):
    return analysis.load(f"results/{ENV}_{exp}.*.jsonl")


def line(ax, x, y, lo=None, hi=None, label=None, color=None, marker="o", offset=0.0):
    x = np.asarray(x, float) * (1 + offset)
    if lo is not None:
        ax.vlines(x, lo, hi, color=color, lw=1.2, alpha=0.75)
    ax.plot(x, y, color=color, lw=2, marker=marker, ms=6.5, mec=SURFACE, mew=1.3, label=label, solid_capstyle="round")


def sweep_axes(ax, axis, title):
    ax.axvspan(LO, HI, color="#000000", alpha=0.06, lw=0)
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel({"mass": "body-mass scale", "gear": "actuator-strength scale"}[axis] + "  (shaded: SAC training range)")


def set_ticks(ax, values):
    ax.set_xticks(sorted(values))
    ax.set_xticklabels([f"{v:g}" for v in sorted(values)])
    ax.minorticks_off()


def sweep_figure(table, labels, fname, diff_labels=None, suptitle=None):
    """Top row: return against the shift.  Bottom row: paired difference to SAC with 95% intervals."""
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex="col", gridspec_kw=dict(height_ratios=[1.25, 1]))
    nominal = table[table.axis == "nominal"]
    for c, axis in enumerate(["mass", "gear"]):
        sub = pd.concat([table[table.axis == axis], nominal])
        for k, label in enumerate(labels):
            g = sub[sub.label == label].sort_values(axis)
            if not len(g):
                continue
            col, mk = STYLE[label]
            line(axs[0, c], g[axis], g["mean"], g["lo"], g["hi"], label, col, mk, offset=0.012 * (k - (len(labels) - 1) / 2))
        for k, label in enumerate(diff_labels or [l for l in labels if l != "SAC"]):
            g = sub[sub.label == label].sort_values(axis)
            if not len(g) or "diff" not in g:
                continue
            col, mk = STYLE[label]
            line(axs[1, c], g[axis], g["diff"], g["diff_lo"], g["diff_hi"], label, col, mk, offset=0.012 * (k - 1.5))
        axs[1, c].axhline(0, color=INK2, lw=0.8)
        sweep_axes(axs[1, c], axis, "Planner minus SAC (grey: zero-step control)")
        axs[0, c].axvspan(LO, HI, color="#000000", alpha=0.06, lw=0)
        axs[0, c].set_title(f"Return vs {'body mass' if axis == 'mass' else 'actuator strength'}")
        set_ticks(axs[1, c], sub[axis].unique())
    axs[0, 0].set_ylabel("episode return")
    axs[1, 0].set_ylabel("return difference")
    axs[0, 0].legend(loc="lower center", ncol=2, fontsize=8)
    if suptitle:
        fig.suptitle(suptitle, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", fname))
    plt.close(fig)


def cond_label(cond_json):
    d = json.loads(cond_json)
    return ", ".join(f"{k} {v}" if isinstance(v, str) else f"{k} \u00d7{v:g}" if k not in ("slope",) else f"slope {v:+g}\u00b0" for k, v in d.items()) or "nominal"


def add_axis(table):
    table = table.copy()
    table["axis"] = table.apply(analysis.axis_of, axis=1)
    return table


def save(table, name):
    cols = [c for c in table.columns if c not in ("cond",)]
    table[cols].to_csv(os.path.join("results", "summary", f"{ENV}_{name}.csv"), index=False)


# ---- SAC training curves --------------------------------------------------------------------------
logs = sorted(glob.glob(os.path.join("runs", ENV, "seed*", "train_log.csv")))
if logs:
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for k, f in enumerate(logs):
        d = pd.read_csv(f)
        ax.plot(d.step / 1e3, d.eval_nominal, color="#257de0", lw=2, alpha=min(1.0, 0.45 + 0.1 * k), label=f"agent {k}: nominal physics")
        ax.plot(d.step / 1e3, d.eval_corner_mean, color=INK2, lw=1.2, alpha=min(1.0, 0.45 + 0.1 * k), label=f"agent {k}: corners of training range")
    ax.set_xlabel("environment steps (thousands)"); ax.set_ylabel("evaluation return"); ax.set_title(f"SAC training, {ENV}")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"figures/{ENV}_training.png"); plt.close(fig)

# ---- main comparison ----------------------------------------------------------------------------
main = load("main")
if len(main):
    floor = load("floor")
    t = add_axis(analysis.comparison_table(pd.concat([main, floor]) if len(floor) else main))
    save(t, "main")
    planners = ["Langevin-Det", "Langevin-Ens", "Langevin-Ens+Pen"]
    sweep_figure(t, ["SAC"] + planners, f"{ENV}_main.png", diff_labels=([CONTROL] if len(floor) else []) + planners)

# ---- online adaptation ----------------------------------------------------------------------------
adapt = load("adapt")
if len(adapt) and len(main):
    both = pd.concat([main[main.label.isin(["SAC", "Langevin-Ens"])], adapt])
    t = add_axis(analysis.comparison_table(both))
    save(t, "adapt")
    sweep_figure(t, ["SAC", "Langevin-Ens", "Langevin-Ens+Adapt"], f"{ENV}_adapt.png")
    d = analysis.paired_difference(both, "Langevin-Ens+Adapt", "Langevin-Ens")
    save(add_axis(d), "adapt_vs_frozen")

# ---- model error and disagreement along SAC's trajectories ---------------------------------------------
mon = load("monitor")
if len(mon):
    rows = []
    for _, r in mon.iterrows():
        f = lambda k: float(np.mean(r["info_" + k]))
        rows.append(dict(seed=r.seed, cond=r.cond, **{c: r[c] for c in analysis.PHYS_DEFAULTS}, sac_return=r.mean_return,
                         err_frozen=f("err_frozen"), err_adapted=f("err_adapted"), disagreement=f("dis_onestep")))
    m = pd.DataFrame(rows)
    agg = m.groupby("cond", sort=False).agg({**{c: "first" for c in analysis.PHYS_DEFAULTS}, "sac_return": "mean", "err_frozen": "mean",
                                               "err_adapted": "mean", "disagreement": "mean"}).reset_index()
    agg = add_axis(agg)
    save(agg, "model_error")
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for c, axis in enumerate(["mass", "gear"]):
        g = pd.concat([agg[agg.axis == axis], agg[agg.axis == "nominal"]]).sort_values(axis)
        line(axs[c], g[axis], g.err_frozen, label="one-step error, frozen model", color="#257de0", marker="o")
        line(axs[c], g[axis], g.err_adapted, label="one-step error, adapted online", color="#ee7fac", marker="v")
        line(axs[c], g[axis], g.disagreement, label="ensemble disagreement", color=INK2, marker="s")
        sweep_axes(axs[c], axis, f"Model error vs {'body mass' if axis == 'mass' else 'actuator strength'}")
        set_ticks(axs[c], g[axis].unique())
    axs[0].set_ylabel("RMS, normalised state-change units"); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"figures/{ENV}_model_error.png"); plt.close(fig)

# ---- Langevin step size / steps / noise / temperature ---------------------------------------------
hp = load("hparams")
if len(hp):
    t = analysis.comparison_table(hp)
    save(add_axis(t), "hparams")
    cfg = experiments.config(ENV); P = cfg["planner"]
    probes = list(dict.fromkeys(hp.cond))
    groups = [("step size  eta", "eta x", lambda s: P["eta"] * float(s), P["eta"]),
              ("Langevin steps  K", "K=", float, P["K"]),
              ("noise level  beta", "beta=", float, P["beta"]),
              ("temperature  tau / alpha", "tau x", lambda s: P["tau_scale"] * float(s), P["tau_scale"])]
    fig, axs = plt.subplots(len(probes), 4, figsize=(12, 2.2 * len(probes) + 0.7), sharey="row", sharex="col", squeeze=False)
    for i, cond in enumerate(probes):          # one row per physics condition: their noise levels differ by an order of magnitude
        for j, (title, prefix, conv, default) in enumerate(groups):
            ax = axs[i, j]
            pts = [(default, t[(t.label == "default") & (t.cond == cond)])]
            pts += [(conv(l[len(prefix):]), t[(t.label == l) & (t.cond == cond)]) for l in dict.fromkeys(t.label) if l.startswith(prefix)]
            pts = sorted([(x, r.iloc[0]) for x, r in pts if len(r)], key=lambda q: q[0])
            xs = np.arange(len(pts))
            k = [x for x, _ in pts].index(default)
            ax.axvspan(k - 0.32, k + 0.32, color="#000000", alpha=0.06, lw=0)       # the default setting
            ax.vlines(xs, [r.diff_lo for _, r in pts], [r.diff_hi for _, r in pts], color="#257de0", lw=1.2, alpha=0.75)
            ax.plot(xs, [r["diff"] for _, r in pts], color="#257de0", lw=2, marker="o", ms=6.5, mec=SURFACE, mew=1.3)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_xticks(xs); ax.set_xticklabels([f"{x:g}" for x, _ in pts])
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(f"{cond_label(cond)}\nreturn minus SAC")
    fig.suptitle("Langevin settings (shaded: default); bars are 95% intervals", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(); fig.savefig(f"figures/{ENV}_hparams.png"); plt.close(fig)

# ---- disagreement-controlled noise; other shifts ------------------------------------------------------
for exp in ("noise", "shifts"):
    d = load(exp)
    if not len(d):
        continue
    if exp == "noise" and len(main):     # SAC and the fixed-noise planner for these conditions come from "main"
        extra = main[main.cond.isin(set(d.cond)) & main.label.isin(["SAC", "Langevin-Ens+Pen"])].copy()
        extra["label"] = extra.label.replace({"Langevin-Ens+Pen": "fixed noise"})
        d = pd.concat([extra, d])
    if not (d.label == "SAC").any():
        continue
    if exp == "shifts" and len(load("floor_shifts")):
        d = pd.concat([d, load("floor_shifts")])
    t = add_axis(analysis.comparison_table(d))
    save(t, exp)
    conds = list(dict.fromkeys(t.cond))
    labels = [l for l in dict.fromkeys(t.label) if l != "SAC"]
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(conds) + 1.4))
    labels = [l for l in labels if l == CONTROL] + [l for l in labels if l != CONTROL]
    spare = iter(["#f47230", "#00b894", "#f2a600", "#ee7fac"])
    for k, label in enumerate(labels):
        g = t[t.label == label].set_index("cond").reindex(conds)
        col = STYLE[label][0] if label in STYLE else next(spare)
        y = np.arange(len(conds)) + 0.18 * (k - (len(labels) - 1) / 2)
        ax.hlines(y, g.diff_lo, g.diff_hi, color=col, lw=1.4, alpha=0.8)
        ax.plot(g["diff"], y, "o", color=col, ms=6.5, mec=SURFACE, mew=1.3,
                label="control: zero steps (SAC's action)" if label == CONTROL else label)
    sac = t[t.label == "SAC"].set_index("cond").loc[conds]
    ax.set_yticks(np.arange(len(conds)))
    ax.set_yticklabels([f"{cond_label(c)}   (SAC {m:,.0f})" for c, m in zip(conds, sac["mean"])])
    ax.axvline(0, color=INK2, lw=0.8); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("return minus SAC (95% interval)"); ax.legend(fontsize=8, loc="best")
    ax.set_title("Disagreement-controlled noise" if exp == "noise" else "Other environment changes")
    fig.tight_layout(); fig.savefig(f"figures/{ENV}_{exp}.png"); plt.close(fig)

# ---- compute time ----------------------------------------------------------------------------------
tfile = os.path.join("results", f"{ENV}_timing.json")
if os.path.exists(tfile):
    T = json.load(open(tfile))
    pd.DataFrame([{k: v for k, v in r.items() if k != "method"} for r in T["rows"]]).to_csv(f"results/summary/{ENV}_timing.csv", index=False)
print("figures:", sorted(os.listdir("figures")))
