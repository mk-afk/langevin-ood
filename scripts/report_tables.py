"""Print the tables used in the write-up (step size / steps / noise study, noise schedules, other shifts)."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

p = argparse.ArgumentParser(); p.add_argument("--env", default="halfcheetah"); p.add_argument("--which", nargs="+", default=["hparams", "noise", "shifts"])
a = p.parse_args(); ENV = a.env
fmt = lambda m, lo, hi: f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]"
cond_name = lambda c: ", ".join(f"{k} {v}" for k, v in json.loads(c).items()) or "nominal"

def pooled(df, label, baseline, conds=None):
    """Mean of (label - baseline) over the given conditions, hierarchical interval."""
    conds = conds or [c for c in dict.fromkeys(df[df.label == label].cond)]
    per_seed = []
    for seed in sorted(df.seed.unique()):
        A = df[(df.label == label) & (df.seed == seed)].set_index("cond"); B = df[(df.label == baseline) & (df.seed == seed)].set_index("cond")
        if not all(c in A.index and c in B.index for c in conds):
            continue
        per_seed.append(np.stack([A.loc[c, "returns"] - B.loc[c, "returns"] for c in conds]).mean(0))
    return analysis.hierarchical_ci(per_seed) if per_seed else (np.nan,) * 3

if "hparams" in a.which:
    df = analysis.load(f"results/{ENV}_hparams.*.jsonl")
    if len(df) and (df.label == "SAC").any():
        conds = list(dict.fromkeys(df.cond))
        tf = os.path.join("results", f"{ENV}_timing.json")
        timing = {r["label"]: r["ms_per_decision"] for r in json.load(open(tf))["rows"]} if os.path.exists(tf) else {}
        print("== hparams: return minus SAC, mean [95% interval]; columns:", [cond_name(c) for c in conds], "| all three pooled | n agents")
        sac = df[df.label == "SAC"]
        print("   SAC returns:", [round(float(np.mean([r.mean() for r in sac[sac.cond == c].returns]))) for c in conds])
        rows = []
        for label in [l for l in dict.fromkeys(df.label) if l != "SAC"]:
            n = df[df.label == label].seed.nunique()
            cells = [fmt(*pooled(df, label, "SAC", [c])) for c in conds]
            print(f"   {label:10s} " + " | ".join(f"{c:>22s}" for c in cells) + f" | {fmt(*pooled(df, label, 'SAC', conds)):>22s} | {n}")
            rows.append(dict(setting=label, **{cond_name(c): cell for c, cell in zip(conds, cells)}, pooled=fmt(*pooled(df, label, "SAC", conds))))
        pd.DataFrame(rows).to_csv(f"results/summary/{ENV}_hparams_table.csv", index=False)
        d = df[df.label == "default"]
        if len(d):
            print("   variant minus default, nominal physics only:")
            for label in [l for l in dict.fromkeys(df.label) if l not in ("SAC", "default")]:
                print(f"      {label:10s} {fmt(*pooled(df, label, 'default', [conds[0]]))}")

if "noise" in a.which:
    noise, main = analysis.load(f"results/{ENV}_noise.*.jsonl"), analysis.load(f"results/{ENV}_main.*.jsonl")
    if len(noise):
        conds = list(dict.fromkeys(noise.cond))
        df = pd.concat([main[main.cond.isin(conds) & main.label.isin(["SAC", "Langevin-Ens+Pen"]) & main.seed.isin(noise.seed.unique())], noise])   # same agents as the noise runs
        df["label"] = df.label.replace({"Langevin-Ens+Pen": "fixed noise"})
        print("\n== noise schedules: return minus SAC [95% interval]; then mean applied noise level beta; then schedule minus fixed")
        rows = []
        for c in conds:
            sac = float(np.mean([r.mean() for r in df[(df.label == "SAC") & (df.cond == c)].returns]))
            cells, betas = [], []
            for label in ["fixed noise", "noise up with disagreement", "noise down with disagreement"]:
                cells.append(fmt(*pooled(df, label, "SAC", [c])))
                g = df[(df.label == label) & (df.cond == c)]
                betas.append(float(np.mean([np.mean(x) for x in g.info_beta])) if len(g) else np.nan)
            print(f"   {cond_name(c):10s} SAC {sac:6.0f} | " + " | ".join(f"{x:>22s}" for x in cells) + " | beta " + " ".join(f"{b:.2f}" for b in betas))
            rows.append(dict(condition=cond_name(c), sac=round(sac), fixed=cells[0], up=cells[1], down=cells[2], beta_up=betas[1], beta_down=betas[2]))
        pd.DataFrame(rows).to_csv(f"results/summary/{ENV}_noise_table.csv", index=False)
        for label in ["noise up with disagreement", "noise down with disagreement"]:
            print(f"   {label} minus fixed, pooled over {len(conds)} conditions: {fmt(*pooled(df, label, 'fixed noise', conds))};  minus SAC: {fmt(*pooled(df, label, 'SAC', conds))}")
        print(f"   fixed minus SAC pooled: {fmt(*pooled(df, 'fixed noise', 'SAC', conds))}")

if "shifts" in a.which:
    df = analysis.load(f"results/{ENV}_shifts.*.jsonl")
    if len(df) and (df.label == "SAC").any():
        mon = pd.read_csv(f"results/summary/{ENV}_model_error.csv") if os.path.exists(f"results/summary/{ENV}_model_error.csv") else None
        nominal = analysis.load(f"results/{ENV}_main.*.jsonl"); nominal = nominal[(nominal.label == "SAC") & (nominal.cond == "{}")]
        nom = float(np.mean([r.mean() for r in nominal.returns])) if len(nominal) else np.nan
        print(f"\n== other shifts (nominal SAC {nom:.0f}): SAC return (% of nominal) | planner minus SAC [95% interval] for Det, Ens, Ens+Pen | n agents")
        rows = []
        for c in dict.fromkeys(df.cond):
            sac = float(np.mean([r.mean() for r in df[(df.label == "SAC") & (df.cond == c)].returns]))
            cells = [fmt(*pooled(df, l, "SAC", [c])) for l in ["Langevin-Det", "Langevin-Ens", "Langevin-Ens+Pen"]]
            n = df[(df.label == "Langevin-Ens+Pen") & (df.cond == c)].seed.nunique()
            print(f"   {cond_name(c):24s} SAC {sac:6.0f} ({100 * sac / nom:3.0f}%) | " + " | ".join(f"{x:>22s}" for x in cells) + f" | {n}")
            rows.append(dict(condition=cond_name(c), sac=round(sac), pct=round(100 * sac / nom), det=cells[0], ens=cells[1], pen=cells[2]))
        pd.DataFrame(rows).to_csv(f"results/summary/{ENV}_shifts_table.csv", index=False)
        allc = list(dict.fromkeys(df.cond))
        for l in ["Langevin-Det", "Langevin-Ens", "Langevin-Ens+Pen"]:
            print(f"   {l} minus SAC pooled over {len(allc)} conditions: {fmt(*pooled(df, l, 'SAC', allc))}")
