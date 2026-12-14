"""Does the out-of-range picture change with longer SAC training?  (exploratory, outside the proposal and the report)

For each stopping time T it prints SAC's own return in and out of range, the paired gain over SAC of the zero-step
control, the frozen planner and the adapting planner on the report's twelve out-of-range conditions (two-level
bootstrap over agents and episodes, as in the report), how each gain changes between stopping times, and the
model's one-step prediction error along SAC's own episodes.

    PYTHONPATH=. python3 scripts/longood_report.py [--eval-seeds 2026 2027]
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from lood import analysis, experiments

p = argparse.ArgumentParser()
p.add_argument("--eval-seeds", type=int, nargs="+", default=[2026], help="test seeds to pool (10 episodes per condition each)")
p.add_argument("--out", default="halfcheetah_longood")
a = p.parse_args()
LO, HI = experiments.TRAIN_RANGE
TS = (300, 600, 1000)
SAC, CTRL, FROZEN, ADAPT, MON = "SAC", "SAC via planner (K=0)", "Langevin-Ens+Pen", "Langevin-Ens+Adapt", "SAC (monitor)"
NAMES = [(CTRL, "zero-step control"), (FROZEN, "frozen planner"), (ADAPT, "adapting planner")]


def kind(phys):
    """'in' (inside the training range), 'under' (heavier body or weaker motors) or 'over' (lighter or stronger)."""
    if not phys:
        return "in"
    (ax, v), = phys.items()
    if LO - 1e-9 <= v <= HI + 1e-9:
        return "in"
    return "under" if (ax == "mass") == (v > 1) else "over"


jobs = experiments.build("longood300", "halfcheetah")
key = lambda phys: json.dumps(phys, sort_keys=True)
phys_of = {key(j["phys"]): j["phys"] for j in jobs}
need = sorted({(j["label"], key(j["phys"])) for j in jobs})
cells = {}                                   # (T, agent, label, condition) -> {test seed: record}
for T in TS:
    for f in glob.glob(f"results/halfcheetah_longood{T}.*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            cells.setdefault((T, r["seed"], r["label"], key(r["phys"])), {})[r["eval_seed"]] = r


def val(T, s, label, cond, what="returns"):
    recs = cells[(T, s, label, cond)]
    return np.concatenate([np.asarray(recs[e][what] if what == "returns" else recs[e]["info"][what], float) for e in a.eval_seeds])


complete = lambda T, s: all(set(a.eval_seeds) <= set(cells.get((T, s, l, c), {})) for l, c in need)
agents = [s for s in (0, 1, 2) if all(complete(T, s) for T in TS)]
print(f"test seeds {a.eval_seeds} ({10 * len(a.eval_seeds)} episodes per agent and condition) | agents complete at all three stopping times: {agents}")
print("   complete per stopping time:", {T: [s for s in (0, 1, 2) if complete(T, s)] for T in TS})
if not agents:
    sys.exit(0)
OOD = [c for c in phys_of if kind(phys_of[c]) != "in"]
INR = [c for c in phys_of if kind(phys_of[c]) == "in"]
GROUPS = {"all 12 out of range": OOD,
          "heavier body or weaker motors (6)": [c for c in OOD if kind(phys_of[c]) == "under"],
          "lighter body or stronger motors (6)": [c for c in OOD if kind(phys_of[c]) == "over"]}


def diffs(T, s, label, ref, conds):          # per episode index, averaged over the conditions (as scripts/headline.py)
    return np.stack([val(T, s, label, c) - val(T, s, ref, c) for c in conds]).mean(0)


def ci(vectors):
    m, lo, hi = analysis.hierarchical_ci(vectors)
    return m, lo, hi, [float(v.mean()) for v in vectors]


def level(T, label, conds, what="returns"):
    return float(np.mean([np.mean([val(T, s, label, c, what).mean() for c in conds]) for s in agents]))


rows, cond_rows, err_rows = [], [], []
for T in TS:
    inr = level(T, MON, INR)
    print(f"\n=== stop at {T}k steps | SAC in range {inr:,.0f}")
    for g, conds in GROUPS.items():
        sac = level(T, SAC, conds)
        print(f"  {g}: SAC {sac:,.0f} ({100 * sac / inr:.0f}% of its in-range return)")
        for label, name in NAMES:
            m, lo, hi, per = ci([diffs(T, s, label, SAC, conds) for s in agents])
            print(f"     {name:18s} {m:+7.0f} [{lo:+6.0f}, {hi:+6.0f}]  {100 * m / sac:+5.1f}% of SAC   per agent {[round(x) for x in per]}")
            rows.append(dict(stop_at_k=T, group=g, method=name, gain=m, lo=lo, hi=hi, pct_of_sac=100 * m / sac, sac_return=sac,
                             sac_in_range=inr, per_agent=json.dumps([round(x, 1) for x in per])))
        m, lo, hi, per = ci([diffs(T, s, ADAPT, FROZEN, conds) for s in agents])
        print(f"     {'adapting - frozen':18s} {m:+7.0f} [{lo:+6.0f}, {hi:+6.0f}]                  per agent {[round(x) for x in per]}")
        rows.append(dict(stop_at_k=T, group=g, method="adapting minus frozen", gain=m, lo=lo, hi=hi, pct_of_sac=100 * m / sac, sac_return=sac,
                         sac_in_range=inr, per_agent=json.dumps([round(x, 1) for x in per])))
    for c in OOD:
        for label, name in NAMES:
            m, lo, hi, per = ci([diffs(T, s, label, SAC, [c]) for s in agents])
            cond_rows.append(dict(stop_at_k=T, **{"mass": 1.0, "gear": 1.0, **phys_of[c]}, kind=kind(phys_of[c]), method=name, sac_return=level(T, SAC, [c]),
                                  gain=m, lo=lo, hi=hi, per_agent=json.dumps([round(x) for x in per])))
    for c in phys_of:
        err_rows.append(dict(stop_at_k=T, **{"mass": 1.0, "gear": 1.0, **phys_of[c]}, kind=kind(phys_of[c]), sac_return=level(T, MON, [c]),
                             err_frozen=level(T, MON, [c], "err_frozen"), err_adapted=level(T, MON, [c], "err_adapted"),
                             disagreement=level(T, MON, [c], "dis_onestep")))

print("\n=== change of each gain with longer training (same agents, paired)")
for g, conds in GROUPS.items():
    print(f"  {g}")
    for label, name in NAMES:
        for T1, T2 in ((300, 600), (300, 1000)):
            m, lo, hi, per = ci([diffs(T2, s, label, SAC, conds) - diffs(T1, s, label, SAC, conds) for s in agents])
            print(f"     {name:18s} {T1}k -> {T2}k: {m:+7.0f} [{lo:+6.0f}, {hi:+6.0f}]   per agent {[round(x) for x in per]}")
            rows.append(dict(stop_at_k=f"{T1}->{T2}", group=g, method=name, gain=m, lo=lo, hi=hi, per_agent=json.dumps([round(x, 1) for x in per])))

print("\n=== model's one-step prediction error along SAC's own episodes (frozen | after online adaptation | ensemble disagreement)")
E = pd.DataFrame(err_rows)
for T in TS:
    e = E[E.stop_at_k == T]; base = e[e.kind == "in"].err_frozen.mean()
    line = f"  {T:>4}k: "
    for k, name in (("in", "in range"), ("under", "heavier/weaker"), ("over", "lighter/stronger")):
        s = e[e.kind == k]
        line += f"{name} {s.err_frozen.mean():.3f} | {s.err_adapted.mean():.3f} | {s.disagreement.mean():.3f}  (x{s.err_frozen.mean() / base:.1f})   "
    print(line)
print("  by body mass (frozen error):")
for T in TS:
    e = E[(E.stop_at_k == T) & (E.gear == 1.0)].sort_values("mass")
    print(f"  {T:>4}k: " + "  ".join(f"{m:g}x {v:.3f}" for m, v in zip(e.mass, e.err_frozen)))
print("  by motor strength (frozen error):")
for T in TS:
    e = E[(E.stop_at_k == T) & (E.mass == 1.0)].sort_values("gear")
    print(f"  {T:>4}k: " + "  ".join(f"{m:g}x {v:.3f}" for m, v in zip(e.gear, e.err_frozen)))

C = pd.DataFrame(cond_rows)
print("\n=== per condition: frozen planner | adapting planner, gain over SAC with 95% interval")
for T in TS:
    print(f"  stop at {T}k")
    for c in OOD:
        ph = {"mass": 1.0, "gear": 1.0, **phys_of[c]}
        s = C[(C.stop_at_k == T) & (C.mass == ph["mass"]) & (C.gear == ph["gear"])].set_index("method")
        f, ad = s.loc["frozen planner"], s.loc["adapting planner"]
        print(f"     mass {ph['mass']:>4g} motors {ph['gear']:>4g} | SAC {f.sac_return:6.0f} | {f.gain:+6.0f} [{f.lo:+6.0f}, {f.hi:+6.0f}] | {ad.gain:+6.0f} [{ad.lo:+6.0f}, {ad.hi:+6.0f}]")

print("\n=== noise within an agent: standard error of one agent's group mean (planner - SAC), averaged over agents")
for g, conds in GROUPS.items():
    print(f"  {g}: " + "   ".join(f"{name} " + "/".join(
        f"{np.mean([diffs(T, s, label, SAC, conds).std(ddof=1) / np.sqrt(10 * len(a.eval_seeds)) for s in agents]):.0f}" for T in TS) for label, name in NAMES)
          + "   (300k/600k/1M)")

if a.eval_seeds == [2026] and os.path.exists("results/summary/halfcheetah_headline.json"):
    rep = json.load(open("results/summary/halfcheetah_headline.json"))
    R = pd.DataFrame(rows)
    print("\n=== check: 300k here vs the report (same agents, same test seed; a second, independent run of the planners)")
    for g, rg in zip(GROUPS, ("out of range, all", "out of range, under-powered (mass up or gear down)", "out of range, over-powered (mass down or gear up)")):
        print(f"  {g}")
        for label, name in NAMES:
            r = R[(R.stop_at_k == 300) & (R.group == g) & (R.method == name)].iloc[0]; q = rep[rg]["methods"][label]
            print(f"     {name:18s} here {r.gain:+6.0f} [{r.lo:+6.0f}, {r.hi:+6.0f}] {json.loads(r.per_agent)}   report {q['diff']:+6.0f} [{q['lo']:+6.0f}, {q['hi']:+6.0f}] {[round(x) for x in q['per_seed']]}")

os.makedirs("results/summary", exist_ok=True)
tag = a.out + ("" if a.eval_seeds == [2026] else "_" + "_".join(map(str, a.eval_seeds)))
pd.DataFrame(rows).to_csv(f"results/summary/{tag}.csv", index=False)
C.to_csv(f"results/summary/{tag}_conditions.csv", index=False)
E.to_csv(f"results/summary/{tag}_model_error.csv", index=False)
