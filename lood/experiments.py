"""Experiment definitions: which physics conditions and which controllers each experiment runs.

Every experiment is a list of jobs ``{"phys": {...}, "method": {...}, "label": str}``;
``scripts/run_jobs.py`` runs each job for every trained agent.

The planner settings used by the out-of-distribution experiments live in
``configs/<env>.json``.  They were chosen with the "tune*" experiments, which only
ever use physics inside the training range, and were frozen before any
out-of-distribution evaluation of a planner was run.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_RANGE = (0.9, 1.1)   # SAC's domain-randomisation range for both the mass and the gear scale

# In-distribution test conditions: nominal physics and the four corners of the training range.
ID_CONDITIONS = [dict()] + [dict(mass=m, gear=g) for m in TRAIN_RANGE for g in TRAIN_RANGE]

DENSE = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
SAC = ("SAC", dict(name="sac"))


def config(env: str) -> dict:
    """Frozen planner settings for ``env`` (falls back to untuned defaults)."""
    cfg = dict(planner=dict(H=4, K=6, N=4, eta=0.1, beta=0.5, tau_scale=10.0), penalty=1.0, adapt=1.0,
               sweeps=dict(mass=[0.5, 0.7, 0.8, 1.2, 1.5, 2.0], gear=[0.5, 0.7, 0.8, 1.2, 1.5, 2.0]),
               probes=[dict(), dict(mass=1.5), dict(gear=1.5)])
    path = os.path.join(ROOT, "configs", f"{env}.json")
    if os.path.exists(path):
        cfg.update(json.load(open(path)))
    return cfg


def langevin(cfg, model="ens", lam=0.0, **over):
    return dict(name="langevin", model=model, lam=lam, **{**cfg["planner"], **over})


def main_methods(cfg):
    return [SAC,
            ("Langevin-Det", langevin(cfg, "det")),
            ("Langevin-Ens", langevin(cfg, "ens")),
            ("Langevin-Ens+Pen", langevin(cfg, "ens", cfg["penalty"]))]


def _jobs(conditions, methods):
    return [dict(phys=c, method=m, label=l) for c in conditions for l, m in methods]


def sweep_conditions(cfg, axes=("mass", "gear")):
    return [dict()] + [{ax: v} for ax in axes for v in cfg["sweeps"][ax]]


def build(exp: str, env: str):
    cfg = config(env)
    P = cfg["planner"]

    # ---- where does SAC alone break?  (cheap: no planning) -------------------------------
    if exp == "sac_dense":
        conds = ([dict()] + [dict(mass=v) for v in DENSE if v != 1.0] + [dict(gear=v) for v in DENSE if v != 1.0] +
                 [dict(friction=v) for v in [0.1, 0.2, 0.3, 0.5, 0.7, 1.5, 2.0, 3.0]] +
                 [dict(slope=v) for v in [-20, -15, -10, -5, 5, 10, 15, 20]] +
                 [dict(damping=v) for v in [0.0, 0.5, 2.0, 4.0, 8.0]] +
                 [dict(mass=m, gear=g) for m in TRAIN_RANGE for g in TRAIN_RANGE])
        return _jobs(conds, [SAC])

    # ---- in-distribution tuning (never touches out-of-range physics) ----------------------
    if exp == "tune1":     # guidance strength: temperature x step size, plain gradient refinement
        grid = [(1, 0.01), (1, 0.03), (3, 0.03), (3, 0.1), (10, 0.1), (10, 0.3), (30, 0.3), (100, 0.3)]
        methods = [SAC] + [(f"ens ts={ts} eta={eta}", dict(name="langevin", model="ens", H=4, K=6, N=1, beta=0.0, tau_scale=ts, eta=eta))
                           for ts, eta in grid]
        methods += [(f"det ts={ts} eta={eta}", dict(name="langevin", model="det", H=4, K=6, N=1, beta=0.0, tau_scale=ts, eta=eta))
                    for ts, eta in [(3, 0.1), (30, 0.3)]]
        return _jobs(ID_CONDITIONS, methods)
    if exp == "tune2":     # structure around the tune1 choice: horizon, steps, penalty, then noise with several chains
        base = dict(name="langevin", model="ens", H=4, K=6, N=1, beta=0.0, tau_scale=P["tau_scale"], eta=P["eta"])
        var = [("base (N=1, no noise)", {}), ("det", dict(model="det")), ("H=2", dict(H=2)), ("H=8", dict(H=8)),
               ("K=2", dict(K=2)), ("K=12", dict(K=12)), ("K=24", dict(K=24)),
               ("lam=0.3", dict(lam=0.3)), ("lam=1", dict(lam=1.0)), ("lam=3", dict(lam=3.0)),
               ("N=4 beta=0.25", dict(N=4, beta=0.25)), ("N=4 beta=0.5", dict(N=4, beta=0.5)), ("N=4 beta=1", dict(N=4, beta=1.0)),
               ("N=1 beta=0.25 (sample)", dict(N=1, beta=0.25))]
        return _jobs(ID_CONDITIONS, [SAC] + [(l, {**base, **o}) for l, o in var])

    if exp == "tune_adapt":   # prior precision of the online model adaptation, scored by one-step prediction error
        return _jobs(ID_CONDITIONS, [(f"monitor precision={v:g}", dict(name="sac", monitor=v)) for v in (0.01, 0.1, 1.0, 10.0, 100.0)])

    # ---- the proposal's experiments -------------------------------------------------------
    if exp == "main":      # SAC vs the three planners as mass / gear leave the training range
        return _jobs(sweep_conditions(cfg), main_methods(cfg))
    if exp == "cem_tune":     # zero-order baseline: its initial sampling std, chosen like the Langevin settings (agent 0, in range, tuning seed)
        return _jobs(ID_CONDITIONS, [SAC] + [(f"CEM std={v:g}", langevin(cfg, "ens", cfg["penalty"], opt="cem", N=16, K=4, cem_std=v)) for v in (0.25, 0.5, 1.0)])
    if exp == "cem":          # the cross-entropy method on the same objective and model, at about the planner's compute
        return _jobs(sweep_conditions(cfg), [("CEM-Ens+Pen", langevin(cfg, "ens", cfg["penalty"], opt="cem", N=16, K=4, cem_std=cfg.get("cem_std", 0.5)))])
    if exp == "critic_confirm":   # replication on fresh episodes (eval seed 2027) of the in-range critic-only comparison
        conds = [dict()] + [{ax: v} for ax in ("mass", "gear") for v in TRAIN_RANGE]
        return _jobs(conds, [SAC, ("Langevin-Critic", langevin(cfg, "critic", 0.0, H=1)), ("Langevin-Ens+Pen", langevin(cfg, "ens", cfg["penalty"]))])
    if exp == "critic":    # control: the same Langevin refinement against SAC's critic alone, with no dynamics model, to
        return _jobs(sweep_conditions(cfg), [("Langevin-Critic", langevin(cfg, "critic", 0.0, H=1))])   # test whether the model's look-ahead matters
    if exp == "floor":     # control: the planner code path with zero Langevin steps executes SAC's own action, so its
        return _jobs(sweep_conditions(cfg), [("SAC via planner (K=0)", langevin(cfg, "ens", cfg["penalty"], K=0))])   # "difference" to SAC is the noise floor of the paired comparison
    if exp == "floor_shifts":   # the same control on the other-shift conditions
        return _jobs(cfg["shift_conditions"], [("SAC via planner (K=0)", langevin(cfg, "ens", cfg["penalty"], K=0))])
    if exp == "hparams":   # Langevin step size, number of steps, noise level
        base = langevin(cfg, "ens", cfg["penalty"])
        methods = [SAC, ("default", base)]
        methods += [(f"eta x{f:g}", {**base, "eta": P["eta"] * f}) for f in (0.3, 3.0, 10.0)]
        methods += [(f"K={k}", {**base, "K": k}) for k in (0, 2, 12) if k != P["K"]]
        methods += [(f"beta={b:g}", {**base, "beta": b}) for b in (0.0, 1.0, 2.0) if b != P["beta"]]
        methods += [(f"tau x{f:g}", {**base, "tau_scale": P["tau_scale"] * f}) for f in (0.1,)]
        return _jobs(cfg["probes"], methods)
    if exp == "noise":     # secondary experiment: disagreement-controlled noise.  The fixed-noise planner and SAC
        base = langevin(cfg, "ens", cfg["penalty"])          # for the same conditions and episodes come from "main".
        methods = [("noise up with disagreement", {**base, "noise_mode": 1.0}),
                   ("noise down with disagreement", {**base, "noise_mode": -1.0})]
        return _jobs(cfg.get("noise_conditions", sweep_conditions(cfg)), methods)
    if exp == "shifts":    # grader feedback: terrain, physics model, time integrator
        conds = cfg["shift_conditions"]
        return _jobs(conds, main_methods(cfg))

    if exp == "confirm_damping":   # replication, on fresh episodes, of the one condition where the penalty looked protective
        floor = ("SAC via planner (K=0)", langevin(cfg, "ens", cfg["penalty"], K=0))
        return _jobs([dict(damping=0.5)], main_methods(cfg) + [floor])

    # ---- beyond the proposal: adapt the model online, then plan ---------------------------
    if exp == "monitor":   # model error / disagreement along SAC's own trajectories, with and without adaptation
        return _jobs(sweep_conditions(cfg) + cfg.get("shift_conditions", []), [("SAC (monitor)", dict(name="sac", monitor=cfg["adapt"]))])
    if exp == "adapt":
        methods = [("Langevin-Ens+Adapt", langevin(cfg, "ens", adapt=cfg["adapt"]))]
        return _jobs(sweep_conditions(cfg), methods)

    # ---- exploratory, outside the proposal and the report: does a longer planning horizon let the adapted model
    # count for more than the critic?  Under-powered conditions only; SAC and the H=4 planners come from "main"/"adapt".
    if exp in ("horizon", "horizon_frozen", "horizon16", "steps12"):
        under = ([dict(mass=v) for v in cfg["sweeps"]["mass"] if v > TRAIN_RANGE[1]] +
                 [dict(gear=v) for v in cfg["sweeps"]["gear"] if v < TRAIN_RANGE[0]])
        methods = {"horizon": [("Adapt H=8", langevin(cfg, "ens", adapt=cfg["adapt"], H=8))],
                   "horizon_frozen": [("Frozen H=8", langevin(cfg, "ens", H=8))],
                   "horizon16": [("Adapt H=16", langevin(cfg, "ens", adapt=cfg["adapt"], H=16))],
                   "steps12": [("Adapt K=12", langevin(cfg, "ens", adapt=cfg["adapt"], K=12))]}[exp]
        return _jobs(under, methods)

    # ---- exploratory, outside the proposal and the report: does the in-range gain survive longer SAC training? ----
    # One experiment name per stopping time ("longrun300", "longrun600", "longrun1000") so each resumes separately;
    # scripts/longrun_lane.sh builds the agent for each stopping time and calls run_jobs.py with --runs-root.
    if exp.startswith("longrun"):
        conds = [dict()] + [{ax: v} for ax in ("mass", "gear") for v in TRAIN_RANGE]      # the report's in-range group
        methods = [SAC,
                   ("SAC via planner (K=0)", langevin(cfg, "ens", cfg["penalty"], K=0)),
                   ("Langevin-Ens+Pen", langevin(cfg, "ens", cfg["penalty"])),
                   ("Ens+Pen K=12", langevin(cfg, "ens", cfg["penalty"], K=12))]
        return _jobs(conds, methods)

    # ---- exploratory, outside the proposal and the report: does the out-of-range picture change with longer training?
    # Same agents as "longrun" (one name per stopping time: "longood300", "longood600", "longood1000"), all twelve
    # out-of-range conditions of the report, with the frozen planner, the adapting planner and the zero-step control.
    # "SAC (monitor)" scores the model's one-step prediction error along SAC's own episodes, in and out of range.
    if exp.startswith("longood"):
        ood = [c for c in sweep_conditions(cfg) if c and not TRAIN_RANGE[0] - 1e-9 <= next(iter(c.values())) <= TRAIN_RANGE[1] + 1e-9]
        methods = [SAC,
                   ("SAC via planner (K=0)", langevin(cfg, "ens", cfg["penalty"], K=0)),
                   ("Langevin-Ens+Pen", langevin(cfg, "ens", cfg["penalty"])),
                   ("Langevin-Ens+Adapt", langevin(cfg, "ens", adapt=cfg["adapt"]))]
        return _jobs(ood, methods) + _jobs(sweep_conditions(cfg), [("SAC (monitor)", dict(name="sac", monitor=cfg["adapt"]))])
    raise ValueError(exp)
