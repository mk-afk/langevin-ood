"""Load evaluation results and compute the statistics reported in the write-up."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

PHYS_DEFAULTS = dict(mass=1.0, gear=1.0, friction=1.0, slope=0.0, damping=1.0, integrator="default", dt_mult=1.0)


def load(pattern: str) -> pd.DataFrame:
    """One row per (agent seed, condition, method); episode-level values stay as arrays."""
    rows = []
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            r = json.loads(line)
            row = dict(env=r["env"], seed=r["seed"], exp=r["exp"], label=r.get("label", ""), method=json.dumps(r["method"], sort_keys=True),
                       returns=np.asarray(r["returns"], float), lengths=np.asarray(r["lengths"], float),
                       policy_seconds=r["policy_seconds"], wall_seconds=r.get("wall_seconds", np.nan))
            row.update({**PHYS_DEFAULTS, **r["phys"]})
            row["cond"] = json.dumps(r["phys"], sort_keys=True)
            for k, v in r.get("info", {}).items():
                row["info_" + k] = np.asarray(v, float)
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["mean_return"] = df["returns"].map(np.mean)
        df["mean_length"] = df["lengths"].map(np.mean)
    return df


def hierarchical_ci(per_seed: list[np.ndarray], n_boot=5000, level=0.95, rng=None):
    """Mean over seeds of per-seed means, with a two-level bootstrap interval.

    Each bootstrap replicate resamples the agents (seeds) with replacement and then the
    episodes within each resampled agent, so the interval reflects both between-agent and
    between-episode variability.  With three agents it is necessarily coarse.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    per_seed = [np.asarray(x, float) for x in per_seed]
    point = float(np.mean([x.mean() for x in per_seed]))
    s = len(per_seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, s, s)
        boots[b] = np.mean([per_seed[i][rng.integers(0, len(per_seed[i]), len(per_seed[i]))].mean() for i in pick])
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return point, float(lo), float(hi)


def summarise(df: pd.DataFrame, by=("label", "cond"), value="returns") -> pd.DataFrame:
    """Per group: mean over agents with a hierarchical-bootstrap 95% interval, plus the per-agent means."""
    out = []
    for keys, g in df.groupby(list(by), sort=False):
        g = g.sort_values("seed")
        mean, lo, hi = hierarchical_ci(list(g[value]))
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        row.update(mean=mean, lo=lo, hi=hi, n_seeds=len(g), per_seed=[float(np.mean(x)) for x in g[value]])
        for c in PHYS_DEFAULTS:
            row[c] = g[c].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


def paired_difference(df: pd.DataFrame, label: str, baseline: str = "SAC", value="returns") -> pd.DataFrame:
    """Per condition: mean of (method - baseline) over paired episodes, with a hierarchical-bootstrap interval."""
    out = []
    a, b = df[df.label == label], df[df.label == baseline]
    for cond, ga in a.groupby("cond", sort=False):
        gb = b[b.cond == cond].set_index("seed")
        diffs = [row[value] - gb.loc[row.seed, value] for _, row in ga.sort_values("seed").iterrows() if row.seed in gb.index]
        if not diffs:
            continue
        mean, lo, hi = hierarchical_ci(diffs)
        row = dict(label=label, cond=cond, mean=mean, lo=lo, hi=hi, per_seed=[float(d.mean()) for d in diffs])
        for c in PHYS_DEFAULTS:
            row[c] = ga[c].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


def comparison_table(df: pd.DataFrame, baseline: str = "SAC", value="returns") -> pd.DataFrame:
    """Per (method, condition): mean with interval, and the paired difference to ``baseline`` with interval."""
    summ = summarise(df, value=value)
    rows = []
    for label in dict.fromkeys(df.label):
        if label == baseline:
            continue
        d = paired_difference(df, label, baseline, value)
        if not len(d):
            continue
        rows.append(d.rename(columns=dict(mean="diff", lo="diff_lo", hi="diff_hi", per_seed="diff_per_seed"))
                    [["label", "cond", "diff", "diff_lo", "diff_hi", "diff_per_seed"]])
    out = summ.merge(pd.concat(rows), on=["label", "cond"], how="left") if rows else summ
    return out


def axis_of(row) -> str:
    """Which single physics knob a condition changes ('nominal' if none, 'multi' if several)."""
    changed = [k for k, v in PHYS_DEFAULTS.items() if row[k] != v]
    return "nominal" if not changed else changed[0] if len(changed) == 1 else "multi"
