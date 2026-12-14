"""Evaluation harness: run a controller for whole episodes under fixed physics.

A *method* is a small dict, e.g.

    {"name": "sac"}
    {"name": "langevin", "model": "ens", "H": 4, "K": 6, "N": 4, "lam": 1.0, "beta": 0.5}
    {"name": "langevin", "model": "ens", ..., "adapt": 1.0}      # online model adaptation, prior precision 1.0
    {"name": "sac", "monitor": 1.0}                              # SAC acts; the model is adapted passively and scored

Episodes with the same ``eval_seed`` and index start from the same initial
state for every method, so comparisons between methods are paired.
"""
from __future__ import annotations

import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import models, nets, planner
from .envs import SPECS, Phys, VecEnv

_PLANNERS = {}
_MEAN = jax.jit(nets.actor_mean)
_SAMPLE = jax.jit(lambda actor, obs, key: nets.actor_sample(actor, obs, key)[0])
STRUCTURAL = ("H", "K", "N", "model", "select", "opt")
METHOD_DEFAULTS = dict(H=4, K=6, N=4, model="ens", select="best", opt="langevin")


def get_planner(spec, H, K, N, model, select, opt="langevin"):
    k = (spec.name, H, K, N, model, select, opt)
    if k not in _PLANNERS:
        _PLANNERS[k] = planner.make_planner(spec, horizon=H, n_steps=K, n_chains=N, model_kind=model, select=select, optimizer=opt)
    return _PLANNERS[k]


@jax.jit
def _rls_step(model, state, idx, obs, act, nobs, rew):
    """Update the adaptation state of episodes ``idx`` with one transition each."""
    sub = jax.tree.map(lambda a: a[idx], state)
    new, err, err_frozen = jax.vmap(models.rls_update, in_axes=(None, 0, 0, 0, 0, 0))(model, sub, obs, act, nobs, rew)
    dis = jax.vmap(lambda o, a: models.disagreement(models.forward_all(model, o, a), o.shape[-1]))(obs, act)
    state = jax.tree.map(lambda a, n: a.at[idx].set(n), state, new)
    return state, err.mean(-1), err_frozen.mean(-1), err[:, 0], err_frozen[:, 0], dis


@jax.jit
def _rls_step_all(model, state, obs, act, nobs, rew):
    """Same as ``_rls_step`` when every episode is still running (avoids the gather/scatter copy)."""
    state, err, err_frozen = jax.vmap(models.rls_update, in_axes=(None, 0, 0, 0, 0, 0))(model, state, obs, act, nobs, rew)
    dis = jax.vmap(lambda o, a: models.disagreement(models.forward_all(model, o, a), o.shape[-1]))(obs, act)
    return state, err.mean(-1), err_frozen.mean(-1), err[:, 0], err_frozen[:, 0], dis


class Agent:
    """A trained SAC agent together with the dynamics model fitted to its replay buffer."""

    def __init__(self, run_dir, env_name, model_tag="model"):
        self.spec = SPECS[env_name]
        self.run_dir = run_dir
        self.params = nets.load_tree(os.path.join(run_dir, "sac.pkl"))
        model_path = os.path.join(run_dir, f"{model_tag}.pkl")
        self.model = nets.load_tree(model_path) if os.path.exists(model_path) else None
        calib = os.path.join(run_dir, "calib_obs.npy")
        self.calib_obs = jnp.asarray(np.load(calib)) if os.path.exists(calib) else None
        self._dis_ref = {}

    def dis_ref(self, H):
        """Median disagreement of SAC's own H-step plan from in-distribution states."""
        if H not in self._dis_ref:
            plan = get_planner(self.spec, H, 0, 1, "ens", "best")
            hp = {k: jnp.float32(v) for k, v in planner.DEFAULT_HP.items()}
            _, info = plan(self.params, self.model, self.calib_obs, jax.random.PRNGKey(0), hp)
            self._dis_ref[H] = float(np.median(np.asarray(info["dis"])))
        return self._dis_ref[H]


class Controller:
    """Maps observations to actions; may carry per-episode model-adaptation state."""

    def __init__(self, agent: Agent, method: dict):
        self.agent, self.method, self.name = agent, method, method["name"]
        self.adapt = float(method.get("adapt", 0.0))        # prior precision of the online adaptation used for planning
        self.monitor = float(method.get("monitor", 0.0))    # same, but only scored, never used for control
        self.rls = None
        if self.name == "langevin":
            cfg = {**METHOD_DEFAULTS, **{k: method[k] for k in STRUCTURAL if k in method}}
            self.plan = get_planner(agent.spec, cfg["H"], cfg["K"], cfg["N"], cfg["model"], cfg["select"], cfg["opt"])
            hp = dict(planner.DEFAULT_HP)
            hp.update({k: v for k, v in method.items() if k in planner.DEFAULT_HP})
            if cfg["model"] == "ens":
                hp["dis_ref"] = agent.dis_ref(cfg["H"])
            self.hp = {k: jnp.float32(v) for k, v in hp.items()}
        elif self.name not in ("sac", "sac_sample"):
            raise ValueError(self.name)

    def reset(self, n):
        self.n = n
        lam = self.adapt or self.monitor
        if lam:
            one = models.rls_init(self.agent.model, lam)
            self.rls = jax.tree.map(lambda a: jnp.tile(a[None], (n,) + (1,) * a.ndim), one)

    def act(self, obs, idx, key):
        obs = jnp.asarray(obs, jnp.float32)
        if self.name == "sac":
            return np.asarray(_MEAN(self.agent.params["actor"], obs)), {}
        if self.name == "sac_sample":
            return np.asarray(_SAMPLE(self.agent.params["actor"], obs, key)), {}
        delta = None
        if self.adapt:
            if len(idx) == self.n:
                delta = {"W": self.rls["W"], "b": self.rls["b"]}
            else:
                j = jnp.asarray(idx)
                delta = {"W": self.rls["W"][j], "b": self.rls["b"][j]}
        a, info = self.plan(self.agent.params, self.agent.model, obs, key, self.hp, delta)
        return np.asarray(a), {k: np.asarray(v) for k, v in info.items()}

    def observe(self, idx, obs, act, nobs, rew):
        if self.rls is None:
            return {}
        f32 = lambda x: jnp.asarray(x, jnp.float32)
        if len(idx) == self.n:
            out = _rls_step_all(self.agent.model, self.rls, f32(obs), f32(act), f32(nobs), f32(rew))
        else:
            out = _rls_step(self.agent.model, self.rls, jnp.asarray(idx), f32(obs), f32(act), f32(nobs), f32(rew))
        self.rls, err, err_frozen, err1, err1_frozen, dis = out
        return dict(err_adapted=np.asarray(err), err_frozen=np.asarray(err_frozen),
                    err_adapted_single=np.asarray(err1), err_frozen_single=np.asarray(err1_frozen),
                    dis_onestep=np.asarray(dis))


def _batch_sizes(n):
    sizes = {n}
    s = 4
    while s < n:
        sizes.add(s)
        s *= 2
    return sorted(sizes)


def run_batch(env_name, phys_list, episode_index, controller: Controller, eval_seed, max_steps=None):
    """Run one episode per entry of ``phys_list`` in parallel; finished episodes drop out of the batch.

    ``episode_index[i]`` seeds episode ``i``'s initial state, so the same index gives the same
    start under every physics condition and every controller.  Returns per-episode arrays.
    """
    spec = SPECS[env_name]
    max_steps = max_steps or spec.max_steps
    n = len(phys_list)
    env = VecEnv(env_name, n)
    obs = np.zeros((n, spec.obs_dim))
    for i in range(n):
        env.set_phys(i, phys_list[i])
        obs[i] = env.reset(i, np.random.default_rng([eval_seed, episode_index[i]]))
    controller.reset(n)
    ret, length = np.zeros(n), np.zeros(n, int)
    alive = np.ones(n, bool)
    info_sum = {}
    sizes = _batch_sizes(n)
    key = jax.random.PRNGKey(eval_seed)
    policy_time = 0.0

    def accumulate(info, idx):
        for name, v in info.items():
            info_sum.setdefault(name, np.zeros(n))[idx] += v[: len(idx)]

    for _ in range(max_steps):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        size = next(s for s in sizes if s >= len(idx))
        padded = np.concatenate([idx, np.full(size - len(idx), idx[0])])   # pad to a compiled batch size
        key, k = jax.random.split(key)
        t0 = time.perf_counter()
        act, info = controller.act(obs[padded], padded, k)
        policy_time += time.perf_counter() - t0
        accumulate(info, idx)
        nobs, rew, term, _ = env.step(act[: len(idx)], idx)
        pad = lambda x: np.concatenate([x, np.repeat(x[:1], size - len(idx), axis=0)])
        accumulate(controller.observe(padded, obs[padded], act, pad(nobs), pad(rew)), idx)
        obs[idx] = nobs
        ret[idx] += rew
        length[idx] += 1
        alive[idx[term]] = False
    return dict(returns=ret, lengths=length, policy_seconds=policy_time,
                info={k: v / np.maximum(length, 1) for k, v in info_sum.items()})


def run_condition(env_name, phys: Phys, controller: Controller, n_episodes, eval_seed, max_steps=None):
    """``n_episodes`` episodes under one physics condition."""
    out = run_batch(env_name, [phys] * n_episodes, list(range(n_episodes)), controller, eval_seed, max_steps)
    return dict(returns=out["returns"].tolist(), lengths=out["lengths"].tolist(), policy_seconds=out["policy_seconds"],
                info={k: v.tolist() for k, v in out["info"].items()})


def time_controller(controller: Controller, obs, repeats=20):
    """Wall-clock seconds per call for a fixed batch (after compilation)."""
    key = jax.random.PRNGKey(0)
    idx = np.arange(len(obs))
    controller.reset(len(obs))
    controller.act(obs, idx, key)
    t0 = time.perf_counter()
    for i in range(repeats):
        controller.act(obs, idx, jax.random.fold_in(key, i))
    return (time.perf_counter() - t0) / repeats
