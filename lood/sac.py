"""Soft Actor-Critic with domain randomisation.

Standard SAC (twin critics, target networks, automatic temperature) written in
JAX.  The only departures from the usual single-environment loop are that
several environments are stepped in parallel, each with physics freshly drawn
from the training range at every reset, and that the replay buffer is saved at
the end because the dynamics models are trained on it.
"""
from __future__ import annotations

import csv
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import nets
from .envs import SPECS, Phys, VecEnv


def make_sac(obs_dim, act_dim, width=128, lr=3e-4, gamma=0.99, tau=0.005):
    opt = optax.adam(lr)
    target_entropy = -float(act_dim)

    def init(key):
        ka, kq = jax.random.split(key)
        actor = nets.init_mlp(ka, [obs_dim, width, width, 2 * act_dim])
        q = nets.init_critics(kq, obs_dim, act_dim, width)
        params = {"actor": actor, "q": q, "q_target": q, "log_alpha": jnp.zeros(())}
        opt_state = {"actor": opt.init(actor), "q": opt.init(q), "log_alpha": opt.init(params["log_alpha"])}
        return params, opt_state

    def update(carry, inp):
        params, opt_state = carry
        (obs, act, rew, nobs, done), key = inp
        k1, k2 = jax.random.split(key)
        alpha = jnp.exp(params["log_alpha"])

        # critics
        nact, nlogp = nets.actor_sample(params["actor"], nobs, k1)
        target = rew + gamma * (1.0 - done) * (nets.q_values(params["q_target"], nobs, nact).min(0) - alpha * nlogp)

        def q_loss(q):
            return jnp.mean((nets.q_values(q, obs, act) - target[None]) ** 2)

        ql, gq = jax.value_and_grad(q_loss)(params["q"])
        uq, sq = opt.update(gq, opt_state["q"])
        q = optax.apply_updates(params["q"], uq)

        # actor
        def pi_loss(actor):
            a, logp = nets.actor_sample(actor, obs, k2)
            return jnp.mean(alpha * logp - nets.q_values(q, obs, a).min(0)), logp

        (_, logp), ga = jax.value_and_grad(pi_loss, has_aux=True)(params["actor"])
        ua, sa = opt.update(ga, opt_state["actor"])
        actor = optax.apply_updates(params["actor"], ua)

        # temperature
        gl = jax.grad(lambda la: -la * jnp.mean(logp + target_entropy))(params["log_alpha"])
        ul, sl = opt.update(gl, opt_state["log_alpha"])
        log_alpha = params["log_alpha"] + ul

        q_target = jax.tree.map(lambda t, s: (1.0 - tau) * t + tau * s, params["q_target"], q)
        new = {"actor": actor, "q": q, "q_target": q_target, "log_alpha": log_alpha}
        return (new, {"actor": sa, "q": sq, "log_alpha": sl}), ql

    @jax.jit
    def update_many(params, opt_state, batches, key):
        n = batches[0].shape[0]
        (params, opt_state), ql = jax.lax.scan(update, (params, opt_state), (batches, jax.random.split(key, n)))
        return params, opt_state, ql.mean()

    sample = jax.jit(lambda actor, obs, key: nets.actor_sample(actor, obs, key)[0])
    mean = jax.jit(nets.actor_mean)
    return init, update_many, sample, mean


class Replay:
    def __init__(self, capacity, obs_dim, act_dim):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros((capacity,), np.float32)
        self.nobs = np.zeros((capacity, obs_dim), np.float32)
        self.done = np.zeros((capacity,), np.float32)
        self.phys = np.zeros((capacity, 2), np.float32)   # (mass, gear) the transition was generated under
        self.capacity, self.size, self.ptr = capacity, 0, 0

    def add(self, obs, act, rew, nobs, done, phys):
        k = len(obs)
        idx = (self.ptr + np.arange(k)) % self.capacity
        self.obs[idx], self.act[idx], self.rew[idx] = obs, act, rew
        self.nobs[idx], self.done[idx], self.phys[idx] = nobs, done, phys
        self.ptr = (self.ptr + k) % self.capacity
        self.size = min(self.size + k, self.capacity)

    def sample(self, rng, n_batches, batch):
        idx = rng.integers(0, self.size, (n_batches, batch))
        return self.obs[idx], self.act[idx], self.rew[idx], self.nobs[idx], self.done[idx]

    def save(self, path):
        s = self.size
        np.savez(path, obs=self.obs[:s], act=self.act[:s], rew=self.rew[:s], nobs=self.nobs[:s],
                 done=self.done[:s], phys=self.phys[:s])


def rollout_mean_policy(env: VecEnv, mean_fn, actor, phys_list, rng):
    """One deterministic-policy episode per entry of ``phys_list``; returns the returns."""
    n = len(phys_list)
    obs = np.zeros((n, env.spec.obs_dim), np.float32)
    for i, p in enumerate(phys_list):
        env.set_phys(i, p)
        obs[i] = env.reset(i, rng)
    ret, alive = np.zeros(n), np.ones(n, bool)
    for _ in range(env.spec.max_steps):
        act = np.asarray(mean_fn(actor, jnp.asarray(obs)))
        idx = np.flatnonzero(alive)
        o, r, term, _ = env.step(act[idx], idx)
        obs[idx] = o
        ret[idx] += r
        alive[idx[term]] = False
        if not alive.any():
            break
    return ret


def train(env_name, seed, out_dir, total_steps=1_000_000, num_envs=8, utd=0.5, batch=256, width=128,
          start_steps=10_000, dr_mass=(0.8, 1.2), dr_gear=(0.8, 1.2), eval_every=50_000, capacity=None, log=print):
    os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
    spec = SPECS[env_name]
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    init, update_many, sample, mean = make_sac(spec.obs_dim, spec.act_dim, width=width)
    key, k = jax.random.split(key)
    params, opt_state = init(k)

    def draw_phys():
        return Phys(mass=float(rng.uniform(*dr_mass)), gear=float(rng.uniform(*dr_gear)))

    env = VecEnv(env_name, num_envs, seed=seed)
    corners = [Phys(mass=m, gear=g) for m in dr_mass for g in dr_gear]
    eval_phys = [Phys()] * 2 + corners * 2          # two episodes at nominal and at each corner of the range
    eval_env = VecEnv(env_name, len(eval_phys), seed=seed + 10_000)
    eval_rng = np.random.default_rng(seed + 10_000)

    buf = Replay(capacity or total_steps, spec.obs_dim, spec.act_dim)
    obs = np.zeros((num_envs, spec.obs_dim), np.float32)
    phys = np.zeros((num_envs, 2), np.float32)
    for i in range(num_envs):
        p = draw_phys()
        env.set_phys(i, p)
        obs[i], phys[i] = env.reset(i), (p.mass, p.gear)
    ep_ret, recent = np.zeros(num_envs), []
    n_updates = max(1, int(round(num_envs * utd)))
    config = dict(env=env_name, seed=seed, total_steps=total_steps, num_envs=num_envs, utd=utd, batch=batch,
                  width=width, start_steps=start_steps, dr_mass=list(dr_mass), dr_gear=list(dr_gear),
                  gamma=0.99, tau=0.005, lr=3e-4)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    log_f = open(os.path.join(out_dir, "train_log.csv"), "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["step", "minutes", "updates", "train_return", "eval_nominal", "eval_corner_mean", "eval_corner_min",
                     "alpha", "q_loss"])

    t0, step, updates, q_loss, next_eval = time.time(), 0, 0, float("nan"), eval_every
    while step < total_steps:
        if step < start_steps:
            act = rng.uniform(-1.0, 1.0, (num_envs, spec.act_dim)).astype(np.float32)
        else:
            key, k = jax.random.split(key)
            act = np.asarray(sample(params["actor"], jnp.asarray(obs), k))
        nobs, rew, term, _ = env.step(act)
        buf.add(obs, act, rew, nobs, term.astype(np.float32), phys)   # time-limit truncation is not a terminal
        ep_ret += rew
        obs = nobs.astype(np.float32)
        for i in np.flatnonzero(term | (env.t >= spec.max_steps)):
            recent.append(ep_ret[i])
            ep_ret[i] = 0.0
            p = draw_phys()
            env.set_phys(i, p)
            obs[i], phys[i] = env.reset(i), (p.mass, p.gear)
        step += num_envs
        if step >= start_steps:
            key, k = jax.random.split(key)
            params, opt_state, ql = update_many(params, opt_state, buf.sample(rng, n_updates, batch), k)
            updates += n_updates
            q_loss = ql
        if step >= next_eval or step >= total_steps:
            next_eval += eval_every
            ev = rollout_mean_policy(eval_env, mean, params["actor"], eval_phys, eval_rng)
            row = [step, round((time.time() - t0) / 60, 2), updates, round(float(np.mean(recent[-20:])) if recent else 0.0, 1),
                   round(float(ev[:2].mean()), 1), round(float(ev[2:].mean()), 1), round(float(ev[2:].min()), 1),
                   round(float(np.exp(params["log_alpha"])), 4), round(float(q_loss), 3)]
            writer.writerow(row)
            log_f.flush()
            log(f"[{env_name} s{seed}] step {step:>8,} {row[1]:6.1f}min train {row[3]:7.1f} | eval nominal {row[4]:7.1f} "
                f"corners mean {row[5]:7.1f} min {row[6]:7.1f} | alpha {row[7]:.3f} qloss {row[8]:.2f}")
            nets.save_tree(os.path.join(out_dir, "checkpoints", f"sac_{step:08d}.pkl"), params)
    log_f.close()
    nets.save_tree(os.path.join(out_dir, "sac.pkl"), params)
    nets.save_tree(os.path.join(out_dir, "opt_state.pkl"), opt_state)
    buf.save(os.path.join(out_dir, "replay.npz"))
    return params
