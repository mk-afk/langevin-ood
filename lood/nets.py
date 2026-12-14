"""Small pure-JAX networks shared by SAC, the dynamics models and the planner."""
from __future__ import annotations

import pickle

import jax
import jax.numpy as jnp
import numpy as np

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))


def init_mlp(key, sizes):
    """Fully connected net with PyTorch-style U(-1/sqrt(fan_in), 1/sqrt(fan_in)) weights."""
    params = []
    for k, m, n in zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:]):
        lim = 1.0 / np.sqrt(m)
        params.append({"W": jax.random.uniform(k, (m, n), minval=-lim, maxval=lim), "b": jnp.zeros((n,))})
    return params


def mlp(params, x, act=jax.nn.relu):
    for layer in params[:-1]:
        x = act(x @ layer["W"] + layer["b"])
    return x @ params[-1]["W"] + params[-1]["b"]


# -- SAC actor: tanh-squashed diagonal Gaussian ---------------------------
def actor_dist(actor, obs):
    """Mean and log-std of the pre-tanh Gaussian."""
    mean, raw = jnp.split(mlp(actor, obs), 2, axis=-1)
    log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (jnp.tanh(raw) + 1.0)
    return mean, log_std


def actor_sample(actor, obs, key):
    mean, log_std = actor_dist(actor, obs)
    eps = jax.random.normal(key, mean.shape)
    u = mean + jnp.exp(log_std) * eps
    logp = jnp.sum(-0.5 * eps**2 - log_std - _HALF_LOG_2PI, -1)
    logp = logp - jnp.sum(2.0 * (jnp.log(2.0) - u - jax.nn.softplus(-2.0 * u)), -1)  # tanh change of variables
    return jnp.tanh(u), logp


def actor_mean(actor, obs):
    return jnp.tanh(actor_dist(actor, obs)[0])


# -- SAC critics: two Q-networks stored as one stacked pytree ----------------
def init_critics(key, obs_dim, act_dim, width, n=2):
    return jax.vmap(lambda k: init_mlp(k, [obs_dim + act_dim, width, width, 1]))(jax.random.split(key, n))


def q_values(q, obs, act):
    """All critics' values, shape [n_critics, ...]."""
    x = jnp.concatenate([obs, act], -1)
    return jax.vmap(lambda p: mlp(p, x)[..., 0])(q)


# -- checkpoints ---------------------------------------------------------------
def save_tree(path, tree):
    with open(path, "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, tree), f)


def load_tree(path):
    with open(path, "rb") as f:
        return jax.tree.map(jnp.asarray, pickle.load(f))
