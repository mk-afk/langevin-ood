"""Learned dynamics models: one deterministic network, or an ensemble of them.

Each network maps a normalised (observation, action) to a normalised
(change in observation, reward).  The ensemble is ``n_members`` such networks
with different initialisations and minibatch streams.  The "deterministic
model" used by the planner is member 0 on its own, so the ensemble is exactly
that network plus ``n_members - 1`` more: any difference between the two
planners comes from having several models, not from a differently trained one.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import nets

ACT = jax.nn.silu


def _member(p, x, delta):
    """One member's normalised prediction; ``delta`` is an additive correction to its output layer."""
    for layer in p[:-1]:
        x = ACT(x @ layer["W"] + layer["b"])
    w, b = p[-1]["W"], p[-1]["b"]
    if delta is not None:
        w, b = w + delta["W"], b + delta["b"]
    return x @ w + b


def forward_all(model, obs, act, delta=None):
    """Normalised predictions of every member, shape [n_members, ..., obs_dim + 1].

    ``delta`` (optional) holds per-member output-layer corrections ``{"W": [E, h, out], "b": [E, out]}``
    produced by online adaptation (see ``rls_update``).
    """
    x = (jnp.concatenate([obs, act], -1) - model["in_mean"]) / model["in_std"]
    if delta is None:
        return jax.vmap(lambda p: _member(p, x, None))(model["nets"])
    return jax.vmap(lambda p, d: _member(p, x, d))(model["nets"], delta)


def forward_one(model, obs, act, delta=None, member=0):
    x = (jnp.concatenate([obs, act], -1) - model["in_mean"]) / model["in_std"]
    pick = lambda tree: jax.tree.map(lambda a: a[member], tree)
    return _member(pick(model["nets"]), x, None if delta is None else pick(delta))


# -- online adaptation: recursive least squares on each member's output layer ------------------
#
# The hidden layers are frozen.  For each member the output layer is treated as Bayesian linear
# regression on the last hidden features, with a Gaussian prior centred on the trained weights
# (precision ``lam``).  Every observed transition updates the posterior mean in closed form, so a
# controller can re-identify the dynamics it is actually facing within an episode.
def rls_init(model, lam):
    w = model["nets"][-1]["W"]                       # [E, h, out]
    e, h, out = w.shape
    return dict(P=jnp.tile(jnp.eye(h + 1) / lam, (e, 1, 1)),
                W=jnp.zeros((e, h, out)), b=jnp.zeros((e, out)))


def rls_update(model, state, obs, act, nobs, rew):
    """Fold one transition into ``state``; also return each member's error *before* the update."""
    d = obs.shape[-1]
    x = (jnp.concatenate([obs, act], -1) - model["in_mean"]) / model["in_std"]
    y = (jnp.concatenate([nobs - obs, rew[None]], -1) - model["out_mean"]) / model["out_std"]

    def one(p, P, dW, db):
        h = x
        for layer in p[:-1]:
            h = ACT(h @ layer["W"] + layer["b"])
        psi = jnp.concatenate([h, jnp.ones(1)])
        base = h @ p[-1]["W"] + p[-1]["b"]
        err = y - (base + h @ dW + db)
        Ppsi = P @ psi
        k = Ppsi / (1.0 + psi @ Ppsi)
        upd = jnp.outer(k, err)
        P = P - jnp.outer(k, Ppsi)
        return 0.5 * (P + P.T), dW + upd[:-1], db + upd[-1], err, y - base

    P, W, b, err, err_frozen = jax.vmap(one)(model["nets"], state["P"], state["W"], state["b"])
    rms = lambda e: jnp.sqrt(jnp.mean(e[..., :d] ** 2, axis=-1))       # per member, over state dims
    return dict(P=P, W=W, b=b), rms(err), rms(err_frozen)


def unnormalise(model, obs, y):
    """Normalised prediction -> (next observation, reward)."""
    d = obs.shape[-1]
    nobs = obs + y[..., :d] * model["out_std"][:d] + model["out_mean"][:d]
    rew = y[..., d] * model["out_std"][d] + model["out_mean"][d]
    return nobs, rew


def disagreement(y_all, obs_dim):
    """RMS over state dimensions of the across-member std of the normalised state change."""
    return jnp.sqrt(jnp.mean(jnp.var(y_all[..., :obs_dim], axis=0), axis=-1) + 1e-12)


def train_ensemble(data, n_members=5, width=128, depth=3, epochs=15, batch=512, lr=1e-3, weight_decay=1e-5,
                   holdout=0.05, seed=0, log=print):
    rng = np.random.default_rng(seed)
    X = np.concatenate([data["obs"], data["act"]], 1).astype(np.float32)
    Y = np.concatenate([data["nobs"] - data["obs"], data["rew"][:, None]], 1).astype(np.float32)
    n, obs_dim = len(X), data["obs"].shape[1]
    perm = rng.permutation(n)
    n_val = int(holdout * n)
    val, tr = perm[:n_val], perm[n_val:]
    stats = dict(in_mean=X[tr].mean(0), in_std=X[tr].std(0) + 1e-6, out_mean=Y[tr].mean(0), out_std=Y[tr].std(0) + 1e-6)
    Xn = jnp.asarray((X - stats["in_mean"]) / stats["in_std"])
    Yn = jnp.asarray((Y - stats["out_mean"]) / stats["out_std"])
    tr_j, val_j = jnp.asarray(tr), jnp.asarray(val)

    steps_per_epoch = len(tr) // batch
    total = steps_per_epoch * epochs
    opt = optax.adamw(optax.cosine_decay_schedule(lr, total, alpha=0.05), weight_decay=weight_decay)
    key = jax.random.PRNGKey(seed)
    key, k = jax.random.split(key)
    sizes = [X.shape[1]] + [width] * depth + [Y.shape[1]]
    params = jax.vmap(lambda kk: nets.init_mlp(kk, sizes))(jax.random.split(k, n_members))
    opt_state = opt.init(params)

    def loss_fn(params, xb, yb):   # xb [E, B, in]
        pred = jax.vmap(lambda p, x: nets.mlp(p, x, ACT))(params, xb)
        return jnp.mean((pred - yb) ** 2) * n_members   # sum of per-member means

    @jax.jit
    def run_epoch(params, opt_state, key):
        def step(carry, k):
            params, opt_state = carry
            idx = tr_j[jax.random.randint(k, (n_members, batch), 0, tr_j.shape[0])]
            l, g = jax.value_and_grad(loss_fn)(params, Xn[idx], Yn[idx])
            u, opt_state = opt.update(g, opt_state, params)
            return (optax.apply_updates(params, u), opt_state), l / n_members
        (params, opt_state), ls = jax.lax.scan(step, (params, opt_state), jax.random.split(key, steps_per_epoch))
        return params, opt_state, ls.mean()

    @jax.jit
    def validate(params):
        pred = jax.vmap(lambda p: nets.mlp(p, Xn[val_j], ACT))(params)          # [E, n_val, out]
        mse_member = jnp.mean((pred - Yn[val_j][None]) ** 2, axis=(1, 2))
        mse_dim_ens = jnp.mean((pred.mean(0) - Yn[val_j]) ** 2, axis=0)
        mse_dim_m0 = jnp.mean((pred[0] - Yn[val_j]) ** 2, axis=0)
        return mse_member, mse_dim_ens, mse_dim_m0, disagreement(pred, obs_dim)

    t0, history = time.time(), []
    for ep in range(epochs):
        key, k = jax.random.split(key)
        params, opt_state, tl = run_epoch(params, opt_state, k)
        mse_member, mse_dim_ens, _, _ = validate(params)
        history.append((ep + 1, float(tl), float(mse_member.mean()), float(mse_dim_ens.mean())))
        log(f"  epoch {ep + 1:2d}/{epochs} train {float(tl):.5f}  val member {float(mse_member.mean()):.5f}  "
            f"val ensemble-mean {float(mse_dim_ens.mean()):.5f}  ({time.time() - t0:.0f}s)")
    mse_member, mse_dim_ens, mse_dim_m0, dis = validate(params)
    model = dict(nets=params, **{k: jnp.asarray(v) for k, v in stats.items()},
                 dis_ref=jnp.asarray(np.median(np.asarray(dis)), jnp.float32))
    # Targets are unit-variance, so normalised MSE is the fraction of variance left unexplained.
    metrics = dict(n_train=int(len(tr)), n_val=int(n_val), epochs=epochs, width=width, depth=depth, n_members=n_members,
                   val_mse_member=[float(v) for v in mse_member], val_mse_ensemble=float(mse_dim_ens.mean()),
                   val_mse_single=float(mse_dim_m0.mean()), val_mse_by_dim_ensemble=[float(v) for v in mse_dim_ens],
                   val_mse_by_dim_single=[float(v) for v in mse_dim_m0], dis_ref=float(model["dis_ref"]),
                   dis_quantiles=[float(v) for v in np.quantile(np.asarray(dis), [0.1, 0.5, 0.9, 0.99])],
                   train_seconds=time.time() - t0, history=history)
    return model, metrics
