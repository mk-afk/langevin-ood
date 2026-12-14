"""Langevin action refinement through a learned dynamics model.

At a state ``s0`` the planner optimises a short action sequence.  It works in
the SAC policy's *noise* coordinates: the action at predicted state ``s_t`` is

    a_t = tanh(mu(s_t) + sigma(s_t) * eps_t),

so ``eps = 0`` is SAC's own deterministic plan and ``eps ~ N(0, I)`` is SAC's
stochastic policy rolled out through the model.  The planner runs unadjusted
Langevin dynamics on the log-density

    log p(eps) = J(eps) / tau - 0.5 * |eps|^2,

where ``J`` is the model-predicted discounted return over the horizon plus the
SAC critic at the last predicted state (minus an optional ensemble-disagreement
penalty), and the quadratic term is exactly the SAC policy acting as a prior.
The update is

    eps <- eps + eta * grad log p(eps) + sqrt(2 * eta) * beta * xi,   xi ~ N(0, I).

``beta = 1`` is a Langevin sampler of p; ``beta = 0`` is gradient ascent on it.
Only the first action of the selected chain is executed.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from . import models, nets

# Defaults for the knobs that can change without recompiling.
DEFAULT_HP = dict(
    eta=0.1,          # Langevin step size
    beta=0.5,         # noise level (1 = exact Langevin temperature, 0 = gradient ascent)
    tau_scale=1.0,    # planner temperature as a multiple of SAC's learned entropy temperature alpha
    lam=0.0,          # weight of the disagreement penalty (reward units per multiple of dis_ref)
    dis_ref=1.0,      # typical in-distribution disagreement of the planner's own rollouts
    noise_mode=0.0,   # 0: fixed noise; +1: noise grows with disagreement; -1: noise shrinks with it
    noise_clip=4.0,   # the disagreement-driven noise multiplier is clipped to [1/noise_clip, noise_clip]
    init_std=0.0,     # std of the initial eps of chains 1..N-1 (chain 0 always starts at SAC's plan)
    cem_std=0.5,      # cross-entropy baseline only: initial sampling std around SAC's plan
)


def soft_alive(spec, obs, width=0.01):
    """Smooth version of the task's 'healthy' indicator, evaluated on a predicted observation."""
    if not spec.terminates:
        return 1.0
    z, ang = obs[..., 0], obs[..., 1]
    p = jax.nn.sigmoid((z - spec.z_range[0]) / width)
    if math.isfinite(spec.z_range[1]):
        p = p * jax.nn.sigmoid((spec.z_range[1] - z) / width)
    return p * jax.nn.sigmoid((ang - spec.angle_range[0]) / width) * jax.nn.sigmoid((spec.angle_range[1] - ang) / width)


def make_planner(spec, horizon=4, n_steps=6, n_chains=4, model_kind="ens", gamma=0.99, select="best", optimizer="langevin"):
    """Build a jitted ``plan(agent, model, obs[B], key, hp, delta=None) -> (action[B], info)``.

    ``delta`` optionally carries per-state output-layer corrections from online model
    adaptation (leading axis B); with ``None`` the frozen model is used.

    model_kind  "det": member 0 of the model only.  "ens": mean prediction of all members
                (and their disagreement, which the penalty and the adaptive noise use).
                "critic": control with no dynamics model: the same refinement of the first action
                against SAC's own critic, J = min_i Q_i(s, a(eps_0)); use with horizon 1.
    select      "best": execute the chain with the highest final log p.  "sample": execute chain 0.
    optimizer   "langevin": the method of the report.  "cem": zero-order baseline, the cross-entropy method on the
                same log p: n_steps iterations of n_chains samples around a mean that starts at SAC's plan, refit to
                the best quarter each iteration; the best plan seen is executed.
    """
    obs_dim = spec.obs_dim
    use_ens = model_kind == "ens"

    def rollout(eps, obs0, delta, agent, model, lam_over_ref):
        if model_kind == "critic":
            mu, log_std = nets.actor_dist(agent["actor"], obs0)
            a = jnp.tanh(mu + jnp.exp(log_std) * eps[0])
            return nets.q_values(agent["q"], obs0, a).min(0), jnp.float32(0.0)

        def step(carry, e):
            s, alive, disc, ret, dsum = carry
            mu, log_std = nets.actor_dist(agent["actor"], s)
            a = jnp.tanh(mu + jnp.exp(log_std) * e)
            if use_ens:
                y_all = models.forward_all(model, s, a, delta)
                y, d = y_all.mean(0), models.disagreement(y_all, obs_dim)
            else:
                y, d = models.forward_one(model, s, a, delta), 0.0
            ns, r = models.unnormalise(model, s, y)
            ret = ret + disc * alive * (r - lam_over_ref * d)
            alive = alive * soft_alive(spec, ns)
            return (ns, alive, disc * gamma, ret, dsum + d), None

        (s_h, alive, disc, ret, dsum), _ = jax.lax.scan(step, (obs0, 1.0, 1.0, 0.0, 0.0), eps)
        v = nets.q_values(agent["q"], s_h, nets.actor_mean(agent["actor"], s_h)).min(0)
        return ret + disc * alive * v, dsum / horizon

    def log_p(eps, obs0, delta, agent, model, tau, lam_over_ref):
        ret, d = rollout(eps, obs0, delta, agent, model, lam_over_ref)
        return ret / tau - 0.5 * jnp.sum(eps**2), (ret, d)

    def over_batch_and_chains(f):
        f = jax.vmap(f, in_axes=(0, None, None, None, None, None, None))    # chains
        return jax.vmap(f, in_axes=(0, 0, 0, None, None, None, None))        # states (each with its own delta)

    value_and_grad = over_batch_and_chains(jax.value_and_grad(log_p, has_aux=True))
    value = over_batch_and_chains(log_p)

    @jax.jit
    def plan(agent, model, obs, key, hp, delta=None):
        b = obs.shape[0]
        tau = hp["tau_scale"] * jnp.exp(agent["log_alpha"])
        lam_over_ref = hp["lam"] / hp["dis_ref"]
        k_init, k_steps = jax.random.split(key)
        eps = hp["init_std"] * jax.random.normal(k_init, (b, n_chains, horizon, spec.act_dim))
        eps = eps.at[:, 0].set(0.0)

        def noise_scale(d):   # d: [B, N] raw disagreement of the current plans
            ratio = jnp.clip((jnp.mean(d, axis=1) / hp["dis_ref"]) ** hp["noise_mode"], 1.0 / hp["noise_clip"], hp["noise_clip"])
            return hp["beta"] * jnp.where(hp["noise_mode"] == 0.0, 1.0, ratio)

        def body(eps, k):
            (lp, (ret, d)), g = value_and_grad(eps, obs, delta, agent, model, tau, lam_over_ref)
            beta = noise_scale(d)
            eps = eps + hp["eta"] * g + jnp.sqrt(2.0 * hp["eta"]) * beta[:, None, None, None] * jax.random.normal(k, eps.shape)
            return eps, (lp[:, 0], ret[:, 0], d[:, 0], beta)

        if optimizer == "cem":
            n_elite = max(2, n_chains // 4)
            shape = (b, horizon, spec.act_dim)

            def cem_body(carry, k):
                mean, std, best_eps, best_lp, best_ret = carry
                cand = mean[:, None] + std[:, None] * jax.random.normal(k, (b, n_chains) + shape[1:])
                cand = cand.at[:, 0].set(mean)                                   # the current mean is always a candidate
                lp, (ret, d) = value(cand, obs, delta, agent, model, tau, lam_over_ref)
                _, idx = jax.lax.top_k(lp, n_elite)
                elites = jnp.take_along_axis(cand, idx[:, :, None, None], axis=1)
                i = jnp.argmax(lp, axis=1)
                lp_max = jnp.take_along_axis(lp, i[:, None], axis=1)[:, 0]
                better = lp_max > best_lp
                best_eps = jnp.where(better[:, None, None], jnp.take_along_axis(cand, i[:, None, None, None], axis=1)[:, 0], best_eps)
                best_ret = jnp.where(better, jnp.take_along_axis(ret, i[:, None], axis=1)[:, 0], best_ret)
                carry = (elites.mean(1), elites.std(1) + 1e-3, best_eps, jnp.maximum(best_lp, lp_max), best_ret)
                return carry, (lp[:, 0], ret[:, 0], d[:, 0])

            init = (jnp.zeros(shape), hp["cem_std"] * jnp.ones(shape), jnp.zeros(shape), jnp.full((b,), -jnp.inf), jnp.zeros(b))
            (_, _, eps_best, lp_best, ret_best), (lp_hist, ret_hist, d_hist) = jax.lax.scan(cem_body, init, jax.random.split(k_steps, n_steps))
            lp0, ret0, d0 = lp_hist[0], ret_hist[0], d_hist[0]                  # iteration 1, candidate 0 is SAC's plan
            mu, log_std = nets.actor_dist(agent["actor"], obs)
            a_sac = jnp.tanh(mu)
            a = jnp.tanh(mu + jnp.exp(log_std) * eps_best[:, 0])
            return a, dict(ret_sac=ret0, ret_plan=ret_best, lp_gain=lp_best - lp0, dis=d0,
                           eps_norm=jnp.sqrt(jnp.sum(eps_best**2, axis=(1, 2))),
                           da=jnp.sqrt(jnp.sum((a - a_sac) ** 2, axis=-1)), beta=jnp.zeros(b))

        if n_steps > 0:
            eps, (lp_hist, ret_hist, d_hist, beta_hist) = jax.lax.scan(body, eps, jax.random.split(k_steps, n_steps))
        lp, (ret, d) = value(eps, obs, delta, agent, model, tau, lam_over_ref)
        if n_steps > 0:
            lp0, ret0, d0, beta_mean = lp_hist[0], ret_hist[0], d_hist[0], beta_hist.mean(0)
        else:   # chain 0 is still SAC's plan
            lp0, ret0, d0, beta_mean = lp[:, 0], ret[:, 0], d[:, 0], jnp.zeros(b)
        best = jnp.argmax(lp, axis=1) if select == "best" else jnp.zeros(b, jnp.int32)
        pick = lambda x: jnp.take_along_axis(x, best[:, None], axis=1)[:, 0]
        eps_best = jnp.take_along_axis(eps, best[:, None, None, None], axis=1)[:, 0]
        mu, log_std = nets.actor_dist(agent["actor"], obs)
        a_sac = jnp.tanh(mu)
        a = jnp.tanh(mu + jnp.exp(log_std) * eps_best[:, 0])
        info = dict(
            ret_sac=ret0,                      # model-predicted objective of SAC's own plan
            ret_plan=pick(ret),                # ... and of the plan that is executed
            lp_gain=pick(lp) - lp0,            # change in log p
            dis=d0,                            # raw disagreement along SAC's plan (0 for the deterministic model)
            eps_norm=jnp.sqrt(jnp.sum(eps_best**2, axis=(1, 2))),
            da=jnp.sqrt(jnp.sum((a - a_sac) ** 2, axis=-1)),
            beta=beta_mean,
        )
        return a, info

    return plan
