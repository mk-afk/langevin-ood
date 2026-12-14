"""The same tasks on MJX, MuJoCo's JAX port.

``lood/envs.py`` steps MuJoCo's C engine, which is far faster than MJX on the
two CPU cores the experiments were run on.  MJX is the engine to use on a GPU,
so this module provides the same task definition on it, built from the *same*
compiled model: physics shifts are applied to the C model first (so every
derived constant matches) and the result is handed to ``mjx.put_model``.

``scripts/check_mjx_parity.py`` uses it to confirm that the two engines agree,
both step by step and in the return a trained policy achieves.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from . import nets
from .envs import SPECS, Phys, apply_phys, load_model, snapshot_nominal


def build(env_name: str, phys: Phys = Phys()):
    """Return (spec, mjx model, frame skip, control dt) for ``phys``."""
    spec = SPECS[env_name]
    m = load_model(spec)
    d = mujoco.MjData(m)
    nominal = snapshot_nominal(m)
    skip = apply_phys(m, d, nominal, phys, spec)
    return spec, m, mjx.put_model(m), skip, nominal["timestep"] * spec.frame_skip


def make_functions(env_name: str, phys: Phys = Phys()):
    spec, m, mx, skip, control_dt = build(env_name, phys)

    def observe(dx):
        qvel = jnp.clip(dx.qvel, -10.0, 10.0) if spec.clip_qvel else dx.qvel
        return jnp.concatenate([dx.qpos[1:], qvel])

    def healthy(dx):
        if not spec.terminates:
            return jnp.bool_(True)
        z, ang = dx.qpos[1], dx.qpos[2]
        ok = (z > spec.z_range[0]) & (z < spec.z_range[1]) & (ang > spec.angle_range[0]) & (ang < spec.angle_range[1])
        if spec.state_range is not None:
            lo, hi = spec.state_range
            ok = ok & jnp.all((dx.qpos[2:] > lo) & (dx.qpos[2:] < hi)) & jnp.all((dx.qvel > lo) & (dx.qvel < hi))
        return ok

    def init(qpos, qvel):
        dx = mjx.make_data(m).replace(qpos=qpos, qvel=qvel)
        return mjx.forward(mx, dx)

    def step(dx, action):
        a = jnp.clip(action, -1.0, 1.0)
        x0 = dx.qpos[0]
        dx = dx.replace(ctrl=a)
        dx = jax.lax.fori_loop(0, skip, lambda _, d: mjx.step(mx, d), dx)
        x_vel = (dx.qpos[0] - x0) / control_dt
        ok = healthy(dx)
        reward = spec.forward_weight * x_vel + spec.healthy_reward * ok - spec.ctrl_weight * jnp.sum(a**2)
        return dx, reward, ~ok

    @jax.jit
    def replay_actions(qpos, qvel, actions):
        """Open-loop: apply ``actions[T]`` from one initial state; return observations and rewards."""
        def body(dx, a):
            dx, r, term = step(dx, a)
            return dx, (observe(dx), r, term)
        _, out = jax.lax.scan(body, init(qpos, qvel), actions)
        return out

    @jax.jit
    def policy_returns(actor, qpos, qvel):
        """Closed-loop deterministic-policy episodes from a batch of initial states."""
        def one(qp, qv):
            def body(carry, _):
                dx, alive, ret, length = carry
                dx2, r, term = step(dx, nets.actor_mean(actor, observe(dx)))
                dx2 = jax.tree.map(lambda new, old: jnp.where(alive, new, old), dx2, dx)   # freeze finished episodes
                return (dx2, alive & ~term, ret + alive * r, length + alive), None
            (_, _, ret, length), _ = jax.lax.scan(body, (init(qp, qv), jnp.bool_(True), 0.0, 0), None, length=spec.max_steps)
            return ret, length
        return jax.vmap(one)(qpos, qvel)

    return dict(spec=spec, replay_actions=replay_actions, policy_returns=policy_returns)
