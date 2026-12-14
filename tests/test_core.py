"""Checks of the pieces the results rest on.  Run:  python tests/test_core.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from lood import evaluate as ev, models, nets, planner
from lood.envs import SPECS

RUN, ENV = os.path.join("runs", "halfcheetah", "seed0"), "halfcheetah"
agent = ev.Agent(RUN, ENV)
spec = SPECS[ENV]
to64 = lambda tree: jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), tree)
params, model = to64(agent.params), to64(agent.model)
obs = jnp.asarray(agent.calib_obs[:8], jnp.float64)


def test_planner_matches_sac_with_zero_steps():
    plan = planner.make_planner(spec, horizon=4, n_steps=0, n_chains=4, model_kind="ens")
    hp = {k: jnp.float64(v) for k, v in planner.DEFAULT_HP.items()}
    a, _ = plan(params, model, obs, jax.random.PRNGKey(0), hp)
    gap = float(jnp.abs(a - nets.actor_mean(params["actor"], obs)).max())
    assert gap < 1e-12, gap
    return f"K=0 planner action equals SAC's mean action (max gap {gap:.1e})"


def test_langevin_gradient_matches_finite_differences():
    """The Langevin drift is the gradient of log p: compare autodiff with central differences."""
    H, lam_over_ref, tau = 4, 3.0 / 0.03, 1.7

    def log_p(eps, o):   # same objective as planner.make_planner builds, written out independently
        s, alive, disc, ret = o, 1.0, 1.0, 0.0
        for t in range(H):
            mu, log_std = nets.actor_dist(params["actor"], s)
            a = jnp.tanh(mu + jnp.exp(log_std) * eps[t])
            y_all = models.forward_all(model, s, a)
            ns, r = models.unnormalise(model, s, y_all.mean(0))
            ret = ret + disc * alive * (r - lam_over_ref * models.disagreement(y_all, spec.obs_dim))
            alive, disc, s = alive * planner.soft_alive(spec, ns), disc * 0.99, ns
        v = nets.q_values(params["q"], s, nets.actor_mean(params["actor"], s)).min(0)
        return (ret + disc * alive * v) / tau - 0.5 * jnp.sum(eps**2)

    eps = 0.3 * jax.random.normal(jax.random.PRNGKey(1), (H, spec.act_dim))
    g = jax.grad(log_p)(eps, obs[0])
    worst, h = 0.0, 1e-5
    for idx in [(0, 0), (0, 3), (1, 2), (3, 5)]:
        e = jnp.zeros_like(eps).at[idx].set(h)
        fd = (log_p(eps + e, obs[0]) - log_p(eps - e, obs[0])) / (2 * h)
        worst = max(worst, abs(float(fd - g[idx])) / (abs(float(fd)) + 1e-8))
    assert worst < 1e-5, worst

    # ... and the planner's own one-step update moves eps by exactly eta * that gradient when beta = 0
    plan1 = planner.make_planner(spec, horizon=H, n_steps=1, n_chains=1, model_kind="ens")
    hp = {k: jnp.float64(v) for k, v in {**planner.DEFAULT_HP, "eta": 0.1, "beta": 0.0, "lam": 3.0, "dis_ref": 0.03,
                                         "tau_scale": tau / float(jnp.exp(params["log_alpha"]))}.items()}
    a, _ = plan1(params, model, obs[:1], jax.random.PRNGKey(0), hp)
    mu, log_std = nets.actor_dist(params["actor"], obs[0])
    expect = jnp.tanh(mu + jnp.exp(log_std) * 0.1 * jax.grad(log_p)(jnp.zeros((H, spec.act_dim)), obs[0])[0])
    gap = float(jnp.abs(a[0] - expect).max())
    assert gap < 1e-9, gap
    return f"autodiff gradient of log p matches finite differences (worst relative error {worst:.1e}); one planner step equals eta * grad (gap {gap:.1e})"


def test_rls_matches_ridge_regression():
    """Online recursive least squares must equal the batch ridge solution centred on the trained weights."""
    lam, n = 10.0, 60
    rng = np.random.default_rng(0)
    o = jnp.asarray(agent.calib_obs[:n], jnp.float64)
    a = jnp.asarray(rng.uniform(-1, 1, (n, spec.act_dim)))
    no = o + jnp.asarray(rng.normal(0, 0.1, o.shape))
    r = jnp.asarray(rng.normal(0, 1, n))
    state = models.rls_init(model, lam)
    for i in range(n):
        state, _, _ = models.rls_update(model, state, o[i], a[i], no[i], r[i])
    # batch solution for member 0
    x = (jnp.concatenate([o, a], -1) - model["in_mean"]) / model["in_std"]
    y = (jnp.concatenate([no - o, r[:, None]], -1) - model["out_mean"]) / model["out_std"]
    p0 = jax.tree.map(lambda t: t[0], model["nets"])
    h = x
    for layer in p0[:-1]:
        h = models.ACT(h @ layer["W"] + layer["b"])
    psi = jnp.concatenate([h, jnp.ones((n, 1))], 1)
    resid = y - (h @ p0[-1]["W"] + p0[-1]["b"])
    delta = jnp.linalg.solve(psi.T @ psi + lam * jnp.eye(psi.shape[1]), psi.T @ resid)
    gap = float(max(jnp.abs(delta[:-1] - state["W"][0]).max(), jnp.abs(delta[-1] - state["b"][0]).max()))
    assert gap < 1e-8, gap
    return f"recursive least squares equals batch ridge regression (max gap {gap:.1e})"


if __name__ == "__main__":
    for t in (test_planner_matches_sac_with_zero_steps, test_langevin_gradient_matches_finite_differences, test_rls_matches_ridge_regression):
        print("PASS", t.__name__, "-", t())
