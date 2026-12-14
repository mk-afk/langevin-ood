"""Planner diagnostics at in-distribution states: gradient scales and the effect of step size / temperature."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax, jax.numpy as jnp, numpy as np
from lood import evaluate as ev, models, nets, planner

p = argparse.ArgumentParser()
p.add_argument("--run", required=True); p.add_argument("--env", default="hopper")
p.add_argument("--H", type=int, default=4); p.add_argument("--K", type=int, default=6); p.add_argument("--N", type=int, default=4)
a = p.parse_args()
ag = ev.Agent(a.run, a.env); spec = ag.spec
obs = ag.calib_obs[:512]
alpha = float(np.exp(ag.params["log_alpha"]))
mu, log_std = nets.actor_dist(ag.params["actor"], obs)
print(f"alpha {alpha:.4f}; policy std (pre-tanh) median {float(jnp.median(jnp.exp(log_std))):.3f} "
      f"[10% {float(jnp.quantile(jnp.exp(log_std), 0.1)):.3f}, 90% {float(jnp.quantile(jnp.exp(log_std), 0.9)):.3f}]; "
      f"|tanh(mu)| mean {float(jnp.abs(jnp.tanh(mu)).mean()):.2f}; dis_ref(H={a.H}) {ag.dis_ref(a.H):.4f}")

# gradient of the model-based objective J w.r.t. eps at SAC's own plan
def J(eps, o, kind):
    def step(c, e):
        s, alive, disc, ret = c
        m, ls = nets.actor_dist(ag.params["actor"], s)
        act = jnp.tanh(m + jnp.exp(ls) * e)
        y = models.forward_all(ag.model, s, act).mean(0) if kind == "ens" else models.forward_one(ag.model, s, act)
        ns, r = models.unnormalise(ag.model, s, y)
        return (ns, alive * planner.soft_alive(spec, ns), disc * 0.99, ret + disc * alive * r), None
    (s, alive, disc, ret), _ = jax.lax.scan(step, (o, 1.0, 1.0, 0.0), eps)
    return ret + disc * alive * nets.q_values(ag.params["q"], s, nets.actor_mean(ag.params["actor"], s)).min(0)
for kind in ["det", "ens"]:
    g = jax.vmap(jax.grad(lambda e, o: J(e, o, kind)))(jnp.zeros((obs.shape[0], a.H, spec.act_dim)), obs)
    gn = np.asarray(jnp.sqrt(jnp.sum(g**2, axis=(1, 2))))
    per_t = np.asarray(jnp.sqrt(jnp.sum(g**2, axis=2)).mean(0))
    print(f"[{kind}] |dJ/d eps| at eps=0: median {np.median(gn):.2f}, 10% {np.quantile(gn, .1):.2f}, 90% {np.quantile(gn, .9):.2f}, max {gn.max():.1f}; "
          f"by step t: {np.round(per_t, 2)};  => |grad log p| = |dJ|/(tau_scale*alpha) ~ {np.median(gn) / alpha:.0f}/tau_scale")

print("\nEffect of (tau_scale, eta) for the ensemble planner, beta=0 (pure refinement), from 512 in-distribution states:")
print("tau_scale   eta  | predicted J gain  |eps*|   |a*-a_sac|   frac(J worse)")
for ts in [1, 3, 10, 30, 100]:
    for eta in [0.003, 0.01, 0.03, 0.1, 0.3]:
        pol = ev.Controller(ag, dict(name="langevin", model="ens", H=a.H, K=a.K, N=1, tau_scale=ts, eta=eta, beta=0.0))
        _, info = pol.act(np.asarray(obs), np.arange(len(obs)), jax.random.PRNGKey(0))
        gain = info["ret_plan"] - info["ret_sac"]
        print(f"{ts:8.0f} {eta:6.3f} | {np.mean(gain):9.3f} (med {np.median(gain):7.3f}) {np.mean(info['eps_norm']):8.3f} {np.mean(info['da']):10.4f} {np.mean(gain < 0):10.2f}")
