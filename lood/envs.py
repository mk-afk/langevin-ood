"""Gym-style MuJoCo locomotion environments with controllable physics shifts.

The task definitions (observation, reward, termination, reset noise) mirror
Gymnasium's ``Hopper-v5``, ``Walker2d-v5`` and ``HalfCheetah-v5``; the model
XML files in ``assets/`` are the unmodified Gymnasium assets.  What this module
adds is a ``Phys`` record describing how one episode's physics differs from the
nominal model, so that training can randomise over a range and evaluation can
walk outside it.

This file uses MuJoCo's reference C engine through the ``mujoco`` bindings.
``lood/mjx_backend.py`` runs the same models through MJX (MuJoCo's JAX port).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import os

import mujoco
import numpy as np

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

INTEGRATORS = {
    "Euler": mujoco.mjtIntegrator.mjINT_EULER,
    "RK4": mujoco.mjtIntegrator.mjINT_RK4,
    "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
INTEGRATOR_NAMES = {int(v): k for k, v in INTEGRATORS.items()}


@dataclasses.dataclass(frozen=True)
class Phys:
    """How one episode's physics differs from the nominal model.

    mass       scale on every body's mass and inertia (uniform density change)
    gear       scale on every actuator's gear (actuator strength)
    friction   scale on every geom's sliding-friction coefficient
    slope      incline in degrees, uphill positive.  Implemented by tilting
               gravity, i.e. the floor is an infinite ramp and observations are
               expressed in the ramp frame.
    damping    scale on joint damping
    integrator "default" (whatever the XML says) or a key of ``INTEGRATORS``
    dt_mult    physics timestep multiplier.  The control period is held fixed,
               so the number of physics substeps per action is divided by it.
    """

    mass: float = 1.0
    gear: float = 1.0
    friction: float = 1.0
    slope: float = 0.0
    damping: float = 1.0
    integrator: str = "default"
    dt_mult: float = 1.0

    def replace(self, **kw) -> "Phys":
        return dataclasses.replace(self, **kw)

    def tag(self) -> str:
        parts = []
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if v != f.default:
                parts.append(f"{f.name}={v}")
        return ",".join(parts) if parts else "nominal"


@dataclasses.dataclass(frozen=True)
class EnvSpec:
    name: str
    xml: str
    frame_skip: int
    obs_dim: int
    act_dim: int
    clip_qvel: bool            # clip velocities to [-10, 10] in the observation
    forward_weight: float
    ctrl_weight: float
    healthy_reward: float
    z_range: tuple | None      # healthy range of obs[0] (root height)
    angle_range: tuple | None  # healthy range of obs[1] (root pitch)
    state_range: tuple | None  # healthy range of qpos[2:], qvel
    reset_uniform: bool        # True: uniform noise on qpos and qvel; False: HalfCheetah style
    reset_noise: float
    max_steps: int = 1000

    @property
    def terminates(self) -> bool:
        return self.z_range is not None


SPECS = {
    "hopper": EnvSpec("hopper", "hopper.xml", 4, 11, 3, True, 1.0, 1e-3, 1.0,
                      (0.7, math.inf), (-0.2, 0.2), (-100.0, 100.0), True, 5e-3),
    "walker2d": EnvSpec("walker2d", "walker2d_v5.xml", 4, 17, 6, True, 1.0, 1e-3, 1.0,
                        (0.8, 2.0), (-1.0, 1.0), None, True, 5e-3),
    "halfcheetah": EnvSpec("halfcheetah", "half_cheetah.xml", 5, 17, 6, False, 1.0, 0.1, 0.0,
                           None, None, None, False, 0.1),
}


_COMPILED = {}


def load_model(spec: EnvSpec) -> mujoco.MjModel:
    """A fresh copy of the task's nominal model (the XML is compiled once per process)."""
    if spec.name not in _COMPILED:
        _COMPILED[spec.name] = mujoco.MjModel.from_xml_path(os.path.join(ASSETS, spec.xml))
    return copy.copy(_COMPILED[spec.name])


def apply_phys(model: mujoco.MjModel, data: mujoco.MjData, nominal: dict, phys: Phys, spec: EnvSpec) -> int:
    """Write ``phys`` into ``model`` (in place) and return the frame skip to use."""
    model.body_mass[:] = nominal["body_mass"] * phys.mass
    model.body_inertia[:] = nominal["body_inertia"] * phys.mass
    model.actuator_gear[:, 0] = nominal["actuator_gear"] * phys.gear
    model.geom_friction[:, 0] = nominal["geom_friction"] * phys.friction
    model.dof_damping[:] = nominal["dof_damping"] * phys.damping
    g = float(np.linalg.norm(nominal["gravity"]))
    phi = math.radians(phys.slope)
    model.opt.gravity[:] = (-g * math.sin(phi), 0.0, -g * math.cos(phi))
    model.opt.integrator = nominal["integrator"] if phys.integrator == "default" else INTEGRATORS[phys.integrator]
    skip = spec.frame_skip / phys.dt_mult
    if abs(skip - round(skip)) > 1e-9 or round(skip) < 1:
        raise ValueError(f"dt_mult={phys.dt_mult} does not give an integer frame skip for {spec.name}")
    model.opt.timestep = nominal["timestep"] * phys.dt_mult
    # Recompute the constants MuJoCo derives from the inertial parameters
    # (subtree masses, inverse weights used to scale the constraint solver, ...).
    mujoco.mj_setConst(model, data)
    return int(round(skip))


def snapshot_nominal(model: mujoco.MjModel) -> dict:
    return dict(
        body_mass=model.body_mass.copy(),
        body_inertia=model.body_inertia.copy(),
        actuator_gear=model.actuator_gear[:, 0].copy(),
        geom_friction=model.geom_friction[:, 0].copy(),
        dof_damping=model.dof_damping.copy(),
        gravity=model.opt.gravity.copy(),
        integrator=int(model.opt.integrator),
        timestep=float(model.opt.timestep),
    )


class VecEnv:
    """``n`` independent copies of one task, each with its own physics.

    There is no auto-reset: callers reset the environments they want, which
    keeps training (reset with freshly sampled physics) and evaluation (run
    each episode once, with fixed physics) explicit.
    """

    def __init__(self, name: str, n: int, seed: int = 0):
        self.spec = SPECS[name]
        self.n = n
        self.models = [load_model(self.spec) for _ in range(n)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.nominal = snapshot_nominal(self.models[0])
        self.control_dt = self.nominal["timestep"] * self.spec.frame_skip
        self.skip = [self.spec.frame_skip] * n
        self.phys = [Phys()] * n
        self.rng = np.random.default_rng(seed)
        self.t = np.zeros(n, dtype=np.int64)
        self.nq, self.nv = self.models[0].nq, self.models[0].nv
        self.init_qpos = self.models[0].qpos0.copy()
        assert self.nq - 1 + self.nv == self.spec.obs_dim and self.models[0].nu == self.spec.act_dim

    # -- physics ---------------------------------------------------------
    def set_phys(self, i: int, phys: Phys) -> None:
        self.skip[i] = apply_phys(self.models[i], self.datas[i], self.nominal, phys, self.spec)
        self.phys[i] = phys

    # -- observation / health -------------------------------------------
    def _obs(self, i: int) -> np.ndarray:
        d = self.datas[i]
        qvel = np.clip(d.qvel, -10.0, 10.0) if self.spec.clip_qvel else d.qvel
        return np.concatenate((d.qpos[1:], qvel))

    def _healthy(self, i: int) -> bool:
        s, d = self.spec, self.datas[i]
        if not s.terminates:
            return True
        z, angle = d.qpos[1], d.qpos[2]
        ok = (s.z_range[0] < z < s.z_range[1]) and (s.angle_range[0] < angle < s.angle_range[1])
        if ok and s.state_range is not None:
            lo, hi = s.state_range
            ok = bool(np.all((lo < d.qpos[2:]) & (d.qpos[2:] < hi)) and np.all((lo < d.qvel) & (d.qvel < hi)))
        return ok

    # -- reset / step ----------------------------------------------------
    def reset(self, i: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = self.rng if rng is None else rng
        m, d, s = self.models[i], self.datas[i], self.spec
        mujoco.mj_resetData(m, d)
        if s.reset_uniform:
            d.qpos[:] = self.init_qpos + rng.uniform(-s.reset_noise, s.reset_noise, self.nq)
            d.qvel[:] = rng.uniform(-s.reset_noise, s.reset_noise, self.nv)
        else:
            d.qpos[:] = self.init_qpos + rng.uniform(-s.reset_noise, s.reset_noise, self.nq)
            d.qvel[:] = s.reset_noise * rng.standard_normal(self.nv)
        mujoco.mj_forward(m, d)
        self.t[i] = 0
        return self._obs(i)

    def set_state(self, i: int, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        m, d = self.models[i], self.datas[i]
        mujoco.mj_resetData(m, d)
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        mujoco.mj_forward(m, d)
        self.t[i] = 0
        return self._obs(i)

    def step_one(self, i: int, action: np.ndarray):
        m, d, s = self.models[i], self.datas[i], self.spec
        a = np.clip(action, -1.0, 1.0)
        d.ctrl[:] = a
        x0 = d.qpos[0]
        mujoco.mj_step(m, d, self.skip[i])
        x_vel = (d.qpos[0] - x0) / self.control_dt
        healthy = self._healthy(i)
        reward = s.forward_weight * x_vel + (s.healthy_reward if healthy else 0.0) - s.ctrl_weight * float(a @ a)
        self.t[i] += 1
        return self._obs(i), reward, (not healthy), x_vel

    def step(self, actions: np.ndarray, idx=None):
        """Step environments ``idx`` (default: all) with ``actions[k]`` for ``idx[k]``."""
        idx = range(self.n) if idx is None else idx
        k = len(idx)
        obs = np.empty((k, self.spec.obs_dim))
        rew = np.empty(k)
        term = np.empty(k, dtype=bool)
        xvel = np.empty(k)
        for j, i in enumerate(idx):
            obs[j], rew[j], term[j], xvel[j] = self.step_one(i, actions[j])
        return obs, rew, term, xvel
