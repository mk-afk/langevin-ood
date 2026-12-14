# Langevin planning through learned dynamics for out-of-distribution RL

Final project for CMU 18-460/18-660 Optimization (Fall 2026), "Using Langevin Dynamics and Learned
Models for Out-of-Distribution Reinforcement Learning". The report is
[`report/Langevin_OOD_final_report.pdf`](report/Langevin_OOD_final_report.pdf) (LaTeX source in `report/`).

At every control step, a Soft Actor-Critic (SAC) policy's action is refined by a few steps of Langevin
dynamics on a posterior over short action sequences, built from a learned dynamics ensemble, SAC's
critic as the terminal value and SAC's own policy as the prior. The question: when the physics move
outside the range SAC was trained on, does this keep return higher than SAC alone?

![HalfCheetah under shifted physics, the Langevin refinement, and the main result](figures/teaser.png)

**Results (HalfCheetah, six agents, 95% bootstrap intervals).**
- **In range**, the planner adds 2.1% to SAC's return (+153 [63, 220]). The same refinement against
  SAC's critic alone gains nothing detectable, so the gain comes from the model's look-ahead, and it
  persists when SAC is trained 3.3 times longer.
- **Out of range in mass and motor strength**, no planner with a frozen model shows a detectable gain.
  The model's one-step error is 1.6 to 11 times nominal there, and ensemble disagreement misses it
  on weaker motors.
- **Across 27 physics conditions**, the gain is clear in 5 of the 6 where the model's error stays below
  1.25 times nominal (including unseen uphill slopes) and in none of the 12 above twice nominal: model
  error predicts whether the gain is reliable, not its size.
- **Online adaptation** of the model's output layer by recursive least squares restores a 4.9% gain on
  a heavier body or weaker motors.
- **Gradients beat sampling here**: in range, the Langevin planner beats a cross-entropy-method planner
  with the same model and compute by +82 [2, 196].

Everything ran on two CPU cores (no GPU). Results, summary tables and figures are in `results/` and
`figures/`; the trained agents and models are in `runs/` (replay buffers and intermediate checkpoints
are left out to keep the repository small; `train_sac.py` regenerates them).

**AI assistance.** This project was developed with Claude (Anthropic; Claude Fable 5.2 and Claude
Opus 5.5), used to write and debug the code, run the experiments and analysis, make the figures and
draft the report. See the report's "Use of AI Tools" section.

**License.** MIT (see `LICENSE`); the MuJoCo model files in `assets/` come from Gymnasium (MIT).

## Layout

| Path | What it is |
| --- | --- |
| `lood/envs.py` | Gymnasium-v5 HalfCheetah / Hopper / Walker2d on MuJoCo's C engine, with per-episode physics shifts (`Phys`): mass, actuator gear, friction, slope, damping, integrator, timestep |
| `lood/mjx_backend.py` | The same tasks on MJX (MuJoCo's JAX port), built from the same compiled model |
| `lood/sac.py` | SAC with domain randomisation over mass and gear; saves checkpoints and the replay buffer |
| `lood/models.py` | Dynamics-model ensemble (member 0 doubles as the deterministic model) and online last-layer adaptation by recursive least squares |
| `lood/planner.py` | The Langevin planner |
| `lood/evaluate.py` | Controllers and the batched, paired evaluation harness |
| `lood/experiments.py` | Which conditions and controllers each experiment runs |
| `lood/analysis.py` | Result loading, two-level bootstrap intervals, paired differences |
| `configs/<env>.json` | Frozen planner settings and the condition grids |
| `scripts/` | Entry points (below) |
| `assets/` | Unmodified Gymnasium model XML files |

## Reproducing

```bash
pip install jax mujoco mujoco-mjx optax gymnasium numpy pandas matplotlib

python scripts/check_env_parity.py                      # environments match Gymnasium step for step

# per agent (seed 0, 1, 2): SAC, early stopping on in-range validation, dynamics models
python scripts/train_sac.py --env halfcheetah --seed 0 --steps 300000 --num-envs 8 --utd 1 \
       --width 256 --batch 128 --dr 0.9 1.1 --eval-every 25000
python scripts/select_checkpoint.py --run runs/halfcheetah/seed0 --env halfcheetah --last 4
python scripts/train_models.py --run runs/halfcheetah/seed0

# in-distribution tuning (agent 0 only; never touches out-of-range physics)
python scripts/run_jobs.py --exp tune1 --env halfcheetah --seeds 0 --episodes 10 --eval-seed 2222
python scripts/run_jobs.py --exp tune2 --env halfcheetah --seeds 0 --episodes 10 --eval-seed 3333
python scripts/run_jobs.py --exp tune_adapt --env halfcheetah --seeds 0 --episodes 4 --eval-seed 3333

# experiments (all with --eval-seed 2026; add --shard i/n to split across processes)
python scripts/run_jobs.py --exp main    --env halfcheetah --episodes 10 --eval-seed 2026 --max-conditions 17
python scripts/run_jobs.py --exp monitor --env halfcheetah --episodes 5  --eval-seed 2026 --max-conditions 32
python scripts/run_jobs.py --exp adapt   --env halfcheetah --episodes 10 --eval-seed 2026 --max-conditions 17
python scripts/run_jobs.py --exp hparams --env halfcheetah --episodes 6  --eval-seed 2026
python scripts/run_jobs.py --exp noise   --env halfcheetah --episodes 10 --eval-seed 2026
python scripts/run_jobs.py --exp shifts  --env halfcheetah --episodes 6  --eval-seed 2026
# controls: zero Langevin steps (executes SAC's own action) = noise floor of the paired comparison
python scripts/run_jobs.py --exp floor        --env halfcheetah --episodes 10 --eval-seed 2026 --max-conditions 17
python scripts/run_jobs.py --exp floor_shifts --env halfcheetah --episodes 6  --eval-seed 2026
python scripts/run_jobs.py --exp confirm_damping --env halfcheetah --episodes 16 --eval-seed 2027 --max-conditions 1
python scripts/time_planner.py --env halfcheetah          # ms per decision
PYTHONPATH=. python3 scripts/time_single.py --env halfcheetah   # latency for a single environment (batch of 1)
python scripts/sanity_handicap.py --env halfcheetah       # planner positive control
python scripts/check_mjx_parity.py --env halfcheetah      # C engine vs MJX

python scripts/make_figures.py --env halfcheetah          # results/summary/*.csv and figures/*.png
python scripts/headline.py --env halfcheetah              # in-range / out-of-range averages
python scripts/report_tables.py --env halfcheetah         # the tables in the report
python tests/test_core.py                                 # gradient, zero-step and adaptation checks

# Hopper case study (one agent, planner settings copied from HalfCheetah)
python scripts/train_sac.py --env hopper --seed 0 --steps 450000 --num-envs 8 --utd 1 --width 256 --batch 128 --dr 0.9 1.1 --eval-every 25000
python scripts/select_checkpoint.py --run runs/hopper/seed0 --env hopper --last 12 --episodes 6
python scripts/train_models.py --run runs/hopper/seed0
for exp in main adapt floor; do python scripts/run_jobs.py --exp $exp --env hopper --seeds 0 --episodes 10 --eval-seed 2026 --max-conditions 17; done
python scripts/run_jobs.py --exp monitor --env hopper --seeds 0 --episodes 5 --eval-seed 2026 --max-conditions 32
```

`run_jobs.py` is resumable: it skips any (agent, condition, method) already present in
`results/<env>_<exp>.*.jsonl`.

## Notes on the design

* **Planner coordinates.** The planner optimises the SAC policy's noise `eps`, with
  `a_t = tanh(mu(s_t) + sigma(s_t) * eps_t)`.  `eps = 0` is SAC's own plan and the `-|eps|^2/2`
  term of the objective is exactly the SAC policy as a prior, so "stay close to SAC" needs no
  extra penalty or tuning.
* **Fair comparisons.** Episodes with the same index start from the same state for every method
  and every condition, so method differences are paired.  Tuning used evaluation seeds 1234,
  2222 and 3333; every reported number uses seed 2026.
* **Physics shifts are exact.** After mass or inertia changes the model's derived constants are
  recomputed with `mj_setConst`.  The slope shift tilts gravity, which is an infinite ramp with
  observations expressed in the ramp's frame.
* **MJX.** `lood/mjx_backend.py` is there for GPU use; on CPU the C engine is 20-30x faster,
  which is why the experiments use it.
* **Read differences against the control.**  HalfCheetah episodes are chaotic: a planner with
  zero Langevin steps executes SAC's own action, yet its return differs from SAC's by hundreds
  wherever the cheetah can flip.  The `floor` experiments measure that band; a difference inside
  it is noise, whatever its bootstrap interval says.

`runs/_archive/` holds the training logs of the Hopper SAC runs that did not produce a usable
agent; the report explains what happened.

## Added after the first report (final report, December 2026)

| What | How to reproduce |
| --- | --- |
| Longer training: the same three SAC runs stopped at 300k, 600k and 1M steps, in range | `scripts/longrun_lane.sh CORE SEED...` (trains to 1M steps, refits each ensemble, evaluates); agents in `runs_long/T<steps>/` |
| Longer training, out of range (frozen and adapting planners, zero-step control) | `scripts/longood_lane.sh CORE 2026`, then `python3 scripts/longood_report.py` |
| Critic-only control: the same Langevin refinement on SAC's critic, no dynamics model (`model="critic"` in `lood/planner.py`) | `PYTHONPATH=. python3 scripts/run_jobs.py --exp critic --env halfcheetah --seeds 0 1 2 --eval-seed 2026 --out results/halfcheetah_critic.s012.jsonl`, then `PYTHONPATH=. python3 scripts/critic_report.py` |
| Three more agents (seeds 3-5) for the main experiments (main, adapt, floor, critic, monitor, shifts, floor_shifts) | `scripts/more_agents_lane.sh 0` and `scripts/more_agents_lane.sh 1` (one per core), then `make_figures.py`, `headline.py`, `report_tables.py`, `critic_report.py` and `final_numbers.py` |
| Critic-only replication on fresh episodes (in range, 20 per agent and condition) | `PYTHONPATH=. python3 scripts/run_jobs.py --exp critic_confirm --env halfcheetah --seeds 0 1 2 3 4 5 --episodes 20 --eval-seed 2027 --max-conditions 5`, then `scripts/critic_confirm_report.py` |
| Cross-entropy baseline at matched compute (`opt="cem"` in `lood/planner.py`) | `--exp cem_tune --seeds 0 --episodes 10 --eval-seed 3333` (choose the sampling std), then `--exp cem --seeds 0 1 2 3 4 5 --episodes 10 --eval-seed 2026 --max-conditions 17`, then `scripts/cem_report.py` |
| Expected versus realized gain (Figure 3b of the report) | `PYTHONPATH=. python3 scripts/diagnostics_report.py` (reads the per-decision `ret_plan` / `ret_sac` logs) |
| Figures of the final report | `PYTHONPATH=. python3 scripts/make_report_figures.py OUT_DIR` (reads `results/summary/` and `figures/talk/`) |
| Animations and figures of the one-minute talk | `scripts/make_talk_gif.py`, `scripts/make_talk_run_gif.py`, `scripts/make_talk_figures.py`, `scripts/talk/*.py` |

`runs_long/T<steps>/halfcheetah/seed<k>/` holds the agent and ensemble for each training length (the 300k
agents are identical to `runs/halfcheetah/`); replay buffers and training checkpoints are left out of the archive.
