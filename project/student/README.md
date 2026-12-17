# Stable imitation learning on R³ × S³

Four policies for the left hand in `datasets/insertion_fixed_container_pose`:

- **Baseline:** `example_policy.py`, the course's MLP.
- **PUMA:** `puma_policy.py`, with soft stability (see `puma/README.md`).
- **PUMA tuned:** PUMA with the best settings from our sensitivity analysis.
- **sNMODE:** `snmode_policy.py`, with stability by construction (see `snmode/README.md`).

Everything runs from this folder together with the course code: the scripts in `scripts/` and the course datasets.

## Code structure

```
student/
├── example_policy.py      baseline (the course's MLP)
├── puma_policy.py         PUMA policy: uses the classes in puma/
├── puma/                  data, geometry, dynamical system, triplet losses; README: changes from PUMA
├── snmode_policy.py       sNMODE policy: uses the classes in snmode/
├── snmode/                data, geometry, networks, Lyapunov function; README: changes from sNMODE
├── configs/               one training config per policy
├── project.yaml           the course's default config (= configs/snmode.yaml)
├── starts.json            our 1000 evaluation starts
└── tools/
    ├── common/            shared helpers (paths, default checkpoints, robot scene)
    ├── data/              bent demos and evaluation starts
    ├── evaluation/        offline, simulator, collisions and joint limits; METRICS.md: the metrics
    ├── experiments/       PUMA sensitivity analysis
    └── visualization/     presentation figures and video
```

The policy files keep the course's interface (`loss()` and `predict()`). They stay at the top of `student/` because the
saved checkpoints refer to them there; the methods' building blocks live in `puma/` and `snmode/`. The tools write
their results to `results/`.

## How to reproduce

Run every command from `project/`, inside the course environment (`conda activate ./miniconda_env`). You also need
`datasets/insertion_fixed_container_pose` downloaded.

**1. Bent dataset** (the demos bent so they all end at one goal)

```bash
python student/tools/data/make_bent_dataset.py   # -> datasets/insertion_fixed_container_pose_bent
```

**2. Training** (each run goes to `policies/<policy_name>/`)

```bash
python scripts/train.py student/configs/baseline.yaml     # policy_baseline_bent
python scripts/train.py student/configs/puma.yaml         # policy_puma_bent
python scripts/train.py student/configs/puma_tuned.yaml   # policy_puma_tuned
python scripts/train.py student/configs/snmode.yaml       # policy_snmode_bent_a1
```

**3. PUMA sensitivity analysis** (optional)

```bash
python student/tools/experiments/sweep.py   # -> results/sweep/summary.md
```

The sweep trains every setting from `configs/puma.yaml` with 1000 epochs. It reuses `policy_puma_bent` as its base run
and `policy_puma_tuned` as its tuned run.

**4. Evaluation**

```bash
python student/tools/data/make_starts.py --dataset-only   # writes student/starts.json as datasets/eval_starts
python student/tools/evaluation/eval_offline.py           # -> results/offline/
rby1-sim                                                  # in another terminal
python student/tools/evaluation/eval_sim.py               # -> results/sim/ (108 starts per policy)
python student/tools/evaluation/sim_collisions.py         # -> results/sim/collisions.md
```

By default, the evaluation scripts run the four checkpoints above: `best.pt` for each, except sNMODE, which uses
`epoch_1000.pt`. To evaluate other checkpoints, use `--policy name=path.pt`. To watch a single start:
`python scripts/run_policy.py --checkpoint <policy.pt> --dataset datasets/eval_starts --demo <k>`.

**5. Figures** (after the steps above; each writes to `results/`). `make_video.py` first needs a simulator run of each
policy from demos 2 and 11:
`python scripts/run_policy.py --checkpoint <policy.pt> --demo 2 --duration 25 --no-wait --no-panel`.

```bash
python student/tools/visualization/plot_bent_dataset.py
python student/tools/visualization/plot_eval_starts.py
python student/tools/visualization/plot_example_start.py --start 761
python student/tools/visualization/plot_dtw.py
python student/tools/visualization/make_video.py
```
