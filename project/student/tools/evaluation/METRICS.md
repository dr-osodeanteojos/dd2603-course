# Evaluation metrics

How we compare the four policies (baseline MLP, PUMA, PUMA tuned, sNMODE).

## Starts

All starts are fixed in `student/starts.json` (made by `tools/data/make_starts.py`), the same for every policy.

- **Demo starts (15):** each demo's own first pose. Only for DTW.
- **Perturbed starts (1000):** demo starts moved by a distance and turned by an angle. Only poses the robot can take:
  joint angles within the limits, no collision, in the workspace, above the table.

| Distance from the demo start | Rotation from the demo start |
| --- | --- |
| 0-10, 10-20, 20-40, 40-60, 60-100 cm | 0-30, 30-60, 60-120, 120-180 deg |

- **Offline** (`eval_offline.py`): all 1000 starts (50 per cell), 60 s each. The policy's velocities are integrated as
  the course's `rollout()` does, without the robot: this tests the learned field.
- **Simulator** (`eval_sim.py`): 108 of them, 12 in each cell of a coarse 3 x 3 grid (0-20 / 20-40 / 40-100 cm by
  0-30 / 30-120 / 120-180 deg), 25 s each. The robot runs the policy (controller, joint limits, safety stops, physics,
  the rod's fall): this tests the task.

## Metrics

Region of convergence: 1 cm and 5 deg around the goal.

| Type | Metric | Where | Definition |
| --- | --- | --- | --- |
| Task | Rod inside | simulator | The course's test on the rod's final pose (rod tip inside the container). |
| Imitation | DTW | offline | Mean distance between the rollout and the demo from the same start, after aligning them in time (cm). |
| Stability | Converged | both | Offline: ends inside the region and has stopped moving, within 60 s. Simulator: enters the region and stays there until the run ends. |
| Stability | Convergence time | both | Time until it enters the region and stays: median and max. |
| Stability | Violation free | offline | Share of starts where the distance to the goal (PUMA: latent distance; sNMODE: V) never grows on a step outside the region. |
| Stability | Mean violation rate | offline | Per start, the share of its steps outside the region where that distance grows; averaged over the starts. |

Results are also given per cell. A run that is converged but whose rod is not inside points to the task (release,
fall); one that is converged offline but not in the simulator points to the robot (joint limits, safety stops).
Collisions and joint limits are not metrics: `sim_collisions.py` finds them in the simulator runs.

## Sensitivity analysis (PUMA)

`tools/experiments/sweep.py`: one parameter at a time from the base setting, 3 values each, offline metrics only.

| Parameter | Values (base in bold) |
| --- | --- |
| Triplet margin | **1e-8**, 1e-4, 1e-2 |
| Stability loss weight | 0.1, **1**, 10 |
| Latent size | 6, 64, **300** |
| Imitation window | 5, **15**, 30 |

PUMA tuned takes the best value of each: margin 1e-2, stability weight 10, latent size 64, window 15.

## Notes

- The goal is the mean of the 13 training demos' last poses (validation demos: 2 and 11).
- All policies train on the bent demos (`datasets/insertion_fixed_container_pose_bent`, made by
  `tools/data/make_bent_dataset.py`), which end exactly at the goal.
- Checkpoints: `best.pt` for the baseline and PUMA, `epoch_1000.pt` for sNMODE.
