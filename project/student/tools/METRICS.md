# Evaluation metrics

How we compare policies (velocity baseline, PUMA (two variants), later sNMODE), and the sensitivity analysis.

## Starts

All starts are fixed, saved once, and the same for every policy.

- **Demo starts (15):** each demo's own first pose. Only for DTW.
- **Perturbed starts (grid):** demo starts moved by a distance and turned by an angle. Only poses the robot can take:
  joint angles within the limits, no self-collision, in the workspace, above the table. They come from a large pool of
  such poses (`reachable.py`), with their joint angles, so the simulator puts the robot there directly.

| Distance from the demo start | Rotation from the demo start |
| --- | --- |
| 0-10, 10-20, 20-40, 40-60, 60-100 cm | 0-30, 30-60, 60-120, 120-180 deg |

- **Offline:** every cell of the grid (5 x 4 = 20), 50 starts each: 1000 starts, about 1.5 min per policy.
- **Simulator:** a coarse 3 x 3 version (near 0-20 / mid 20-40 / far 40-100 cm, by small 0-30 / medium 30-120 /
  large 120-180 deg), 4 starts per cell, as different as possible, taken from the offline starts: 36 runs, about
  15 min per policy.

Offline = the policy's velocities integrated exactly (no robot): tests the learned field. Simulator = the robot runs
the policy (controller, joint limits, safety stops, physics, the rod's fall): tests the task.

## Metrics

| Type | Metric | Where | Definition |
| --- | --- | --- | --- |
| Task | Rod inside | simulator | The course's test on the rod's final pose (rod tip inside the container). Failed runs with their reason. |
| Imitation | DTW | offline | Path distance to the validation demo, from its start, with time aligned (a slower or faster rollout is not penalised). |
| Stability | Converged | both | Offline: ends inside the region of convergence, 1 cm and 5 deg around the goal, and has stopped moving, within 60 s. Simulator: entered the region and stayed in it until the run ended (no stopped test: the run ends 3 s after the gripper opens, often before the hand has settled). |
| Stability | Convergence time | both | Time until it enters the region and stays: median and max. |
| Stability | Violation free | offline | Share of starts whose latent distance to the goal never grows on a step outside the region (PUMA's stability condition held all the way; 100% by construction with a hard constraint). |
| Stability | Mean violation rate | offline | Per start, the share of its steps outside the region where the latent distance grows; averaged over the starts. |

Each metric is reported per grid cell. Offline, converged also means the rod is inside (the goal pose passes the
course's test). In the simulator, converged but rod not inside points to the task (release, fall); converged offline
but not in the simulator points to the robot (joint limits, safety stops). Collisions are not a metric: they show up
as failed simulator runs.

## Sensitivity analysis

Two PUMA variants, compared on every setting:

- **Spherical** (PUMA's original): the stability loss measures the latent distance to the goal as an angle.
- **Euclidean** (modified): the same loss with the straight-line latent distance.

For each variant, one parameter at a time from the base setting (imitation weight 1.5, gripper on, the values in bold below), 3 values each: 9 runs per variant, 18 in all (about
5 h of training). Offline metrics only, at `best_bent.pt` (see below). The simulator only for the final policies.

| Parameter | Values (base in bold) |
| --- | --- |
| Triplet margin | **1e-8**, 1e-4, 1e-2 |
| Stability loss weight | 0.1, **1**, 10 |
| Latent size | 6, 64, **300** |
| Imitation window | 5, **15**, 30 |

## Notes

- The goal is the mean of the 13 training demos' last poses.
- **Bent demos** (the dataset `datasets/insertion_fixed_container_pose_bent`, made by `make_bent_dataset.py`): the
  demos bent to end at the goal (at most 3.4 cm and 26 deg for the training demos, at the end), for every policy trained on
  it (PUMA and the baseline). The original dataset is unchanged. To confirm with the TAs.
- The course picks `best.pt` against the validation demos' own (unbent) ends. Our script validates against the bent
  validation demos and picks `best_bent.pt`.
