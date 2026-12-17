# PUMA
Our policy, [`../puma_policy.py`](../puma_policy.py), is a rewrite of **PUMA: Deep Metric Imitation Learning for
Stable Motion Primitives** (Pérez-Dattari, Della Santina and Kober, 2024) for the course's policy interface. It
follows the original repository,
[rperezdattari/PUMA-Deep-Metric-IL-for-Stable-Motion-Primitives](https://github.com/rperezdattari/PUMA-Deep-Metric-IL-for-Stable-Motion-Primitives).

## Files

| File | Contents |
| --- | --- |
| `data.py` | `course_data`: demo windows, goal and scales from the course's preprocessing |
| `geometry.py` | Operations on R³ × S³: `project_to_manifold`, `quaternion_product`, `exp_map_sphere`, `rotate` |
| `dynamical_system.py` | `DynamicalSystem`: rollout of the learned field |
| `ranking_losses.py` | The triplet losses, unchanged from PUMA |
| `../puma_policy.py` | `MyPolicy`: the encoder and decoder, PUMA's losses, `loss()` and `predict()` |

## What stays as in the original

- **Networks:** encoder ψ (pose → latent) and decoder φ (latent → velocity), with the same layers, LayerNorms and GELU.
  In `puma_policy.py`: `MyPolicy.encoder` and `MyPolicy.decoder_dx`.
- **Losses:**
  - imitation, along windows of the demos;
  - triplet stability, where each step must bring the latent state closer to the latent goal;
  - boundary (position only on R³ × S³).

  In `puma_policy.py`: `imitation_loss`, `triplet_stability_loss` and `boundary_constrain_loss`.
- **Sampling:** random demo windows for imitation, and uniform states for stability. In `puma_policy.py`: `demo_sample` and
  `loss`.
- **Hyperparameters:** those of the original `params/1st_order_R3S3_ABB.py`, at the top of `puma_policy.py`.

## What we changed, and where

| Change | Original | Ours |
| --- | --- | --- |
| **Data and normalisation** | PUMA's own loading and normalisation | The course's preprocessing and split, cut into windows (`data.py`) |
| **Goal** | Given by PUMA's data preprocessing | Mean of the training demos' last poses; the demos are bent to end there (`tools/data/make_bent_dataset.py`) |
| **Velocity** | Derivative of the 7 pose numbers | The course's normalised `[v, w]` (6 numbers) (`dynamical_system.py`) |
| **Rotation update** | Exponential map with the 7-D derivative | R ← exp(w dt) R, as the course's `frame_to_command` (`geometry.rotate`, `dynamical_system.py`) |
| **Gripper** | None | Extra decoder output, learnt by regression at noisy demo poses, inside the imitation loss (`MyPolicy.imitation_loss`) |
| **Training loop** | PUMA's `train.py`, its optimiser and evaluation | The course's trainer, which calls `MyPolicy.loss()`; `predict()` gives the velocity on the robot |
| **Settings** | A params file | Arguments of `MyPolicy`, set in the config files (`configs/`), as varied by the sensitivity analysis |
| **Simplifications** | Second-order systems, several motions, other manifolds | Only first-order, single-goal motion on R³ × S³ |

## Citation

```bibtex
@article{PerezDattari2024AISY,
  author  = {P\'{e}rez-Dattari, Rodrigo AND Della Santina, Cosimo AND Kober, Jens},
  journal = {Advanced Intelligent Systems},
  title   = {PUMA: Deep Metric Imitation Learning for Stable Motion Primitives},
  year    = {2024},
}
```
