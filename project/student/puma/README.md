# PUMA, adapted to the RB-Y1 insertion task

This folder holds an adapted copy of **PUMA: Deep Metric Imitation Learning for Stable Motion Primitives**
(Pérez-Dattari, Della Santina and Kober, 2024). We use it to learn a stable motion policy with soft
stability constraints (a triplet loss) for the course's insertion task (`datasets/insertion_fixed_container_pose`).

- **Source:** [rperezdattari/PUMA-Deep-Metric-IL-for-Stable-Motion-Primitives](https://github.com/rperezdattari/PUMA-Deep-Metric-IL-for-Stable-Motion-Primitives), commit `0d30678`
- **License:** MIT, see [`LICENSE`](LICENSE) (copied from the original repository)

## What we copied

| File | Contents |
| --- | --- |
| `agent/neural_network.py` | Encoder ψ (state → latent) and decoder φ (latent → velocity) |
| `agent/dynamical_system.py` | Rollout of the learned system ẋ = φ(ψ(x)), including integration on R³ × S³ |
| `agent/stable_imitation.py` | PUMA's losses: imitation, triplet stability and boundary |
| `agent/utils/dynamical_system_operations.py` | Normalisation, Euler integration and the sphere's exponential map |
| `agent/utils/ranking_losses.py` | Triplet losses (Euclidean and great-circle distance) |
| `params/1st_order_R3S3_ABB.py` | PUMA's hyperparameters for first-order motions on R³ × S³ (position + quaternion) |

## What we left out

The course code already handles the data, training and evaluation, so we did not copy PUMA's own versions
of these: `train.py`, `simulate_ds.py`, `test.py`, `initializer.py`, `run_optuna.py`, `data_preprocessing/`,
`datasets/`, `evaluation/`, `hyperparam_optimization/` and `tools/`. We also left out the params files for
other tasks: second-order systems, 2-D, 3-D, S² and S³ motions, and the hammer dataset.

## Citation

```bibtex
@article{PerezDattari2024AISY,
  author  = {P\'{e}rez-Dattari, Rodrigo AND Della Santina, Cosimo AND Kober, Jens},
  journal = {Advanced Intelligent Systems},
  title   = {PUMA: Deep Metric Imitation Learning for Stable Motion Primitives},
  year    = {2024},
  note    = {Accepted},
}
```
