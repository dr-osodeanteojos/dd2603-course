# sNMODE

Our policy, [`../snmode_policy.py`](../snmode_policy.py), adapts **sNMODE** (Boetius, Abdelnaby et al., *Stable Robot
Motions on Manifolds: Learning Lyapunov-Constrained Neural Manifold ODEs*, arXiv:2510.05707, 2025) to the course's
policy interface. The authors' code is MIT licensed (Copyright (c) 2025 David Boetius and Abdelrahman Abdelnaby).

The field is (Eq. 4 of the paper)

$$
f(x) = g(x) - \nabla_x^{\mathcal{M}} V(x) \frac{\operatorname{ReLU}(\mathcal{L}_g V(x) + \alpha V(x))}{\|\nabla_x^{\mathcal{M}} V(x)\|_x^2}
$$

where $\nabla_x^{\mathcal{M}} V(x)$ is the Riemannian gradient of $V$ on the manifold $\mathcal{M}$ and
$\mathcal{L}_g V(x) = \langle \nabla_x^{\mathcal{M}} V(x), g(x) \rangle_x$ is the Lie derivative of $V$ along $g$. Its parts:
- $g(x) = \operatorname{projt}_x(h(x) - h(x_e))$, with $h$ an MLP, so $g(x_e) = 0$ (Eq. 2);
- $V(x) = \sigma(C(F(x)) - C(F(x_e))) + \varepsilon d_{\mathcal{M}}(x, x_e)^2$, where $F$ is invertible, $C$ is convex and $\sigma$ is a smoothed ReLU (Eq. 3).

So $\mathcal{L}_f V(x) \le -\alpha V(x)$: $V$ decreases at least as $e^{-\alpha t}$ in continuous time.

## Files

| File | Contents | From the authors' code |
| --- | --- | --- |
| `data.py` | `course_data`: demo windows, goal, scales and the number of training calls | (ours) |
| `geometry.py` | `project_to_manifold`, `quaternion_product`, the R³ × S³ `distance` | `manifolds/` |
| `networks.py` | `MLP`, `InvertibleMLP`, `ICNN` | `models/base.py`, `invertible.py`, `icnn.py` |
| `lyapunov.py` | `MKLyapunovFunction` (V), `rehu`, `lyapunov_loss` | `models/lyapunov.py`, `activation_functions.py`, `train.py` |
| `../snmode_policy.py` | `MyPolicy`: the projection, rollouts, the three training stages, `loss()` and `predict()` | `models/lyapunov.py`, `train.py` |

## What we changed

| Change | Original | Ours |
| --- | --- | --- |
| **Velocity** | 7-D ambient derivative projected to the tangent space | The course's normalised `[v, w]`; $\nabla_x^{\mathcal{M}} V$ is written in `[v, w]` (`MyPolicy.lie_gradient`) |
| **Goal** | Stored inside the Lyapunov module | An argument of V, set from the demos (mean of the training demos' last poses) |
| **Gripper** | None | Extra output of g, learnt by regression |
| **Training** | Its own training loop | Inside the course's `loss()`. Stages by share of the calls: $g$ (50%), $V$ (20%), the projected field $f$ (30%) |
| **Stage 3** | Fine-tunes g and V | V is frozen, so stage 3 cannot weaken it |
| **Data** | Its own datasets | The course's preprocessing and split (`data.py`) |
