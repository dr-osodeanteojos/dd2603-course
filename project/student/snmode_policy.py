"""
sNMODE (Boetius, Abdelnaby et al., "Stable Robot Motions on Manifolds: Learning Lyapunov-Constrained Neural Manifold
ODEs", arXiv 2510.05707) on the course's policy interface, for the pose in R3 x S3.

Pieces copied from the authors' code (snmode/models/{base,invertible,icnn,activation_functions,lyapunov}.py,
snmode/manifolds/{hypersphere,product,ops}.py, snmode/train.py), condensed; changes are marked # ADAPTED.
Copyright (c) 2025 David Boetius and Abdelrahman Abdelnaby, MIT License (as declared in their pyproject.toml).

    f(x) = g(x) - G relu(G.g(x) + alpha V(x)) / |G|^2,   G = dV/d[v, w]
    g: an MLP, zero at the goal.  V(x) = rehu(C(F(x)) - C(F(goal))) + eps d(x, goal)^2, F invertible, C convex.

Training, inside loss() (the course calls it ~31 times per epoch), in three stages by share of the calls:
    1. g: regression on the course's (x, y) and rollouts of g along demo windows
    2. V: V must decay as exp(-alpha t) along demo windows and g's rollouts (g frozen)
    3. f: rollouts of the projected field along demo windows (V frozen)
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rbylearn.learning.policies import feature_slices

""" Settings (sNMODE's RoboTasks parameters where they apply) """
hidden_dim: int = 100  # g, F and C: hidden units per layer
hidden_layers: int = 3  # g, F and C: hidden layers
exp_stability_rate: float = 0.1  # alpha (1/s): V decays at least as exp(-alpha t)
lyapunov_eps: float = 0.01  # eps in V
rehu_d: float = 1.0  # d of the smoothed ReLU in V
window_size: int = 20  # poses per demo window (sNMODE's multiple-shooting segment)
window_batch: int = 128  # demo windows per loss() call
stage_shares: tuple = (0.5, 0.2, 0.3)  # share of the training's loss() calls for stages 1, 2 and 3
discrete_safeguard: bool = True  # at prediction: shorten [v, w] until the real 0.05 s step decreases V (not in sNMODE)
sign_invariant_v: bool = True  # V = min over q and -q, so it does not jump where the course flips q (not in sNMODE)
projection_floor: float = 1e-12  # floor of |grad V|^2 in the projection (sNMODE: 1e-6, too large for our V's scale)

POSE = "left.ee.pose"
VELOCITY = "left.commands.arm.ee.velocity"
GRIPPER = "left.commands.gripper"


# ----------------------------------------------------------------------------------------------- data
def course_data(window):
    """The training demos as the course preprocesses them, cut into windows; goal, scales, dt and how many loss()
    calls the training makes (as in puma_policy.py)."""
    from rbylearn.project import load_project
    from rbylearn.learning.data import load_dataset
    from rbylearn.learning.training import demo_split, vision_steps_for
    from rbylearn.preprocessing import Pipeline
    from rbylearn.preprocessing.steps import Normalize

    config = load_project()
    steps = vision_steps_for(config["preprocessing"]["steps"], config["policy"]["input_features"])
    episodes = load_dataset(config["dataset"], features=config.get("dataset_features"))
    sources = [e["meta"].get("source_demo", i) for i, e in enumerate(episodes)]
    split = demo_split(sources, config["preprocessing"], config.get("training", {}).get("seed", 0), config["dataset"])
    pipeline = Pipeline.from_config(steps)
    train = pipeline.process_dataset([episodes[i] for i in split["training"]], fit=True)
    scales = {f: s.scale[f] for s in pipeline.steps if isinstance(s, Normalize) for f in s.scale}

    demos = []
    for e in train:  # without the noisy copies corrective_noise appends (where the timestamps jump back)
        jumps = np.flatnonzero(np.diff(e[POSE + ".timestamps"]) < 0)
        demos.append(e[POSE][:jumps[0] + 1 if len(jumps) else len(e[POSE])])
    goal = np.mean([d[-1] for d in demos], axis=0)
    goal[3:] /= np.linalg.norm(goal[3:])
    windows = np.concatenate([np.stack([d[k:k + window] for k in range(len(d) - window + 1)]) for d in demos])

    training = config.get("training", {})
    calls = training.get("epochs", 200) * math.ceil(sum(len(e[POSE]) for e in train) / training.get("batch_size", 256))
    return {"windows": windows.astype(np.float32), "goal": goal.astype(np.float32),
            "pos_scale": scales[POSE][:3].astype(np.float32), "vel_scale": scales[VELOCITY].astype(np.float32),
            "dt": config["policy"]["dt"], "calls": calls}


# ----------------------------------------------------------------------------------------------- manifold R3 x S3
def project_to_manifold(x):
    """Unit quaternion with qw >= 0, as the course's quaternion_sign step keeps them."""
    q = x[:, 3:7] / x[:, 3:7].norm(dim=1, keepdim=True)
    return torch.cat([x[:, :3], q * torch.where(q[:, :1] < 0, -1.0, 1.0)], dim=1)


def quaternion_product(a, b):
    aw, av, bw, bv = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    return torch.cat([aw * bw - (av * bv).sum(1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=1)], dim=1)


def arccos(x):
    """arccos with stable gradients (snmode/manifolds/ops.py)."""
    return torch.arccos(torch.clamp(x, -1.0 + 1e-6, 1.0 - 1e-6))


def distance(x, y):
    """Product distance of R3 x S3 (snmode/manifolds/product.py, euclidean.py, hypersphere.py)."""
    return torch.sqrt((x[:, :3] - y[:, :3]).square().sum(1) + arccos((x[:, 3:7] * y[:, 3:7]).sum(1)).square() + 1e-12)


# ----------------------------------------------------------------------------------------------- networks
class MLP(nn.Module):
    """snmode/models/base.py (one input)."""

    def __init__(self, input_dim, output_dim, hidden_dim=100, hidden_layers=3, activation_function=torch.tanh):
        super().__init__()
        self.act = activation_function
        self.layers = nn.ModuleList([nn.Linear(input_dim, hidden_dim)] +
                                    [nn.Linear(hidden_dim, hidden_dim) for _ in range(hidden_layers - 1)])
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        for layer in self.layers:
            x = self.act(layer(x))
        return self.output_layer(x)


class InvertibleMLP(nn.Module):
    """Reversible residual block (Gomez et al. 2017): f(x1, x2) = (x1 + f1(x2), x2 + f2(x1 + f1(x2)))
    (snmode/models/invertible.py)."""

    def __init__(self, input_dim, hidden_dim=100, hidden_layers=3, activation_function=F.elu):
        super().__init__()
        self.in_dim1 = input_dim // 2
        in_dim2 = input_dim - self.in_dim1
        self.map1 = MLP(in_dim2, self.in_dim1, hidden_dim, hidden_layers, activation_function)
        self.map2 = MLP(self.in_dim1, in_dim2, hidden_dim, hidden_layers, activation_function)

    def forward(self, x):
        x1, x2 = x[..., :self.in_dim1], x[..., self.in_dim1:]
        y1 = x1 + self.map1(x2)
        return torch.cat([y1, x2 + self.map2(y1)], dim=-1)

    def inverse(self, y):
        y1, y2 = y[..., :self.in_dim1], y[..., self.in_dim1:]
        x2 = y2 - self.map2(y1)
        return torch.cat([y1 - self.map1(x2), x2], dim=-1)


class ICNNLayer(nn.Module):
    """snmode/models/icnn.py."""

    def __init__(self, in_features, out_features, input_dim):
        super().__init__()
        self.input_linear = nn.Linear(input_dim, out_features)
        self.prev_layer_weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.scale = in_features
        nn.init.kaiming_uniform_(self.prev_layer_weight, a=math.sqrt(5))

    def forward(self, x, z):
        return self.input_linear(x) + F.linear(z, F.softplus(self.prev_layer_weight)) / self.scale


class ICNN(nn.Module):
    """Input-convex neural network (Amos et al. 2017), snmode/models/icnn.py."""

    def __init__(self, input_dim, output_dim, hidden_dim=100, hidden_layers=3):
        super().__init__()
        self.first_layer = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList([ICNNLayer(hidden_dim, hidden_dim, input_dim) for _ in range(hidden_layers - 1)])
        self.output_layer = ICNNLayer(hidden_dim, output_dim, input_dim)

    def forward(self, x):
        z = F.leaky_relu(self.first_layer(x), 0.05)
        for layer in self.hidden_layers:
            z = F.leaky_relu(layer(x, z), 0.05)
        return self.output_layer(x, z)


def rehu(x, d=1.0):
    """Smoothed ReLU of Manek and Kolter (2019), snmode/models/activation_functions.py."""
    y = F.relu(x)
    return torch.where(y <= d, y.square() / (2 * d), y - d / 2)


class MKLyapunovFunction(nn.Module):
    """V(x) = rehu(C(F(x)) - C(F(x0))) + eps d(x, x0)^2 (snmode/models/lyapunov.py: MKLyapunovFunction and
    PositiveDefinite)."""

    def __init__(self, input_dim=7, hidden_dim=100, hidden_layers=3, eps=0.01, d=1.0, sign_invariant=True):
        super().__init__()
        self.func = nn.Sequential(InvertibleMLP(input_dim, hidden_dim, hidden_layers), ICNN(input_dim, 1, hidden_dim, hidden_layers))
        self.eps, self.d, self.sign_invariant = eps, d, sign_invariant

    def forward(self, x, x0):  # ADAPTED: the goal x0 is an argument (a buffer of the policy, set from the demos)
        # ADAPTED: min over q and -q (the same rotation), so V does not jump where the course flips q to keep qw >= 0
        if not self.sign_invariant:
            return self.branch(x, x0)
        flipped = torch.cat([x[:, :3], -x[:, 3:7]], 1)
        return torch.minimum(self.branch(x, x0), self.branch(flipped, x0))

    def branch(self, x, x0):
        y1 = rehu(self.func(x) - self.func(x0[None]), self.d).squeeze(-1)
        return y1 + self.eps * distance(x, x0.expand_as(x)).square()


def lyapunov_loss(v_x, alpha, ts):
    """V(x(t)) <= V(x(0)) exp(-alpha t) along trajectories (snmode/train.py)."""
    decay = v_x[:, :1] * torch.exp(-alpha * ts)[None]
    return torch.clamp(v_x - decay, min=0.0).mean()


# ----------------------------------------------------------------------------------------------- policy
class MyPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, features=None, exp_stability_rate: float = exp_stability_rate,
                 window_size: int = window_size, stage_shares: tuple = stage_shares,
                 discrete_safeguard: bool = discrete_safeguard, sign_invariant_v: bool = sign_invariant_v,
                 projection_floor: float = projection_floor):
        super().__init__()
        self.slices = feature_slices(features) if features else {}
        self.config = {"exp_stability_rate": exp_stability_rate, "window_size": window_size, "stage_shares": list(stage_shares),
                       "discrete_safeguard": discrete_safeguard, "sign_invariant_v": sign_invariant_v,
                       "projection_floor": projection_floor}
        self.discrete_safeguard, self.projection_floor = discrete_safeguard, projection_floor
        self.alpha, self.window_size, self.stage_shares = exp_stability_rate, window_size, tuple(stage_shares)

        # ADAPTED: g outputs the course's normalised [v, w] (6) and the gripper, instead of a 7-D ambient derivative
        # projected to the tangent space (ToTangent): [v, w] is already a tangent vector of R3 x S3
        self.g = MLP(7, output_dim, hidden_dim, hidden_layers)
        self.V = MKLyapunovFunction(7, hidden_dim, hidden_layers, lyapunov_eps, rehu_d, sign_invariant_v)

        self.register_buffer("goal", torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
        self.register_buffer("pos_scale", torch.ones(3))
        self.register_buffer("vel_scale", torch.ones(6))
        self.register_buffer("dt", torch.tensor(0.05))
        self.windows, self.calls, self.n_calls = None, 0, 1
        self.to("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def device(self):
        return self.goal.device

    def pose(self, x):
        x = x[..., self.slices[POSE]] if POSE in self.slices else x[..., :7]
        return project_to_manifold(x.to(self.device))

    def base(self, x):
        """g(x) - g(goal) on [v, w] (ZeroAt: the goal is a rest point); the gripper as g gives it."""
        out = self.g(x)
        return torch.cat([out[:, :6] - self.g(self.goal[None])[:, :6], out[:, 6:]], dim=1)

    def lie_gradient(self, x, create_graph=False):
        """V(x) and G = dV/d[v, w]: how fast V changes per unit of the normalised [v, w].
        ADAPTED: sNMODE takes the manifold gradient of V and its inner product with the 7-D derivative; here the
        derivative is written in [v, w]: d position/dt = v vel_scale / pos_scale, dq/dt = 1/2 (0, w vel_scale) * q."""
        with torch.enable_grad():
            if not create_graph or not x.requires_grad:
                x = x.detach().requires_grad_(True)
            v_x = self.V(x, self.goal)
            grad = torch.autograd.grad(v_x.sum(), x, create_graph=create_graph)[0]
        g_p, g0, gv = grad[:, :3], grad[:, 3:4], grad[:, 4:7]
        qw, qv = x[:, 3:4], x[:, 4:7]
        G_v = g_p * self.vel_scale[:3] / self.pos_scale
        G_w = 0.5 * self.vel_scale[3:] * (-g0 * qv + qw * gv + torch.cross(qv, gv, dim=1))
        return v_x, torch.cat([G_v, G_w], dim=1)

    def output(self, x, create_graph=False):
        """The projected field f (LyapunovProjection, snmode/models/lyapunov.py) and the gripper."""
        out = self.base(x)
        u = out[:, :6]
        v_x, G = self.lie_gradient(x, create_graph)
        denom = G.square().sum(1, keepdim=True).clamp(min=self.projection_floor)
        u = u - G * F.relu((G * u).sum(1, keepdim=True) + self.alpha * v_x[:, None]) / denom
        return torch.cat([u, out[:, 6:]], dim=1)

    def safeguard(self, x, out, halvings=10):
        """ADAPTED (our addition): the projection holds in continuous time; over one real step of dt V can still rise
        where it curves. Backtracking: the step's fraction s halves until V(x_next) <= V(x) exp(-alpha s dt / 2), with
        [v, w] first scaled into [-1, 1] (the course's pipeline clips it there; scaling keeps the direction, clipping
        each number would not). Still failing after `halvings`: no motion."""
        u = out[:, :6] / out[:, :6].abs().amax(1, keepdim=True).clamp(min=1.0)
        v0 = self.V(x, self.goal)
        s = torch.ones_like(v0)
        for _ in range(halvings + 1):
            v1 = self.V(self.step(x, s[:, None] * u), self.goal)
            bad = (v1 > v0 * torch.exp(-0.5 * self.alpha * s * self.dt)) & (v0 > 1e-10)
            if not bad.any():
                break
            s = torch.where(bad, s / 2, s)
        s = torch.where(bad, torch.zeros_like(s), s)
        return torch.cat([s[:, None] * u, out[:, 6:]], dim=1)

    def step(self, x, u):
        """One Euler step of dt on R3 x S3 for the normalised [v, w] u (as puma_policy.py's integrate_1st_order)."""
        p = x[:, :3] + u[:, :3] * self.vel_scale[:3] / self.pos_scale * self.dt
        w = u[:, 3:6] * self.vel_scale[3:] * self.dt
        t = 0.5 * quaternion_product(torch.cat([torch.zeros_like(w[:, :1]), w], dim=1), x[:, 3:7])
        n = t.norm(dim=1, keepdim=True)
        q = torch.cos(n) * x[:, 3:7] + torch.sinc(n / torch.pi) * t
        return project_to_manifold(torch.cat([p, q], dim=1))

    def rollout(self, x0, field, steps):
        xs = [x0]
        for _ in range(steps - 1):
            xs.append(self.step(xs[-1], field(xs[-1])[:, :6]))
        return torch.stack(xs, dim=1)  # (batch, steps, 7)

    def demo_windows(self):
        idx = torch.randint(len(self.windows), (window_batch,), device=self.device)
        return self.windows[idx]  # (batch, window, 7)

    def trajectory_loss(self, field):
        """manifold_mse of a rollout along demo windows (snmode/train.py's nmode_epoch, one shot per window)."""
        demo = self.demo_windows()
        pred = self.rollout(demo[:, 0], field, self.window_size)
        return distance(pred.flatten(0, 1), demo.flatten(0, 1)).square().mean()

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.windows is None:
            data = course_data(self.window_size)
            self.windows = torch.as_tensor(data["windows"], device=self.device)
            for name in ("goal", "pos_scale", "vel_scale", "dt"):
                getattr(self, name).copy_(torch.as_tensor(data[name]))
            self.n_calls = data["calls"]
        x, y = self.pose(x), y.to(self.device)
        if not self.training:  # validation: the projected field's error on the course's labels
            return F.mse_loss(self.output(x), y)

        share = self.calls / self.n_calls
        self.calls += 1
        s1, s2, _ = self.stage_shares
        if share < s1:  # 1. g
            return F.mse_loss(self.base(x), y) + self.trajectory_loss(self.base)
        if share < s1 + s2:  # 2. V, on demo windows and g's rollouts from the same starts
            demo = self.demo_windows()
            with torch.no_grad():
                pred = self.rollout(demo[:, 0], self.base, self.window_size)
            xs = torch.cat([demo, pred])
            v_x = self.V(xs.flatten(0, 1), self.goal).reshape(xs.shape[:2])
            ts = torch.arange(self.window_size, device=self.device) * self.dt
            return lyapunov_loss(v_x, self.alpha, ts)
        # 3. f; ADAPTED: V stays as stage 2 left it (sNMODE fine-tunes both), so stage 3 cannot weaken it
        self.V.requires_grad_(False)
        out = self.output(x, create_graph=True)
        return F.mse_loss(out[:, 6:], y[:, 6:]) + self.trajectory_loss(lambda z: self.output(z, create_graph=True))

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_t = self.pose(torch.as_tensor(x, dtype=torch.float32)[None])
        out = self.output(x_t).detach()
        return (self.safeguard(x_t, out) if self.discrete_safeguard else out).detach()[0].cpu().numpy()
