# Adapted from the sNMODE code of David Boetius and Abdelrahman Abdelnaby, Copyright (c) 2025, MIT License
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rbylearn.learning.policies import feature_slices
from snmode.data import POSE, course_data
from snmode.geometry import distance, project_to_manifold, quaternion_product
from snmode.lyapunov import MKLyapunovFunction, lyapunov_loss
from snmode.networks import MLP

""" Settings (sNMODE's RoboTasks parameters where they apply) """
hidden_dim: int = 100
hidden_layers: int = 3
exp_stability_rate: float = 0.1
lyapunov_eps: float = 0.01
rehu_d: float = 1.0
window_size: int = 20
window_batch: int = 128
stage_shares: tuple = (0.5, 0.2, 0.3)


class MyPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, features=None, exp_stability_rate: float = exp_stability_rate,
                 window_size: int = window_size, stage_shares: tuple = stage_shares):
        super().__init__()
        self.slices = feature_slices(features) if features else {}
        self.config = {"exp_stability_rate": exp_stability_rate, "window_size": window_size, "stage_shares": list(stage_shares)}
        self.alpha, self.window_size, self.stage_shares = exp_stability_rate, window_size, tuple(stage_shares)

        self.g = MLP(7, output_dim, hidden_dim, hidden_layers)
        self.V = MKLyapunovFunction(7, hidden_dim, hidden_layers, lyapunov_eps, rehu_d)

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
        """V(x) and G = dV/d[v, w]."""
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
        denom = G.square().sum(1, keepdim=True).clamp(min=1e-6)
        u = u - G * F.relu((G * u).sum(1, keepdim=True) + self.alpha * v_x[:, None]) / denom
        return torch.cat([u, out[:, 6:]], dim=1)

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
        return torch.stack(xs, dim=1)

    def demo_windows(self):
        idx = torch.randint(len(self.windows), (window_batch,), device=self.device)
        return self.windows[idx]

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
        if not self.training:
            return F.mse_loss(self.output(x), y)

        share = self.calls / self.n_calls
        self.calls += 1
        s1, s2, _ = self.stage_shares
        if share < s1:
            return F.mse_loss(self.base(x), y) + self.trajectory_loss(self.base)
        if share < s1 + s2:
            demo = self.demo_windows()
            with torch.no_grad():
                pred = self.rollout(demo[:, 0], self.base, self.window_size)
            xs = torch.cat([demo, pred])
            v_x = self.V(xs.flatten(0, 1), self.goal).reshape(xs.shape[:2])
            ts = torch.arange(self.window_size, device=self.device) * self.dt
            return lyapunov_loss(v_x, self.alpha, ts)
        self.V.requires_grad_(False)
        out = self.output(x, create_graph=True)
        return F.mse_loss(out[:, 6:], y[:, 6:]) + self.trajectory_loss(lambda z: self.output(z, create_graph=True))

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_t = self.pose(torch.as_tensor(x, dtype=torch.float32)[None])
        return self.output(x_t).detach()[0].cpu().numpy()
