# Adapted from the sNMODE code of David Boetius and Abdelrahman Abdelnaby, Copyright (c) 2025, MIT License
import torch
import torch.nn.functional as F
from torch import nn

from .geometry import distance
from .networks import ICNN, InvertibleMLP


def rehu(x, d=1.0):
    """Smoothed ReLU of Manek and Kolter (2019), snmode/models/activation_functions.py."""
    y = F.relu(x)
    return torch.where(y <= d, y.square() / (2 * d), y - d / 2)


class MKLyapunovFunction(nn.Module):
    """V(x) = rehu(C(F(x)) - C(F(x0))) + eps d(x, x0)^2."""

    def __init__(self, input_dim=7, hidden_dim=100, hidden_layers=3, eps=0.01, d=1.0):
        super().__init__()
        self.func = nn.Sequential(InvertibleMLP(input_dim, hidden_dim, hidden_layers), ICNN(input_dim, 1, hidden_dim, hidden_layers))
        self.eps, self.d = eps, d

    def forward(self, x, x0):
        y1 = rehu(self.func(x) - self.func(x0[None]), self.d).squeeze(-1)
        return y1 + self.eps * distance(x, x0.expand_as(x)).square()


def lyapunov_loss(v_x, alpha, ts):
    """V(x(t)) <= V(x(0)) exp(-alpha t) along trajectories (snmode/train.py)."""
    decay = v_x[:, :1] * torch.exp(-alpha * ts)[None]
    return torch.clamp(v_x - decay, min=0.0).mean()
