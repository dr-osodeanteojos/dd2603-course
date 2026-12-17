# Adapted from the sNMODE code of David Boetius and Abdelrahman Abdelnaby, Copyright (c) 2025, MIT License
import math

import torch
import torch.nn.functional as F
from torch import nn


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
    """Reversible residual block: f(x1, x2) = (x1 + f1(x2), x2 + f2(x1 + f1(x2)))."""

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
