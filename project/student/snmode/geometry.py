# Adapted from the sNMODE code of David Boetius and Abdelrahman Abdelnaby, Copyright (c) 2025, MIT License
import torch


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
