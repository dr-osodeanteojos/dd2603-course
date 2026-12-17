import torch


def project_to_manifold(x):
    """Unit quaternion with qw >= 0 (as the course's quaternion_sign step)."""
    q = x[:, 3:7] / x[:, 3:7].norm(dim=1, keepdim=True)
    q = q * torch.where(q[:, :1] < 0, -1.0, 1.0)
    return torch.cat([x[:, :3], q], dim=1)


def quaternion_product(a, b):
    """Hamilton product of (batch, 4) quaternions [w, x, y, z]."""
    aw, av, bw, bv = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    return torch.cat([aw * bw - (av * bv).sum(1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=1)], dim=1)


def exp_map_sphere(p, v):
    """The sphere's exponential map at p of the tangent vector v."""
    v_norm = v.norm(dim=1, keepdim=True)
    return torch.cos(v_norm) * p + torch.sinc(v_norm / torch.pi) * v


def rotate(q, w):
    """exp(w) R as a quaternion: the rotation vector w (base frame) applied to q."""
    tangent = 0.5 * quaternion_product(torch.cat([torch.zeros_like(w[:, :1]), w], dim=1), q)
    return exp_map_sphere(q, tangent)
