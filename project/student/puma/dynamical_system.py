import torch

from .geometry import project_to_manifold, rotate


class DynamicalSystem:
    """Rollout of the learned field on R3 x S3."""

    def __init__(self, x_init, model, delta_t, pos_scale, vel_scale):
        self.model, self.delta_t, self.pos_scale, self.vel_scale = model, delta_t, pos_scale, vel_scale
        self.x_t_d = project_to_manifold(x_init)
        self.y_t = self.model.encoder(self.x_t_d)

    def integrate_1st_order(self, x_t, vel_t_d):
        """One step of dt, as the course's frame_to_command: position + v dt, rotation exp(w dt) R."""
        vel_t_d_trans = vel_t_d[:, :3] / self.pos_scale
        x_t_d_trans = x_t[:, :3] + vel_t_d_trans * self.delta_t
        x_t_d_rot = rotate(x_t[:, 3:7], vel_t_d[:, 3:6] * self.delta_t)
        x_t_d = project_to_manifold(torch.cat([x_t_d_trans, x_t_d_rot], dim=1))
        return x_t_d, torch.cat([vel_t_d_trans, vel_t_d[:, 3:6]], dim=1)

    def transition(self, x_t=None):
        """One step from x_t (default: the previous step's result)."""
        if x_t is None:
            x_t = self.x_t_d
        self.y_t = self.model.encoder(x_t)
        velocity = self.model.decoder_dx(self.y_t)[:, :6] * self.vel_scale
        self.x_t_d, vel_t_d = self.integrate_1st_order(x_t, velocity)
        return {"desired state": self.x_t_d, "desired velocity": vel_t_d, "latent state": self.y_t}
