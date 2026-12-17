import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from puma.data import course_data
from puma.dynamical_system import DynamicalSystem
from puma.geometry import project_to_manifold, rotate
from puma.ranking_losses import TripletAngleLoss, TripletLoss

""" Settings """
latent_space_dim: int = 300
neurons_hidden_layers: int = 300
batch_size: int = 300
triplet_type: str = "spherical"
triplet_margin: float = 1e-8
imitation_loss_weight: float = 1.5
stabilization_loss_weight: float = 1.0
boundary_loss_weight: float = 0.001
gripper_loss_weight: float = 1.0
gripper_noise_position_std: float = 0.01
gripper_noise_rotation_std_deg: float = 3.0
imitation_window_size: int = 15
stabilization_window_size: int = 2
decoder_input_norm: bool = True

MANIFOLD_DIM, STATE_DIM = 6, 7


class MyPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, features=None, latent_space_dim: int = latent_space_dim,
                 triplet_type: str = triplet_type, triplet_margin: float = triplet_margin,
                 imitation_loss_weight: float = imitation_loss_weight,
                 stabilization_loss_weight: float = stabilization_loss_weight,
                 imitation_window_size: int = imitation_window_size, decoder_input_norm: bool = decoder_input_norm,
                 **unused):  # settings older checkpoints saved (projection_alpha): ignored
        super().__init__()
        self.config = {"latent_space_dim": latent_space_dim, "triplet_type": triplet_type, "triplet_margin": triplet_margin,
                       "imitation_loss_weight": imitation_loss_weight,
                       "stabilization_loss_weight": stabilization_loss_weight,
                       "imitation_window_size": imitation_window_size, "decoder_input_norm": decoder_input_norm}
        self.imitation_window_size = imitation_window_size
        self.imitation_loss_weight = imitation_loss_weight
        self.stabilization_loss_weight = stabilization_loss_weight
        self.mse_loss = nn.MSELoss()
        if triplet_type == "euclidean":
            self.triplet_loss = TripletLoss(margin=triplet_margin)
        elif triplet_type == "spherical":
            self.triplet_loss = TripletAngleLoss(margin=triplet_margin)
        else:
            raise ValueError(f"triplet_type must be 'euclidean' or 'spherical', not {triplet_type!r}")

        self.activation = nn.GELU()
        self.encoder1 = nn.Linear(input_dim, neurons_hidden_layers)
        self.norm_e_1 = nn.LayerNorm(neurons_hidden_layers)
        self.encoder2 = nn.Linear(neurons_hidden_layers, neurons_hidden_layers)
        self.norm_e_2 = nn.LayerNorm(neurons_hidden_layers)
        self.encoder3 = nn.Linear(neurons_hidden_layers, latent_space_dim)
        self.norm_de_dx0 = nn.LayerNorm(latent_space_dim) if decoder_input_norm else nn.Identity()
        self.decoder1_dx = nn.Linear(latent_space_dim, neurons_hidden_layers)
        self.norm_de_dx1 = nn.LayerNorm(neurons_hidden_layers)
        self.decoder2_dx = nn.Linear(neurons_hidden_layers, neurons_hidden_layers)
        self.norm_de_dx2 = nn.LayerNorm(neurons_hidden_layers)
        self.decoder3_dx = nn.Linear(neurons_hidden_layers, output_dim)

        self.register_buffer("goal", torch.zeros(STATE_DIM))
        self.register_buffer("pos_scale", torch.ones(3))
        self.register_buffer("vel_scale", torch.ones(6))
        self.register_buffer("dt", torch.tensor(0.05))
        self.demonstrations_train = None
        self.to("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def device(self) -> torch.device:
        return self.encoder1.weight.device

    def encoder(self, x_t):
        """psi: pose -> latent state."""
        e_1 = self.activation(self.norm_e_1(self.encoder1(x_t.to(self.device))))
        e_2 = self.activation(self.norm_e_2(self.encoder2(e_1)))
        return self.activation(self.encoder3(e_2))

    def decoder_dx(self, y_t):
        """phi: latent state -> normalised [v, w] and gripper."""
        de_1 = self.activation(self.norm_de_dx1(self.decoder1_dx(self.norm_de_dx0(y_t))))
        de_2 = self.activation(self.norm_de_dx2(self.decoder2_dx(de_1)))
        return self.decoder3_dx(de_2)

    def update_goal_latent_space(self):
        return self.encoder(self.goal[None])

    def init_dynamical_system(self, initial_states):
        return DynamicalSystem(initial_states.to(self.device), self, self.dt, self.pos_scale, self.vel_scale)

    def corrective_noise(self, x):
        """The poses x (batch, 7) moved as the course's corrective_noise step moves them."""
        position = x[:, :3] + torch.randn_like(x[:, :3]) * gripper_noise_position_std / self.pos_scale
        w = torch.randn_like(x[:, :3]) * np.deg2rad(gripper_noise_rotation_std_deg)
        return project_to_manifold(torch.cat([position, rotate(x[:, 3:7], w)], dim=1))

    def imitation_loss(self, state_sample):
        """Rollout error along the demo windows, plus the gripper's regression error at noisy poses around them."""
        gripper_sample = state_sample[:, STATE_DIM:, 0]
        state_sample = state_sample[:, :STATE_DIM]
        dynamical_system = self.init_dynamical_system(state_sample[:, :, 0])

        gripper_error = 0
        if self.decoder3_dx.out_features > 6:
            x_noisy = self.corrective_noise(state_sample[:, :, 0].to(self.device))
            gripper_error = self.mse_loss(self.decoder_dx(self.encoder(x_noisy))[:, 6:], gripper_sample.to(self.device))

        error = 0
        for i in range(self.imitation_window_size - 1):
            x_t_d = dynamical_system.transition()["desired state"]
            error += self.mse_loss(x_t_d[:, :MANIFOLD_DIM], state_sample[:, :MANIFOLD_DIM, i + 1].to(self.device))
        error = error / (self.imitation_window_size - 1)
        return (error + gripper_loss_weight * gripper_error) * self.imitation_loss_weight

    def triplet_stability_loss(self, state_sample):
        """Each step must move the latent state closer to the latent goal than the step before."""
        dynamical_system = self.init_dynamical_system(state_sample)
        y_goal = self.update_goal_latent_space().expand(state_sample.shape[0], -1)
        cost = 0
        for i in range(stabilization_window_size):
            y_prev = dynamical_system.y_t
            y_t = dynamical_system.transition()["latent state"]
            if i > 0:
                cost += self.triplet_loss(y_goal, y_t, y_prev)
        return cost / (stabilization_window_size - 1) * self.stabilization_loss_weight

    def boundary_constrain_loss(self, state_sample):
        """Positions on a face of the normalised box must not move out of it."""
        selected_axis = torch.randint(low=0, high=STATE_DIM, size=[batch_size])
        selected_limit = torch.randint(low=0, high=2, size=[batch_size])
        limits = torch.FloatTensor([-1, 1])[selected_limit]
        state_sample[torch.arange(batch_size), selected_axis] = limits.to(self.device)

        transition = self.init_dynamical_system(state_sample).transition()
        x_t_d, dx_t_d = transition["desired state"], transition["desired velocity"]
        loss = 0
        for i in range(3):
            for limit, near in ((1, torch.abs(x_t_d[:, i] - 1) < 5e-2), (-1, torch.abs(x_t_d[:, i] + 1) < 5e-2)):
                outward = limit * dx_t_d[near][:, i]
                loss += F.relu(torch.cat([outward, torch.zeros(1, device=self.device)])).mean()
        return loss / (2 * STATE_DIM) * boundary_loss_weight

    def demo_sample(self):
        """A batch of windows from random demos at random start indices."""
        n_demos, length = self.demonstrations_train.shape[:2]
        selected_demos = np.random.choice(range(n_demos), batch_size)
        i_samples = []
        for i in range(n_demos):
            i_samples += list(np.random.randint(0, length, sum(selected_demos == i), dtype=int))
        return torch.FloatTensor(self.demonstrations_train[selected_demos, i_samples]).to(self.device)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """PUMA's losses on its own samples (x and y, the course's batch, are not used)."""
        if self.demonstrations_train is None:
            data = course_data(self.imitation_window_size)
            self.demonstrations_train = data["demonstrations_train"]
            for name in ("goal", "pos_scale", "vel_scale", "dt"):
                getattr(self, name).copy_(torch.as_tensor(data[name]))

        with torch.no_grad():
            state_sample_gen = torch.empty(batch_size, STATE_DIM, device=self.device).uniform_(-1, 1)
        state_sample_il = self.demo_sample()

        loss = 0
        if self.imitation_loss_weight != 0:
            loss += self.imitation_loss(state_sample_il)
        if self.stabilization_loss_weight != 0:
            loss += self.triplet_stability_loss(state_sample_gen)
        if boundary_loss_weight != 0:
            loss += self.boundary_constrain_loss(torch.clone(state_sample_gen))
        return loss

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        x_t = project_to_manifold(torch.as_tensor(x, dtype=torch.float32, device=self.device)[None])
        return self.decoder_dx(self.encoder(x_t))[0].cpu().numpy()
