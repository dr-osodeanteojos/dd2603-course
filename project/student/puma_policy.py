"""
Your policy. Fill in the TODOs, then train it by setting in student/project.yaml:

    policy:
      type: student/my_policy.py:MyPolicy
      # any other setting here (e.g. hidden: [256, 256]) is passed to __init__ below

and running `python scripts/train.py`. The run, evaluation and report scripts then use it like any other
policy. student/example_policy.py is a complete (simple) one to compare with, and the guide's
"Your policy's interface" section lists every input and output feature.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rbylearn.learning.policies import feature_slices
from puma.agent.utils.ranking_losses import TripletLoss, TripletAngleLoss, TripletAngleLossSquared, great_circle_distance

# Parameter Defintion for R3S3
""" General parameters """
manifold_dimensions: int = 6  # dimensionality of the data manifold
ambient_space_dimension: int = 7  # dimensionality of the ambient space
saturate_out_of_boundaries_transitions: bool = True  # True to enforce positively invariant set
space_type: str = 'euclidean_sphere'  # data manifold shape

""" Neural Network """
latent_space_dim: int = 300  # dimensionality latent space
neurons_hidden_layers: int = 300  # number of neurons per layer
batch_size: int = 300  # sampling batch size
learning_rate: float = 0.0001  # AdamW learning rate (set by training: lr in project.yaml)
weight_decay: float = 0.0000  # AdamW weight decay (set by training: weight_decay in project.yaml)

""" Contrastive Imitation """
triplet_type: str = 'spherical'  # distance metric used in triplet loss
imitation_loss_weight: float = 1.5  # imitation loss weight
stabilization_loss_weight: float = 1  # stability loss weight
boundary_loss_weight: float = 0.001  # boundary loss weight
gripper_loss_weight: float = 1  # weight of the gripper's regression error (part of the imitation loss)
gripper_noise_position_std: float = 0.01  # m, noise on the poses the gripper is learnt at (as the course's corrective_noise)
gripper_noise_rotation_std_deg: float = 3.0  # deg per axis, the same for the orientation
imitation_window_size: int = 15  # imitation window size
stabilization_window_size: int = 2  # stability window size
triplet_margin: float = 1e-8  # triplet loss margin
decoder_input_norm: bool = True  # PUMA's LayerNorm at the decoder input; it removes 2 latent DOF (False: latent >= 7 is enough)

""" Hard constraint (at prediction only, the training is PUMA's) """
projection_alpha: float = None  # None: off. Else project [v, w] so that V = latent distance to the goal decreases,
#                                 dV/dt <= -alpha V (1/s), as sNMODE's stabilised field

""" Data """
# The demos are those of student/project.yaml's dataset, as they are. To train on demos that all end at the goal, use the
# bent dataset (student/tools/make_bent_dataset.py -> datasets/insertion_fixed_container_pose_bent) as the dataset
POSE = "left.ee.pose"
VELOCITY = "left.commands.arm.ee.velocity"
GRIPPER = "left.commands.gripper"  # an extra output, learnt by plain regression in the imitation loss (as example_policy)


def course_data(window_size):
    """
    What PUMA needs from the training demos (instead of PUMA's data_preprocessing), made with the course's own
    preprocessing, as train_from_config does: the demos cut into windows, the goal, and the normalisation's scales.
    """
    from rbylearn.project import load_project
    from rbylearn.learning.data import load_dataset
    from rbylearn.learning.training import demo_split, vision_steps_for
    from rbylearn.preprocessing import Pipeline
    from rbylearn.preprocessing.steps import Normalize

    # Same steps, demos and training/validation split as train_from_config
    config = load_project()
    steps = vision_steps_for(config["preprocessing"]["steps"], config["policy"]["input_features"])
    episodes = load_dataset(config["dataset"], features=config.get("dataset_features"))
    sources = [e["meta"].get("source_demo", i) for i, e in enumerate(episodes)]
    split = demo_split(sources, config["preprocessing"], config.get("training", {}).get("seed", 0), config["dataset"])
    pipeline = Pipeline.from_config(steps)
    train = pipeline.process_dataset([episodes[i] for i in split["training"]], fit=True)

    # The scales of the fitted normalisations: position (min-max) and velocity (max-abs)
    scales = {f: s.scale[f] for s in pipeline.steps if isinstance(s, Normalize) for f in s.scale}

    # Each demo without the noisy copies corrective_noise appended (where the timestamps jump back)
    demos, grippers = [], []
    for e in train:
        jumps = np.flatnonzero(np.diff(e[POSE + ".timestamps"]) < 0)
        end = jumps[0] + 1 if len(jumps) else len(e[POSE])
        demos.append(e[POSE][:end])
        grippers.append(e[GRIPPER][:end])  # (n, 1), the gripper command at each pose (not normalised: 0 open, 0.72 closed)

    # Goal: mean of the last poses (quaternion_sign made qw >= 0, so the quaternions can be averaged)
    goal = np.mean([d[-1] for d in demos], axis=0)
    goal[3:] /= np.linalg.norm(goal[3:])

    # The gripper as an 8th row of the windows, after the pose
    demos = [np.concatenate([d, g], axis=1) for d, g in zip(demos, grippers)]

    # Windows: every demo padded with its last pose to the same length, then one window per start index
    length = max(len(d) for d in demos)
    padded = [np.concatenate([d, np.repeat(d[-1:], length + window_size - 1 - len(d), axis=0)]) for d in demos]
    windows = np.stack([np.stack([p[k:k + window_size].T for k in range(length)]) for p in padded])  # (demos, starts, 8, window)

    return {"demonstrations_train": windows.astype(np.float32), "goal": goal.astype(np.float32),
            "pos_scale": scales[POSE][:3].astype(np.float32), "vel_scale": scales[VELOCITY].astype(np.float32),
            "dt": config["policy"]["dt"]}


""" Dynamical system operations (PUMA's agent/utils/dynamical_system_operations.py, for R3 x S3 with [v, w]) """


def project_to_manifold(x):
    """Unit quaternion with qw >= 0 (as the course's quaternion_sign step makes them) in the pose's last 4 numbers"""
    q = x[:, 3:7] / x[:, 3:7].norm(dim=1, keepdim=True)
    q = q * torch.where(q[:, :1] < 0, -1.0, 1.0)
    return torch.cat([x[:, :3], q], dim=1)


def quaternion_product(a, b):
    """Hamilton product a * b of (batch, 4) quaternions [w, x, y, z]"""
    aw, av, bw, bv = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    return torch.cat([aw * bw - (av * bv).sum(1, keepdim=True), aw * bv + bw * av + torch.cross(av, bv, dim=1)], dim=1)


def exp_map_sphere(p, v):
    """
    Sphere's exponential map at p of the tangent vector v (PUMA's, safe for v = 0: sin|v| / |v| -> 1)
    """
    v_norm = v.norm(dim=1, keepdim=True)
    return torch.cos(v_norm) * p + torch.sinc(v_norm / torch.pi) * v  # torch.sinc(x) = sin(pi x) / (pi x)


class DynamicalSystem():
    """
    Dynamical System that uses Neural Network trained with PUMA (first order, R3 x S3: state = normalised pose,
    output = the course's normalised [v, w])
    """
    def __init__(self, x_init, model, delta_t, pos_scale, vel_scale):
        # Initialize NN model
        self.model = model

        # Initialize parameters
        self.delta_t = delta_t  # s, the course's time step
        self.pos_scale = pos_scale  # m per normalised position unit (min-max normalisation)
        self.vel_scale = vel_scale  # m/s and rad/s per normalised output unit (max-abs normalisation)

        # Project state to valid manifold
        x_init = project_to_manifold(x_init)

        # Init dynamical system state
        self.x_t_d = x_init
        self.y_t = self.model.encoder(x_init)

    def map_to_derivative(self, y_t):
        """
        Maps latent state to task state derivative
        """
        # Get desired velocity (phi): the course's normalised [v, w]
        dx_t_d_normalized = self.model.decoder_dx(y_t)[:, :6]  # the gripper (output 6) is not part of the state's derivative

        # Denormalize velocity: v in m/s, w in rad/s (base frame)
        return dx_t_d_normalized * self.vel_scale

    def integrate_1st_order(self, x_t, vel_t_d):
        """
        Integrates the velocity over one time step (no saturation: PUMA only saturates euclidean spaces)
        """
        # Integrate euclidean: the position is normalised, so m become normalised units through pos_scale
        vel_t_d_trans = vel_t_d[:, :3] / self.pos_scale  # normalised units per s
        x_t_d_trans = x_t[:, :3] + vel_t_d_trans * self.delta_t

        # Integrate non-euclidean: the rotation w dt applied in the base frame, R_next = exp(w dt) R (as the course's
        # pose_to_velocity and frame_to_command), i.e. q_next = exp map at q of the tangent vector 1/2 (0, w dt) * q
        q_t = x_t[:, 3:7]
        w_dt = vel_t_d[:, 3:6] * self.delta_t
        tangent = 0.5 * quaternion_product(torch.cat([torch.zeros_like(w_dt[:, :1]), w_dt], dim=1), q_t)
        x_t_d_rot = exp_map_sphere(q_t, tangent)

        # Put together (and back to qw >= 0, as the policy sees it at the next step)
        x_t_d = project_to_manifold(torch.cat([x_t_d_trans, x_t_d_rot], dim=1))
        vel_t_d = torch.cat([vel_t_d_trans, vel_t_d[:, 3:6]], dim=1)
        return x_t_d, vel_t_d

    def transition(self, x_t=None):
        """
        Computes dynamical system one-step transition
        """
        # If no state provided, assume perfect transition from previous desired state
        if x_t is None:
            x_t = self.x_t_d

        # Map task state to latent state (psi)
        self.y_t = self.model.encoder(x_t)

        # Map latent state to task state derivative (phi)
        dx_t_d = self.map_to_derivative(self.y_t)

        # Integrate derivative
        self.x_t_d, vel_t_d = self.integrate_1st_order(x_t, dx_t_d)

        # Collect transition info
        transition_info = {'desired state': self.x_t_d,
                           'desired velocity': vel_t_d,
                           'latent state': self.y_t}

        return transition_info


class MyPolicy(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, features=None, latent_space_dim: int = latent_space_dim,
                 triplet_type: str = triplet_type, triplet_margin: float = triplet_margin,
                 imitation_loss_weight: float = imitation_loss_weight,
                 stabilization_loss_weight: float = stabilization_loss_weight,
                 imitation_window_size: int = imitation_window_size, decoder_input_norm: bool = decoder_input_norm,
                 projection_alpha: float = projection_alpha):
        """
        Description
        -----------
        Build your networks here.

        Parameters
        ----------
        input_dim : int
            The size of the input vector x (the input_features of student/project.yaml, side by side).
        output_dim : int
            The size of the output vector y (chunk_size actions, each the output_features side by side).
        features : dict, optional
            Where each feature sits in x and y, e.g.
            {"inputs": {"left.ee.pose": [7], "container.embedding": [6]},  # [1027] with embedding_dim: null
             "outputs": {"left.commands.arm.ee.velocity": [6]}, "chunk_size": 1}.
            feature_slices(features)["left.ee.pose"] is that feature's slice of x, so
            x[..., s][..., 3:7] is the hand's unit quaternion.
        """
        super().__init__()
        self.slices = feature_slices(features) if features else {}
        # The settings the sensitivity analysis varies (defaults: the values at the top of this file; set them under
        # policy: in project.yaml). Saved with the checkpoint, so load_policy rebuilds the policy with them
        self.config = {"latent_space_dim": latent_space_dim, "triplet_type": triplet_type, "triplet_margin": triplet_margin,
                       "imitation_loss_weight": imitation_loss_weight,
                       "stabilization_loss_weight": stabilization_loss_weight,
                       "imitation_window_size": imitation_window_size, "decoder_input_norm": decoder_input_norm,
                       "projection_alpha": projection_alpha}
        self.triplet_type = triplet_type
        self.projection_alpha = projection_alpha

        # Settings used by the losses (PUMA's StableImitation.__init__ reads them from its params)
        self.dim_manifold = manifold_dimensions
        self.dim_ambient_space = ambient_space_dimension
        self.dim_state = ambient_space_dimension  # first order: the state is the pose
        self.space_type = space_type
        self.batch_size = batch_size
        self.imitation_window_size = imitation_window_size
        self.generalization_window_size = stabilization_window_size
        self.imitation_loss_weight = imitation_loss_weight
        self.stabilization_loss_weight = stabilization_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.gripper_loss_weight = gripper_loss_weight

        # Losses
        self.mse_loss = torch.nn.MSELoss()
        if triplet_type == 'euclidean':
            self.triplet_loss = TripletLoss(margin=triplet_margin)
        elif triplet_type == 'spherical':
            self.triplet_loss = TripletAngleLoss(margin=triplet_margin)
        elif triplet_type == 'spherical squared':
            self.triplet_loss = TripletAngleLossSquared(margin=triplet_margin)
        else:
            raise ValueError('triplet type not valid, options: euclidean, spherical.')

        # Initialize Network parameters (single motion, first order: no primitive codes, one goal)
        self.n_input = input_dim
        n_output = output_dim
        self.latent_space_dim = latent_space_dim

        # Select activation function
        self.activation = torch.nn.GELU()

        # Initialize encoder layers: psi
        self.encoder1 = torch.nn.Linear(self.n_input, neurons_hidden_layers)
        self.norm_e_1 = torch.nn.LayerNorm(neurons_hidden_layers)
        self.encoder2 = torch.nn.Linear(neurons_hidden_layers, neurons_hidden_layers)
        self.norm_e_2 = torch.nn.LayerNorm(neurons_hidden_layers)
        self.encoder3 = torch.nn.Linear(neurons_hidden_layers, latent_space_dim)  # PUMA: neurons_hidden_layers (only works when both are equal)

        # Initialize normalization latent space before feeding it to phi
        self.norm_de_dx0 = torch.nn.LayerNorm(latent_space_dim) if decoder_input_norm else torch.nn.Identity()

        # Initialize dynamical system decoder layers: phi
        self.decoder1_dx = torch.nn.Linear(latent_space_dim, neurons_hidden_layers)
        self.norm_de_dx1 = torch.nn.LayerNorm(neurons_hidden_layers)
        self.decoder2_dx = torch.nn.Linear(neurons_hidden_layers, neurons_hidden_layers)
        self.norm_de_dx2 = torch.nn.LayerNorm(neurons_hidden_layers)
        self.decoder3_dx = torch.nn.Linear(neurons_hidden_layers, n_output)

        # Data: filled from the demos at the first loss() call (training only). The goal and the scales are buffers,
        # saved with the weights, so a loaded policy has them without the dataset; the demo windows are not saved.
        self.register_buffer("goal", torch.zeros(self.dim_state))
        self.register_buffer("pos_scale", torch.ones(3))
        self.register_buffer("vel_scale", torch.ones(6))
        self.register_buffer("dt", torch.tensor(0.05))
        self.demonstrations_train = None
        self.n_demonstrations = 0

        # Train on the GPU if there is one; every tensor below follows self.device
        self.to("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def device(self) -> torch.device:
        """Where the weights are (the GPU while training, if there is one)."""
        return self.encoder1.weight.device

    def update_goal_latent_space(self):
        """
        Maps task space goal to latent space goal
        """
        return self.encoder(self.goal[None])   # (1, latent_dim)

    def encoder(self, x_t):
        """
        Maps task space state to latent space state (psi)
        """
        # Encoder layer 1
        e_1 = self.activation(self.norm_e_1(self.encoder1(x_t.to(self.device))))

        # Encoder layer 2
        e_2 = self.activation(self.norm_e_2(self.encoder2(e_1)))

        # Encoder layer 3
        e_3 = self.activation(self.encoder3(e_2))
        return e_3

    def decoder_dx(self, y_t):
        """
        Maps latent space state to task space derivative (phi)
        """
        # Normalize y_t
        y_t_norm = self.norm_de_dx0(y_t)

        # Decoder dx layer 1
        de_1 = self.activation(self.norm_de_dx1(self.decoder1_dx(y_t_norm)))

        # Decoder dx layer 2
        de_2 = self.activation(self.norm_de_dx2(self.decoder2_dx(de_1)))

        # Decoder dx layer 3
        de_3 = self.decoder3_dx(de_2)
        return de_3

    def lyapunov(self, x_t):
        """
        V(x): the latent distance to the latent goal, with the stability loss's metric (great-circle angle, or squared
        Euclidean)
        """
        y_t = self.encoder(x_t)
        y_goal = self.update_goal_latent_space().expand_as(y_t)
        if self.triplet_type == 'euclidean':
            return (y_t - y_goal).pow(2).sum(1)
        return great_circle_distance(y_goal, y_t)

    def output(self, x_t):
        """
        The policy's outputs for (batch, 7) poses on the manifold: phi(psi(x)), with the [v, w] part projected when
        projection_alpha is set. The projection (sNMODE's stabilised field, with PUMA's V):
            u <- u - G relu(G.u + alpha V) / |G|^2,   G = dV/du (V's rate of change per unit of normalised [v, w])
        so dV/dt = G.u <= -alpha V after it. Where G vanishes (V's minima, e.g. at the goal) it is left as is.
        """
        out = self.decoder_dx(self.encoder(x_t))
        if self.projection_alpha is None:
            return out
        with torch.enable_grad():
            x_t = x_t.detach()
            u = torch.zeros(len(x_t), 6, device=self.device, requires_grad=True)
            x_next, _ = self.init_dynamical_system(x_t).integrate_1st_order(x_t, u * self.vel_scale)
            V_next = self.lyapunov(x_next)
            G = torch.autograd.grad(V_next.sum(), u)[0] / self.dt
        V = self.lyapunov(x_t).detach()
        v = out[:, :6]
        G2 = G.pow(2).sum(1)
        ok = G2 > 1e-12
        step = F.relu((G * v).sum(1) + self.projection_alpha * V) / torch.where(ok, G2, torch.ones_like(G2))
        v = v - torch.where(ok, step, torch.zeros_like(step))[:, None] * G
        return torch.cat([v, out[:, 6:]], dim=1).detach()

    def init_dynamical_system(self, initial_states):
        """
        Creates dynamical system using the parameters/variables of the learning policy
        """
        return DynamicalSystem(x_init=initial_states.to(self.device), model=self, delta_t=self.dt,
                               pos_scale=self.pos_scale, vel_scale=self.vel_scale)

    def imitation_loss(self, state_sample):
        """
        Imitation learning loss
        """
        # The windows' 8th row is the gripper command, the first 7 the pose
        gripper_sample = state_sample[:, self.dim_state:, 0]
        state_sample = state_sample[:, :self.dim_state]

        # Create dynamical system
        dynamical_system = self.init_dynamical_system(initial_states=state_sample[:, :, 0])

        # Gripper: plain regression at the window's first pose (as example_policy), moved by noise as the course's
        # corrective_noise moves the baseline's poses (same label): the demos' end, where the gripper opens, becomes a
        # region around the goal instead of a point next to where PUMA stops
        gripper_error = 0
        if self.decoder3_dx.out_features > 6:
            x_noisy = self.corrective_noise(state_sample[:, :, 0].to(self.device))
            gripper_error = self.mse_loss(self.decoder_dx(self.encoder(x_noisy))[:, 6:], gripper_sample.to(self.device))

        # Compute imitation error for transition window
        imitation_error_accumulated = 0

        for i in range(self.imitation_window_size - 1):
            # Compute transition
            x_t_d = dynamical_system.transition()['desired state']

            # Compute and accumulate error
            imitation_error_accumulated += self.mse_loss(x_t_d[:, :self.dim_manifold], state_sample[:, :self.dim_manifold, i + 1].to(self.device))

        imitation_error_accumulated = imitation_error_accumulated / (self.imitation_window_size - 1)

        return (imitation_error_accumulated + self.gripper_loss_weight * gripper_error) * self.imitation_loss_weight

    def corrective_noise(self, x):
        """
        The poses x (batch, 7) moved as the course's corrective_noise step moves them: Gaussian noise on the position
        (m, through the normalisation's pos_scale) and a random rotation exp(w) R, w Gaussian per axis (base frame)
        """
        position = x[:, :3] + torch.randn_like(x[:, :3]) * gripper_noise_position_std / self.pos_scale
        w = torch.randn_like(x[:, :3]) * np.deg2rad(gripper_noise_rotation_std_deg)
        tangent = 0.5 * quaternion_product(torch.cat([torch.zeros_like(w[:, :1]), w], dim=1), x[:, 3:7])
        return project_to_manifold(torch.cat([position, exp_map_sphere(x[:, 3:7], tangent)], dim=1))

    def triplet_stability_loss(self, state_sample):
        """
        Triplet stability loss
        """
        # Create dynamical systems
        dynamical_system_task = self.init_dynamical_system(initial_states=state_sample)

        # Latent goal, computed with the current weights (one goal: the same anchor for every sample)
        y_goal = self.update_goal_latent_space().expand(state_sample.shape[0], -1)

        # Compute cost over trajectory
        triplet_stability_cost = 0

        for i in range(self.generalization_window_size):
            # Do transition
            y_t_task_prev = dynamical_system_task.y_t
            y_t_task = dynamical_system_task.transition()['latent state']

            if i > 0:  # we need at least one iteration to have a previous point to push the current one away from
                # Transition matching cost
                triplet_stability_cost += self.triplet_loss(y_goal, y_t_task, y_t_task_prev)

        triplet_stability_cost = triplet_stability_cost / (self.generalization_window_size - 1)

        return triplet_stability_cost * self.stabilization_loss_weight

    def boundary_constrain_loss(self, state_sample):
        # Force states to start at the boundary
        selected_axis = torch.randint(low=0, high=self.dim_state, size=[self.batch_size])
        selected_limit = torch.randint(low=0, high=2, size=[self.batch_size])
        limit_options = torch.FloatTensor([-1, 1])
        limits = limit_options[selected_limit]
        replaced_samples = torch.arange(start=0, end=self.batch_size)
        state_sample[replaced_samples, selected_axis] = limits.to(self.device)

        # Create dynamical systems
        # (PUMA switches off 'saturate transition' here; it only acts in euclidean spaces, not in euclidean_sphere)
        dynamical_system = self.init_dynamical_system(initial_states=state_sample)

        # Do one transition at the boundary and get velocity
        transition_info = dynamical_system.transition()
        x_t_d = transition_info['desired state']
        dx_t_d = transition_info['desired velocity']

        # Iterate through every dimension
        epsilon = 5e-2
        loss = 0
        if self.space_type == 'sphere':
            return 0
        elif self.space_type == 'euclidean_sphere':
            states_boundary = 3
        else:
            states_boundary = self.dim_ambient_space

        for i in range(states_boundary):
            distance_upper = torch.abs(x_t_d[:, i] - 1)
            distance_lower = torch.abs(x_t_d[:, i] + 1)

            # Get velocities for points in the boundary
            dx_axis_upper = dx_t_d[distance_upper < epsilon]
            dx_axis_lower = dx_t_d[distance_lower < epsilon]

            # Compute normal vectors for lower and upper limits
            normal_upper = torch.zeros(dx_axis_upper.shape, device=self.device)
            normal_upper[:, i] = 1
            normal_lower = torch.zeros(dx_axis_lower.shape, device=self.device)
            normal_lower[:, i] = -1

            # Compute dot product between boundary velocities and normal vectors
            # (the velocity is [v, w], 6 numbers, not the 7 of the state: only its position part meets a boundary)
            dim_velocity = dx_t_d.shape[1]
            dot_product_upper = torch.bmm(dx_axis_upper.view(-1, 1, dim_velocity),
                                          normal_upper.view(-1, dim_velocity, 1)).reshape(-1)

            dot_product_lower = torch.bmm(dx_axis_lower.view(-1, 1, dim_velocity),
                                          normal_lower.view(-1, dim_velocity, 1)).reshape(-1)

            # Concat with zero in case no points sampled in boundaries, to avoid nans
            dot_product_upper = torch.cat([dot_product_upper, torch.zeros(1, device=self.device)])
            dot_product_lower = torch.cat([dot_product_lower, torch.zeros(1, device=self.device)])

            # Compute losses
            loss += F.relu(dot_product_upper).mean()
            loss += F.relu(dot_product_lower).mean()

        loss = loss / (2 * self.dim_ambient_space)

        return loss * self.boundary_loss_weight

    def demo_sample(self):
        """
        Samples a batch of windows from the demonstrations
        """
        # Select demonstrations randomly
        selected_demos = np.random.choice(range(self.n_demonstrations), self.batch_size)

        # Get random points inside trajectories
        i_samples = []
        for i in range(self.n_demonstrations):
            selected_demo_batch_size = sum(selected_demos == i)
            demonstration_length = self.demonstrations_train.shape[1]
            i_samples = i_samples + list(np.random.randint(0, demonstration_length, selected_demo_batch_size, dtype=int))

        # Get sampled windows from training data: (batch, state dim, window); first order, so the state is the pose
        state_sample = torch.FloatTensor(self.demonstrations_train[selected_demos, i_samples]).to(self.device)

        return state_sample

    def space_sample(self):
        """
        Samples a batch of states from the state space
        """
        with torch.no_grad():
            # Sample state
            state_sample_gen = torch.empty(self.batch_size, self.dim_state, device=self.device).uniform_(-1, 1)

        return state_sample_gen

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Description
        -----------
        The loss of a training batch, which training minimizes.

        Parameters
        ----------
        x : torch.Tensor
            The inputs, of shape (B, input_dim).
        y : torch.Tensor
            The demonstrated outputs, of shape (B, output_dim).

        Returns
        -------
        torch.Tensor
            The loss, a scalar.

        Samples data and computes PUMA's losses (PUMA's train_step and compute_loss)
        """
        # First call: the demos, the goal and the scales
        if self.demonstrations_train is None:
            data = course_data(self.imitation_window_size)
            self.demonstrations_train = data["demonstrations_train"]
            self.n_demonstrations = len(self.demonstrations_train)
            for name in ("goal", "pos_scale", "vel_scale", "dt"):
                getattr(self, name).copy_(torch.as_tensor(data[name]))

        # Sample from space
        state_sample_gen = self.space_sample()

        # Sample from trajectory
        state_sample_IL = self.demo_sample()

        # Computes loss
        loss_list = []  # list of losses
        losses_names = []

        # Learning from demonstrations outer loop
        if self.imitation_loss_weight != 0:
            imitation_cost = self.imitation_loss(state_sample_IL)
            loss_list.append(imitation_cost)
            losses_names.append('Imitation')

        # Triplet stability loss
        if self.stabilization_loss_weight != 0:
            triplet_stability_cost = self.triplet_stability_loss(state_sample_gen)
            loss_list.append(triplet_stability_cost)
            losses_names.append('Stability')

        # Boundary loss
        if self.boundary_loss_weight != 0:
            state_sample_gen_bound = torch.clone(state_sample_gen)
            boundary_cost = self.boundary_constrain_loss(state_sample_gen_bound)
            loss_list.append(boundary_cost)
            losses_names.append('Boundary')

        # Sum losses
        loss = 0
        for i in range(len(loss_list)):
            loss += loss_list[i]

        return loss  # the course's trainer needs a scalar (PUMA also returned loss_list and losses_names)

    @torch.no_grad()
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Description
        -----------
        The output for one input, on the robot (every dt seconds).

        Parameters
        ----------
        x : np.ndarray
            One input vector, of shape (input_dim,).

        Returns
        -------
        np.ndarray
            The output vector, of shape (output_dim,).
        """
        # The pose on the manifold (as in the rollouts while training), then phi(psi(x)): the normalised [v, w]
        # (and the gripper command, if output_features has it)
        x_t = project_to_manifold(torch.as_tensor(x, dtype=torch.float32, device=self.device)[None])
        return self.output(x_t)[0].cpu().numpy()
