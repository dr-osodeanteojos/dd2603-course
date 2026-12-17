"""
The robot and the scene of the dataset (the simulator's own MuJoCo model, src/rbylearn/sim/simulation.py: the same robot,
container and table). Its EE_BODY_L is exactly left.ee.pose and its rod_in_hand is the rod held in the left hand.

  - make_starts.py: the hand pose of left-arm joint angles (forward kinematics, the torso and the right arm where the
    demos hold them), and whether the robot is valid there (valid(): no collision, hand and rod above the table).
  - interactive_plot.py: drawing the robot; inverse kinematics moves the drawn arm along a rollout.

Collisions are checked geometrically between every part: the robot's collision shapes, the rod in the left hand, the
container in the right hand (part of the robot: it never leaves that hand), the table and the floor. The simulator itself
only makes the robot touch the table and the floor, so it would let the arm pass through the body or the container.
Contacts the real demonstrations also have (neighbouring links' meshes overlapping at a joint, the fingers on the rod)
are allowed, up to the depth seen in the demos plus a tolerance: calibrate() measures them on the demos' frames.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARM = [f"left_arm_{i}" for i in range(7)]
FIXED = {"torso": [f"torso_{i}" for i in range(6)], "right_arm": [f"right_arm_{i}" for i in range(7)]}
EE_BODY = "EE_BODY_L"
HELD_ROD_GEOM = "rod_collision_in_hand"  # the rod in the left hand (rbylearn.sim.simulation.load_model's "_in_hand" copy)
FEATURES = {"torso": "torso.joints.position", "right_arm": "right.arm.joints.position", "left_arm": "left.arm.joints.position"}


def so3_log_np(R: np.ndarray) -> np.ndarray:
    """Rotation vector of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-6:
        return 0.5 * w
    if np.pi - angle < 1e-4:  # near 180 deg: from the symmetric part
        k = int(np.argmax(np.diag(R)))
        v = R[:, k] + np.eye(3)[k]
        return angle * v / np.linalg.norm(v)
    return angle / (2 * np.sin(angle)) * w


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


# The left arm's joint limits (deg) of the rby1-sdk's model (dynamics.get_limit_q_lower/upper, what the course's safety
# checks use), read from rby1-sim: tighter than the MuJoCo model's for left_arm_4 (+-360), left_arm_5 and left_arm_6
SDK_LIMITS_DEG = ([-180.0, -1.0, -180.0, -150.0, -180.0, -90.0, -155.0], [180.0, 180.0, 180.0, 1.0, 180.0, 110.0, 155.0])


class RobotScene:
    """The robot and the scene in MuJoCo, for drawing (and inverse kinematics to pose the drawn arm)."""

    def __init__(self, scene: str = "scenes/insertion_fixed_container_pose.xml", model: str = "rby1a_1.0",
                 pos_tol: float = 0.003, rot_tol_deg: float = 1.5, depth_tol: float = 0.005):
        from rbylearn.sim.simulation import load_model
        self.m = load_model(model, str(ROOT / scene))
        self.d = mujoco.MjData(self.m)
        self.pos_tol, self.rot_tol, self.depth_tol = pos_tol, np.deg2rad(rot_tol_deg), depth_tol
        m = self.m
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM])
        self.arm_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM])
        self.fixed_qadr = {c: np.array([m.jnt_qposadr[m.joint(j).id] for j in js]) for c, js in FIXED.items()}
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in ARM]].T.copy()
        # The robot's limits are the tighter of this model's and the rby1-sdk's (SDK_LIMITS_DEG): the simulator holds a joint
        # only within the SDK's (put beyond, it snaps back at up to ~1000 deg/s: a safety stop at once)
        self.lo = np.maximum(self.lo, np.deg2rad(SDK_LIMITS_DEG[0]))
        self.hi = np.minimum(self.hi, np.deg2rad(SDK_LIMITS_DEG[1]))
        self.ee = m.body(EE_BODY).id
        self.robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(("link_", "EE_BODY", "ee_finger", "FT_SENSOR", "base"))}
        self.q_fixed = None

        # Collisions: the robot's collision geoms (not the wheels), the held rod, the container, the table and the floor,
        # all against all (MuJoCo still skips a body against its parent and against itself)
        free_rod = m.body("rod").id if "rod" in [m.body(b).name for b in range(m.nbody)] else -1
        # The held rod is the course loader's copy fixed to the hand: its geoms are "<name>_in_hand" (rod_collision_in_hand);
        # "rod_collision" is the free copy, which only appears once the rod is let go
        names = {HELD_ROD_GEOM, "container_bottom", "table_top", "floor"}
        for g in range(m.ngeom):
            body = m.geom_bodyid[g]
            keep = (m.geom(g).name in names or m.geom(g).name.startswith("container_wall") or
                    (body in self.robot_bodies and m.geom_contype[g] != 0 and "wheel" not in m.body(body).name))
            if body == free_rod:
                keep = False  # the free copy of the rod (the held one, rod_in_hand, is the one in the hand)
            m.geom_contype[g] = m.geom_conaffinity[g] = 1 if keep else 0
        for b in range(m.nbody):  # MuJoCo's broad phase filters on the bodies' masks first (set when compiled)
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            m.body_contype[b] = m.body_conaffinity[b] = int(any(m.geom_contype[g] for g in geoms))
        self.allowed: dict[tuple[str, str], float] = {}  # body pair -> deepest contact in the demos (m)
        table = m.geom("table_top").id
        self.table_centre, self.table_half = m.geom_pos[table].copy(), m.geom_size[table].copy()

    # ------------------------------------------------------------------------------------------------- state
    def set_fixed(self, episode: dict, t: int = 0) -> None:
        """The torso and the right arm (the container's hand) where ``episode`` has them."""
        self.q_fixed = {c: np.asarray(episode[FEATURES[c]][t], float) for c in FIXED}

    def set_q(self, q_arm: np.ndarray) -> None:
        for c, adr in self.fixed_qadr.items():
            self.d.qpos[adr] = self.q_fixed[c]
        self.d.qpos[self.arm_qadr] = q_arm
        mujoco.mj_kinematics(self.m, self.d)

    def ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.xpos[self.ee].copy(), self.d.xmat[self.ee].reshape(3, 3).copy()

    # ------------------------------------------------------------------------------------------------- IK
    def ik(self, pose: np.ndarray, q0: np.ndarray, iterations: int = 100, damping: float = 0.05):
        """Damped least squares from ``q0``, clamped to the joint limits. Returns (q, reached)."""
        target_p, target_R = pose[:3], quat_to_mat(pose[3:7])
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iterations):
            self.set_q(q)
            p, R = self.ee_pose()
            e = np.concatenate([target_p - p, so3_log_np(target_R @ R.T)])
            if np.linalg.norm(e[:3]) < self.pos_tol and np.linalg.norm(e[3:]) < self.rot_tol:
                return q, True
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacBody(self.m, self.d, jacp, jacr, self.ee)
            J = np.vstack([jacp[:, self.arm_dadr], jacr[:, self.arm_dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            step = np.linalg.norm(dq)
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, self.lo, self.hi)
        self.set_q(q)
        p, R = self.ee_pose()
        return q, bool(np.linalg.norm(target_p - p) < self.pos_tol and np.linalg.norm(so3_log_np(target_R @ R.T)) < self.rot_tol)

    # ------------------------------------------------------------------------------------------------- validity
    def contacts(self) -> dict[tuple[str, str], float]:
        """Body pairs in contact at the current joint positions -> deepest penetration (m)."""
        mujoco.mj_collision(self.m, self.d)
        out = {}
        for c in self.d.contact[:self.d.ncon]:
            a, b = sorted((self.m.body(self.m.geom_bodyid[c.geom1]).name, self.m.body(self.m.geom_bodyid[c.geom2]).name))
            if a != b:
                out[(a, b)] = max(out.get((a, b), 0.0), -float(c.dist))
        return out

    def calibrate(self, episodes: list[dict], every: int = 3) -> None:
        """The contacts of the real demos (every ``every``-th frame), as allowed."""
        for e in episodes:
            for t in range(0, len(e[FEATURES["left_arm"]]), every):
                self.q_fixed = {c: np.asarray(e[FEATURES[c]][t], float) for c in FIXED}
                self.set_q(e[FEATURES["left_arm"]][t])
                for pair, depth in self.contacts().items():
                    self.allowed[pair] = max(self.allowed.get(pair, 0.0), depth)

    def valid(self, clearance: float = 0.01) -> str | None:
        """Why the robot is not valid at the current joint positions (None: it is): "collision: <body> / <body>" (deeper
        than in the demos), or "under the table" (the hand or the rod's ends over the table and less than ``clearance``
        above its top)."""
        top = self.table_centre[2] + self.table_half[2]
        for p in [self.d.xpos[self.ee], *self.rod_segment()]:
            if np.all(np.abs(p[:2] - self.table_centre[:2]) <= self.table_half[:2]) and p[2] < top + clearance:
                return "under the table"
        for (a, b), depth in self.contacts().items():
            if depth > self.allowed.get((a, b), 0.0) + self.depth_tol:
                return f"collision: {a} / {b}"
        return None

    # ------------------------------------------------------------------------------------------------- drawing
    def skeleton(self) -> list[np.ndarray]:
        """Segments parent -> body of the robot at the current joint positions (base, torso, both arms, fingers)."""
        segs = []
        for b in self.robot_bodies:
            parent = self.m.body_parentid[b]
            if parent in self.robot_bodies and "FT_SENSOR" not in self.m.body(b).name:
                segs.append(np.array([self.d.xpos[parent], self.d.xpos[b]]))
        return segs

    def rod_segment(self) -> np.ndarray:
        """The held rod's axis, end to end (its collision capsule's), at the current joint positions."""
        g = self.m.geom(HELD_ROD_GEOM).id
        axis = self.d.geom_xmat[g].reshape(3, 3)[:, 2]
        half = self.m.geom_size[g][1] + self.m.geom_size[g][0]
        return np.array([self.d.geom_xpos[g] - half * axis, self.d.geom_xpos[g] + half * axis])

    def mesh(self, geom_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Vertices (in the base frame) and triangles of a mesh geom, at the current joint positions."""
        g = self.m.geom(geom_name).id
        mesh_id = self.m.geom_dataid[g]
        a, n = self.m.mesh_vertadr[mesh_id], self.m.mesh_vertnum[mesh_id]
        fa, fn = self.m.mesh_faceadr[mesh_id], self.m.mesh_facenum[mesh_id]
        v = self.m.mesh_vert[a:a + n] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
        return v, self.m.mesh_face[fa:fa + fn]

    def box(self, geom_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Vertices and triangles of a box geom."""
        g = self.m.geom(geom_name).id
        s = self.m.geom_size[g]
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
        v = corners @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
        return v, faces
