"""
The robot and the scene of the dataset (the simulator's own MuJoCo model, src/rbylearn/sim/simulation.py: the same robot,
container and table), to draw them: interactive_plot.py. Its EE_BODY_L is exactly left.ee.pose and its rod_in_hand is the
rod held in the left hand. Inverse kinematics (left arm, the torso and the right arm where a demo holds them) moves the
drawn arm along a rollout.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARM = [f"left_arm_{i}" for i in range(7)]
FIXED = {"torso": [f"torso_{i}" for i in range(6)], "right_arm": [f"right_arm_{i}" for i in range(7)]}
EE_BODY = "EE_BODY_L"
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


class RobotScene:
    """The robot and the scene in MuJoCo, for drawing (and inverse kinematics to pose the drawn arm)."""

    def __init__(self, scene: str = "scenes/insertion_fixed_container_pose.xml", model: str = "rby1a_1.0",
                 pos_tol: float = 0.003, rot_tol_deg: float = 1.5):
        from rbylearn.sim.simulation import load_model
        self.m = load_model(model, str(ROOT / scene))
        self.d = mujoco.MjData(self.m)
        self.pos_tol, self.rot_tol = pos_tol, np.deg2rad(rot_tol_deg)
        m = self.m
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM])
        self.arm_dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in ARM])
        self.fixed_qadr = {c: np.array([m.jnt_qposadr[m.joint(j).id] for j in js]) for c, js in FIXED.items()}
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in ARM]].T.copy()
        self.ee = m.body(EE_BODY).id
        self.robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(("link_", "EE_BODY", "ee_finger", "FT_SENSOR", "base"))}
        self.q_fixed = None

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
        g = self.m.geom("rod_collision").id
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
