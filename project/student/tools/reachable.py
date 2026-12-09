"""
Start poses the robot can really take: left-arm joint angles drawn within the joint limits, turned into hand poses
with the robot's own model (rby1-sdk's MuJoCo model, as rby1-sim uses; the torso and right arm stay where they are in
the demos, which never move them), and kept only if the robot is in a valid state there:
  - the hand inside the safety workspace box (configs/safety_configs.yaml), a margin from its walls,
  - no part of the left arm or its gripper touching the rest of the robot (the model's collision shapes; the
    simulator itself has self-collisions off, so it would let the arm pass through the body),
  - the hand and the rod above the table's top wherever they are over the table (the dataset's scene).

Used by eval_starts.py and eval_sim_starts.py (--reachable N). Each start carries its joint angles, so the simulator
puts the robot there at once (no Cartesian move to the start that can fail).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import yaml

from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix

ROOT = Path(__file__).resolve().parents[2]
LEFT_LINKS = ("link_left_arm_", "EE_BODY_L", "FT_SENSOR_L", "ee_finger_l")  # bodies of the left arm (not the left wheel)


class Robot:
    """The RB-Y1's kinematics and collision shapes, with the torso and right arm as in a demo."""

    def __init__(self, dataset: Path, torso_q, right_q, wrist_centre: float = 0.0):
        import mujoco
        from rbylearn.sim.models import rby1_mjcf_path
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(rby1_mjcf_path()))
        # The model has self-collisions off (contype 1, conaffinity 0 on every robot part): the simulator lets the arm
        # pass through the body. Our copy switches them on, to reject such starts (parent-child links never collide)
        self.m.geom_conaffinity[:] = self.m.geom_contype
        self.m.body_conaffinity[:] = self.m.body_contype  # (the broad phase uses the bodies' own copies of the flags)
        self.d = mujoco.MjData(self.m)
        self.left = [self.m.jnt_qposadr[self.m.joint(f"left_arm_{i}").id] for i in range(7)]
        self.limits = np.array([self.m.jnt_range[self.m.joint(f"left_arm_{i}").id] for i in range(7)])
        self.fixed = {self.m.jnt_qposadr[self.m.joint(f"torso_{i}").id]: v for i, v in enumerate(torso_q)}
        self.fixed |= {self.m.jnt_qposadr[self.m.joint(f"right_arm_{i}").id]: v for i, v in enumerate(right_q)}
        self.torso_q, self.right_q = np.asarray(torso_q), np.asarray(right_q)
        # left_arm_4 (the wrist) turns +-360 deg: angles a full turn apart give the same hand pose, but the simulator's
        # jump to a far one makes the wrist spin back and trips the joint-speed safety stop. Each drawn angle is moved
        # by whole turns to within half a turn of the demos' wrist angles
        self.wrist_centre = wrist_centre
        self.base, self.ee = self.m.body("base").id, self.m.body("EE_BODY_L").id
        self.left_bodies = {i for i in range(self.m.nbody) if self.m.body(i).name.startswith(LEFT_LINKS)}
        # The scene: the table, and where the rod sits in the hand
        text = re.sub(r"<!--.*?-->", "", (ROOT / json.loads((Path(dataset) / "dataset_config.json").read_text())["scene"]).read_text(), flags=re.S)
        table = re.search(r'<geom name="table_top"[^>]*pos="([^"]+)"[^>]*size="([^"]+)"', text)
        self.table_centre, self.table_half = (np.array([float(v) for v in table.group(k).split()]) for k in (1, 2))
        rod = re.search(r'<body name="rod@[^"]*" pos="([^"]+)" quat="([^"]+)"', text)
        self.rod_pos = np.array([float(v) for v in rod.group(1).split()])
        self.rod_R = quat_to_matrix(np.array([float(v) for v in rod.group(2).split()]))
        box = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
        self.low, self.high = np.array([box["x"][0], box["y"][0], box["z"][0]]), np.array([box["x"][1], box["y"][1], box["z"][1]])

    def _set(self, q_left) -> None:
        self.d.qpos[:] = self.m.qpos0
        for a, v in self.fixed.items():
            self.d.qpos[a] = v
        self.d.qpos[self.left] = q_left

    def pose(self, q_left) -> np.ndarray:
        """The left hand's pose [x, y, z, qw, qx, qy, qz] in the base frame (qw >= 0, as the course's data)."""
        self._set(q_left)
        self.mj.mj_kinematics(self.m, self.d)
        Rb, pb = self.d.xmat[self.base].reshape(3, 3), self.d.xpos[self.base]
        p = Rb.T @ (self.d.xpos[self.ee] - pb)
        q = matrix_to_quat(Rb.T @ self.d.xmat[self.ee].reshape(3, 3))
        return np.concatenate([p, q if q[0] >= 0 else -q])

    def self_collision(self, q_left) -> bool:
        """Whether the left arm or its gripper touches another part of the robot."""
        self._set(q_left)
        self.mj.mj_forward(self.m, self.d)
        for c in self.d.contact[:self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < 0 and (b1 in self.left_bodies) != (b2 in self.left_bodies) and 0 not in (b1, b2):
                return True
        return False

    def rod_points(self, pose) -> np.ndarray:
        """Points along the held rod's axis (its two ends and its centre), in the base frame."""
        R = quat_to_matrix(pose[3:7])
        centre, axis = pose[:3] + R @ self.rod_pos, R @ self.rod_R[:, 2]
        return centre + np.outer([-0.05, 0.0, 0.05], axis)

    def valid(self, q_left, pose, margin: float) -> str | None:
        """None if the robot can be there, else why not."""
        if np.any(pose[:3] < self.low + margin) or np.any(pose[:3] > self.high - margin):
            return "outside the workspace"
        top = self.table_centre[2] + self.table_half[2]
        for p in np.vstack([pose[None, :3], self.rod_points(pose)]):
            over = np.all(np.abs(p[:2] - self.table_centre[:2]) <= self.table_half[:2])
            if over and p[2] < top + 0.02:
                return "in the table"
        if self.self_collision(q_left):
            return "self-collision"
        return None

    def sample(self, n: int, rng: np.random.Generator, margin: float = 0.03, limit_margin_deg: float = 5.0,
               max_tries: int = 200000) -> tuple[list[dict], dict]:
        """n valid starts (pose and joints), and how many draws were rejected for each reason."""
        lo, hi = self.limits[:, 0] + np.radians(limit_margin_deg), self.limits[:, 1] - np.radians(limit_margin_deg)
        starts, rejected = [], {}
        for _ in range(max_tries):
            if len(starts) == n:
                break
            q = rng.uniform(lo, hi)
            q[4] = self.wrist_centre + (q[4] - self.wrist_centre + np.pi) % (2 * np.pi) - np.pi
            pose = self.pose(q)
            why = self.valid(q, pose, margin)
            if why:
                rejected[why] = rejected.get(why, 0) + 1
            else:
                starts.append({"pose": pose, "left_arm_q": q})
        return starts, rejected


def robot_for(dataset: Path, episodes: list) -> Robot:
    """The robot with the torso and right arm as in the first demo (they don't move in this dataset)."""
    e = episodes[0]
    wrist = np.concatenate([x["left.arm.joints.position"][:, 4] for x in episodes])
    return Robot(dataset, e["torso.joints.position"][0], e["right.arm.joints.position"][0], wrist_centre=float(np.mean(wrist)))
