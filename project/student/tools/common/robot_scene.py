from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ARM = [f"left_arm_{i}" for i in range(7)]
FIXED = {"torso": [f"torso_{i}" for i in range(6)], "right_arm": [f"right_arm_{i}" for i in range(7)]}
EE_BODY = "EE_BODY_L"
HELD_ROD_GEOM = "rod_collision_in_hand"
FEATURES = {"torso": "torso.joints.position", "right_arm": "right.arm.joints.position", "left_arm": "left.arm.joints.position"}


SDK_LIMITS_DEG = ([-180.0, -1.0, -180.0, -150.0, -180.0, -90.0, -155.0], [180.0, 180.0, 180.0, 1.0, 180.0, 110.0, 155.0])


class RobotScene:
    """The robot and the scene in MuJoCo: forward kinematics of the left arm and whether the robot is valid there."""

    def __init__(self, scene: str = "scenes/insertion_fixed_container_pose.xml", model: str = "rby1a_1.0",
                 depth_tol: float = 0.005):
        from rbylearn.sim.simulation import load_model
        self.m = load_model(model, str(ROOT / scene))
        self.d = mujoco.MjData(self.m)
        self.depth_tol = depth_tol
        m = self.m
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in ARM])
        self.fixed_qadr = {c: np.array([m.jnt_qposadr[m.joint(j).id] for j in js]) for c, js in FIXED.items()}
        self.lo, self.hi = m.jnt_range[[m.joint(j).id for j in ARM]].T.copy()
        self.lo = np.maximum(self.lo, np.deg2rad(SDK_LIMITS_DEG[0]))
        self.hi = np.minimum(self.hi, np.deg2rad(SDK_LIMITS_DEG[1]))
        self.ee = m.body(EE_BODY).id
        self.robot_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(("link_", "EE_BODY", "ee_finger", "FT_SENSOR", "base"))}
        self.q_fixed = None

        free_rod = m.body("rod").id if "rod" in [m.body(b).name for b in range(m.nbody)] else -1
        names = {HELD_ROD_GEOM, "container_bottom", "table_top", "floor"}
        for g in range(m.ngeom):
            body = m.geom_bodyid[g]
            keep = (m.geom(g).name in names or m.geom(g).name.startswith("container_wall") or
                    (body in self.robot_bodies and m.geom_contype[g] != 0 and "wheel" not in m.body(body).name))
            if body == free_rod:
                keep = False
            m.geom_contype[g] = m.geom_conaffinity[g] = 1 if keep else 0
        for b in range(m.nbody):
            geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            m.body_contype[b] = m.body_conaffinity[b] = int(any(m.geom_contype[g] for g in geoms))
        self.allowed: dict[tuple[str, str], float] = {}
        table = m.geom("table_top").id
        self.table_centre, self.table_half = m.geom_pos[table].copy(), m.geom_size[table].copy()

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
        """Why the robot is not valid at the current joints (None: it is)."""
        top = self.table_centre[2] + self.table_half[2]
        for p in [self.d.xpos[self.ee], *self.rod_segment()]:
            if np.all(np.abs(p[:2] - self.table_centre[:2]) <= self.table_half[:2]) and p[2] < top + clearance:
                return "under the table"
        for (a, b), depth in self.contacts().items():
            if depth > self.allowed.get((a, b), 0.0) + self.depth_tol:
                return f"collision: {a} / {b}"
        return None

    def rod_segment(self) -> np.ndarray:
        """The held rod's axis, end to end (its collision capsule's), at the current joint positions."""
        g = self.m.geom(HELD_ROD_GEOM).id
        axis = self.d.geom_xmat[g].reshape(3, 3)[:, 2]
        half = self.m.geom_size[g][1] + self.m.geom_size[g][0]
        return np.array([self.d.geom_xpos[g] - half * axis, self.d.geom_xpos[g] + half * axis])
