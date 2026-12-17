from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from rbylearn.utils.geometry import quat_to_matrix, so3_log

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "student"))
FEATURE = "left.ee.pose"
DATASET = "datasets/insertion_fixed_container_pose"
STARTS = ROOT / "student" / "starts.json"
EVAL_DATASET = ROOT / "datasets" / "eval_starts"

REGION_POS_M, REGION_ROT_DEG = 0.01, 5.0
SIM_PER_CELL = 12  # simulator starts per coarse cell: 9 x 12 = 108
STILL_SPEED_M_S, STILL_SPEED_DEG_S, STILL_S = 0.002, 0.5, 1.0

DEFAULT_POLICIES = ["baseline=policies/policy_baseline_bent/checkpoints/best.pt",
                    "puma=policies/policy_puma_bent/checkpoints/best.pt",
                    "puma_tuned=policies/policy_puma_tuned/checkpoints/best.pt",
                    "snmode=policies/policy_snmode_bent_a1/checkpoints/epoch_1000.pt"]


def rotation_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Angle (deg) of the rotation between two unit quaternions (sign-invariant)."""
    return float(np.rad2deg(np.linalg.norm(so3_log(quat_to_matrix(q1) @ quat_to_matrix(q2).T))))


def rotations_deg(Q: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Angle (deg) between each quaternion of Q (N, 4) and q (4,) (sign-invariant)."""
    Q = Q / np.linalg.norm(Q, axis=-1, keepdims=True)
    return np.rad2deg(2 * np.arccos(np.clip(np.abs(Q @ (q / np.linalg.norm(q))), 0.0, 1.0)))


def mean_pose(poses: np.ndarray) -> np.ndarray:
    """Mean position and (sign-aligned, renormalised) mean quaternion of (N, 7) poses."""
    q = poses[:, 3:7] * np.sign(poses[:, 3:7] @ poses[0, 3:7])[:, None]
    q = q.mean(0)
    return np.concatenate([poses[:, :3].mean(0), q / np.linalg.norm(q)])


def goal_of(episodes: list[dict], train_ids: list[int]) -> np.ndarray:
    """The goal: the mean of the training demos' last poses."""
    return mean_pose(np.array([episodes[i][FEATURE][-1] for i in train_ids]))


def convergence(path: np.ndarray, goal: np.ndarray, dt) -> dict:
    """Whether a path (T, 7) ends in the region and stopped, when it entered the region, final errors."""
    t = np.arange(len(path)) * dt if np.isscalar(dt) else np.asarray(dt, float) - dt[0]
    if not np.all(np.isfinite(path)):
        return {"converged": False, "diverged": True, "inside": False, "stopped": False, "convergence_time_s": None,
                "final_pos_error_m": None, "final_rot_error_deg": None}
    pos_err = np.linalg.norm(path[:, :3] - goal[:3], axis=1)
    rot_err = rotations_deg(path[:, 3:7], goal[3:7])
    inside = (pos_err <= REGION_POS_M) & (rot_err <= REGION_ROT_DEG)
    last = t >= t[-1] - STILL_S
    steps = np.flatnonzero(last)[:-1]
    span = np.diff(t)[steps] if len(steps) else np.array([1.0])
    speed = np.linalg.norm(path[steps + 1, :3] - path[steps, :3], axis=1) / span if len(steps) else np.zeros(1)
    turn = np.array([rotation_deg(path[k + 1, 3:7], path[k, 3:7]) for k in steps]) / span if len(steps) else np.zeros(1)
    stopped = bool(speed.max() < STILL_SPEED_M_S and turn.max() < STILL_SPEED_DEG_S)
    outside = np.flatnonzero(~inside)
    entered = 0 if len(outside) == 0 else (outside[-1] + 1 if outside[-1] + 1 < len(path) else None)
    return {"converged": bool(inside[-1] and stopped), "diverged": False, "inside": bool(inside[-1]), "stopped": stopped,
            "convergence_time_s": float(t[entered]) if inside[-1] and stopped and entered is not None else None,
            "reached_time_s": float(t[entered]) if inside[-1] and entered is not None else None,
            "final_pos_error_m": float(pos_err[-1]), "final_rot_error_deg": float(rot_err[-1])}


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Dynamic time warping: mean distance between the aligned positions."""
    a, b = np.asarray(a, float)[:, :3], np.asarray(b, float)[:, :3]
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    n, m = d.shape
    cost = np.full((n + 1, m + 1), np.inf)
    length = np.zeros((n + 1, m + 1))
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k = int(np.argmin((cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            cost[i, j] = d[i - 1, j - 1] + cost[prev]
            length[i, j] = length[prev] + 1
    return float(cost[n, m] / length[n, m])


def bend_to_goal(demo: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """The demo (n, 7) bent linearly in time so it ends at the goal."""
    from rbylearn.utils.geometry import matrix_to_quat, so3_exp
    s = np.linspace(0.0, 1.0, len(demo))
    w = so3_log(quat_to_matrix(goal[3:]) @ quat_to_matrix(demo[-1, 3:]).T)
    out = np.array(demo, dtype=float, copy=True)
    out[:, :3] += s[:, None] * (goal[:3] - demo[-1, :3])
    for k in range(len(demo)):
        q = matrix_to_quat(so3_exp(s[k] * w) @ quat_to_matrix(demo[k, 3:]))
        out[k, 3:] = q if q[0] >= 0 else -q
    return out


def bent_demo(episode: dict, goal: np.ndarray) -> np.ndarray:
    """The demo's hand poses bent to end at the goal (as in the bent dataset)."""
    return bend_to_goal(episode[FEATURE], goal)


def parse_policies(specs: list[str] | None) -> dict[str, Path]:
    """name=checkpoint arguments (default DEFAULT_POLICIES) -> {name: checkpoint path}."""
    out = {}
    for spec in specs or DEFAULT_POLICIES:
        name, path = spec.split("=", 1)
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        if not path.exists():
            raise SystemExit(f"{name}: no checkpoint {path}")
        out[name] = path
    return out


def course_split() -> dict:
    """The course's training / validation split of DATASET (configs/defaults.yaml: 15% of the demos, seed 0)."""
    from rbylearn.learning.training import demo_split
    from rbylearn.project import load_project
    config = load_project()
    n = len([f for f in (ROOT / DATASET).glob("demo_*") if f.is_dir()])
    return demo_split(list(range(n)), config["preprocessing"], config.get("training", {}).get("seed", 0), ROOT / DATASET)


def run_split(checkpoint: Path) -> dict:
    """The training and validation demos of a policy's run (its split.json)."""
    return json.loads((checkpoint.parent.parent / "split.json").read_text())


def load_starts(path: Path = STARTS) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"No starts at {path}: run python student/tools/data/make_starts.py first")
    starts = json.loads(Path(path).read_text())
    for s in starts["starts"]:
        s["pose"] = np.asarray(s["pose"])
    return starts


def workspace() -> tuple[np.ndarray, np.ndarray]:
    """The safety workspace box (configs/safety_configs.yaml): low and high corners (m)."""
    import yaml
    box = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
    return np.array([box["x"][0], box["y"][0], box["z"][0]]), np.array([box["x"][1], box["y"][1], box["z"][1]])
