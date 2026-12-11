"""
Evaluate a policy (PUMA, or several to compare) from start poses out of the training distribution: outside the demos'
starts and outside the box where PUMA's losses sample their random states.

Starts. PUMA's stability and boundary losses sample states uniformly in the normalised [-1, 1]^7: with the course's
min-max normalisation, the positions fill the bounding box of the training positions ("PUMA's box"), and the
quaternions cover every orientation (a unit quaternion's numbers are always in [-1, 1]). So a state is out of that
region only by its position. Every start here has its position outside PUMA's box, between --out-min-cm and
--out-max-cm from it, and so also outside the demos' starts (which are inside the box); its orientation is the nearest
training demo start's, turned by --rot-min-deg to --rot-max-deg in a random direction. The positions are kept to a
region the hand can reasonably be in (plain geometry, no robot model): inside the safety workspace box (--margin from its
walls), within --reach-m of the left shoulder (the arm reaches 0.69 m at full stretch, the demos 0.64 m), in front of
the torso (x >= --min-x-m), and not in or under the table (over the table, at least --table-clearance-m above its top).

Rollouts. The course's own kinematic rollout() (src/rbylearn/learning/evaluation.py) for --duration s: the learned
vector field itself, no simulator. The demos' own starts are rolled out too, as the in-distribution reference.

Success: the end effector ends in the goal region, within --region-pos-cm and --region-rot-deg of the attractor: the
goal PUMA is trained to (the mean of the training demos' last poses, which the bent demos end at). The default, 1 cm and
5 deg, is where the rod still drops into the container: with the course's rod test (the rod as held, its tip at most
1.5 cm off the container's axis to drop in without touching the walls), 100% of the poses 1 cm and 2 deg from the goal
pass, 96% at 1 cm and 3 deg, 87% at 1 cm and 5 deg, against 37% at 2 cm. The rod test at each rollout's end is reported
too. Outcomes: converged (in the region at the end), stopped elsewhere (settled outside it), still moving, left the
workspace, diverged.

    python student/tools/eval_ood.py                                     # PUMA's best_bent.pt, 300 starts
    python student/tools/eval_ood.py --policy puma=policies/puma_policy/checkpoints/best_bent.pt \\
        --policy baseline=policies/policy_baseline/checkpoints/best.pt   # both, from the same starts

Writes to --out (default results/ood_eval): summary.md, results.json, rollouts.csv, paths.npz, the plots
(starts_distribution.png, starts_offsets.png, outcomes_starts.png, rollouts_<policy>.png, final_errors.png,
success_vs_distance.png, <focus>_failures.png, <focus>_failures_time.png) and interactive.html (interactive_plot.py).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from rbylearn.learning.data import load_dataset
from rbylearn.learning.evaluation import moved_arms, rollout, start_context
from rbylearn.learning.policies import load_policy
from rbylearn.preprocessing.steps import Normalize
from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix, so3_exp, so3_log

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICIES = ["puma=policies/puma_policy/checkpoints/best_bent.pt"]
SHOULDER = np.array([0.0, 0.22, 1.165])  # m, the left arm's shoulder (link_left_arm_1) in the base frame; the torso never moves in the demos


# ----------------------------------------------------------------------------------------------------- helpers
def rotation_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Angle (deg) of the rotation between two unit quaternions (sign-invariant)."""
    return float(np.rad2deg(np.linalg.norm(so3_log(quat_to_matrix(q1) @ quat_to_matrix(q2).T))))


def mean_pose(poses: np.ndarray) -> np.ndarray:
    """Mean position and (sign-aligned, renormalised) mean quaternion of (N, 7) poses."""
    q = poses[:, 3:7] * np.sign(poses[:, 3:7] @ poses[0, 3:7])[:, None]
    q = q.mean(0)
    return np.concatenate([poses[:, :3].mean(0), q / np.linalg.norm(q)])


def random_direction(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


# The course's success test (copied from scripts/evaluate_sim.py, same numbers): the rod's tip (its centre plus half its
# length along its z axis) must lie within the container's radius of its axis and within its length
ROD_HALF_LENGTH = 0.05
CONTAINER_RADIUS, CONTAINER_HALF_LENGTH = 0.035, 0.09
# Clearance: the container's walls stand at 3.2 cm from its axis and are 0.6 cm thick (the scene's container_wall_*), so
# its inside is 2.9 cm in radius; the rod is 1.4 cm in radius, so its tip can sit at most 1.5 cm off the axis to drop in
CLEAR_OFFSET = 0.029 - 0.014


def rod_in_hand(dataset: Path) -> np.ndarray:
    """The rod's pose in the left hand's frame (4x4), from the dataset's scene (its body "rod@...": pos and quat)."""
    import re
    scene = json.loads((Path(dataset) / "dataset_config.json").read_text())["scene"]
    text = (ROOT / scene).read_text()
    body = re.search(r'<body name="rod@[^"]*" pos="([^"]+)" quat="([^"]+)"', text)
    T = np.eye(4)
    T[:3, 3] = [float(v) for v in body.group(1).split()]
    T[:3, :3] = quat_to_matrix(np.array([float(v) for v in body.group(2).split()]))
    return T


def rod_check(hand: np.ndarray, container: np.ndarray, T_rod_in_hand: np.ndarray) -> dict:
    """The rod as held at this hand pose, against the container: the course's test, how far its tip is off the
    container's axis, and how tilted it is from the container's axis."""
    T_hand = np.eye(4)
    T_hand[:3, :3], T_hand[:3, 3] = quat_to_matrix(hand[3:7] / np.linalg.norm(hand[3:7])), hand[:3]
    T_rod = T_hand @ T_rod_in_hand
    tip = T_rod[:3, 3] + ROD_HALF_LENGTH * T_rod[:3, 2]
    centre, axis = container[:3], quat_to_matrix(container[3:7] / np.linalg.norm(container[3:7]))[:, 2]
    along = float((tip - centre) @ axis)
    radial = float(np.linalg.norm(tip - centre - along * axis))
    tilt = float(np.degrees(np.arccos(np.clip(-T_rod[:3, 2] @ axis, -1, 1))))  # the rod points down into the opening
    inside = abs(along) < CONTAINER_HALF_LENGTH and radial < CONTAINER_RADIUS
    return {"rod_inside": bool(inside), "rod_clear": bool(inside and radial < CLEAR_OFFSET),
            "rod_depth_m": CONTAINER_HALF_LENGTH - along, "rod_tip_offset_m": radial, "rod_tilt_deg": tilt}
COLORS = {"converged": "#2ca02c", "stopped elsewhere": "#ff7f0e", "still moving": "#9467bd", "left workspace": "#d62728",
          "diverged": "#000000"}


# ----------------------------------------------------------------------------------------------------- set-up
def position_box(saved: dict, feature: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half size (m) of the normalised position box [-1, 1]^3 of ``feature`` (min-max Normalize step)."""
    for step in saved["pipeline"].steps:
        if isinstance(step, Normalize) and step.method == "minmax" and feature in step.scale:
            return np.asarray(step.offset[feature][:3], float), np.asarray(step.scale[feature][:3], float)
    raise ValueError(f"No min-max normalisation of {feature} in the policy's pipeline")


def outside_box_distance(points: np.ndarray, centre: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Distance (m) of each position to the box (0 inside)."""
    return np.linalg.norm(np.maximum(0.0, np.abs(points[:, :3] - centre) - half), axis=1)


def table_top(dataset: Path) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half size (m) of the table's top, from the dataset's scene (its geom "table_top")."""
    import re
    scene = json.loads((Path(dataset) / "dataset_config.json").read_text())["scene"]
    geom = re.search(r'<geom name="table_top"[^>]*pos="([^"]+)"[^>]*size="([^"]+)"', (ROOT / scene).read_text())
    return tuple(np.array([float(v) for v in geom.group(k).split()]) for k in (1, 2))


def reasonable(p: np.ndarray, low, high, margin, reach, min_x, table, clearance) -> bool:
    """Whether the hand can reasonably be at position p: in the workspace, within reach, in front of the torso, and not
    in or under the table."""
    centre, half = table
    over_table = np.all(np.abs(p[:2] - centre[:2]) <= half[:2] + clearance)
    return bool(np.all(p >= low + margin) and np.all(p <= high - margin) and np.linalg.norm(p - SHOULDER) <= reach
                and p[0] >= min_x and not (over_table and p[2] < centre[2] + half[2] + clearance))


def nearest_rotation_deg(q: np.ndarray, pool: np.ndarray) -> float:
    """Smallest rotation (deg) from ``q`` to any of the ``pool``'s orientations."""
    return min(rotation_deg(q, p[3:7]) for p in pool)


def sample_starts(train_starts, train_ids, rng, n, centre, half, out_range, rot_range, region):
    """``n`` starts: a position drawn uniformly where it is ``out_range`` (m) outside PUMA's box and ``region(p)`` accepts
    it, and the nearest training start's orientation turned by U(rot_range) deg in a random direction (base frame)."""
    lo, hi = centre - half - out_range[1], centre + half + out_range[1]
    starts = []
    while len(starts) < n:
        p = rng.uniform(lo, hi)
        out = float(outside_box_distance(p[None], centre, half)[0])
        if not out_range[0] <= out <= out_range[1] or not region(p):
            continue
        k = int(np.argmin(np.linalg.norm(train_starts[:, :3] - p, axis=1)))
        rot = float(rng.uniform(*rot_range))
        q = matrix_to_quat(so3_exp(np.deg2rad(rot) * random_direction(rng)) @ quat_to_matrix(train_starts[k, 3:7]))
        starts.append({"anchor_demo": train_ids[k], "pose": np.concatenate([p, q if q[0] >= 0 else -q]),
                       "outside_box_m": out, "rot_offset_deg": rot})
    return starts


# ----------------------------------------------------------------------------------------------------- metrics
def measure(path: np.ndarray, goal, region_pos, region_rot, settle_steps, low, high, dt, container, T_rod):
    """What one rollout did."""
    if not np.all(np.isfinite(path)):
        return {"outcome": "diverged", "success": False, "diverged": True, "settled": False, "left_workspace": True}
    pos_err = np.linalg.norm(path[:, :3] - goal[:3], axis=1)
    rot_err = np.array([rotation_deg(q, goal[3:7]) for q in path[:, 3:7]])
    inside = (pos_err <= region_pos) & (rot_err <= region_rot)
    moves = np.linalg.norm(np.diff(path[-settle_steps:, :3], axis=0), axis=1)
    out_ws = np.any((path[:, :3] < low) | (path[:, :3] > high), axis=1)
    rod = rod_check(path[-1], container, T_rod)
    r = {"diverged": False,
         "final_pos_error_m": float(pos_err[-1]), "final_rot_error_deg": float(rot_err[-1]),
         "success": bool(inside[-1]),
         "entered_region_s": float(np.argmax(inside) * dt) if inside.any() else None,
         "settled": bool(moves.max() < 1e-3),  # under 1 mm per step during the last second
         "left_workspace": bool(out_ws.any()),
         "left_workspace_s": float(np.argmax(out_ws) * dt) if out_ws.any() else None,  # the real robot slides along the wall there
         "rod_inside": rod["rod_inside"], "rod_clear": rod["rod_clear"], "rod_tip_offset_m": rod["rod_tip_offset_m"]}
    r["outcome"] = ("converged" if r["success"] else "left workspace" if r["left_workspace"] else
                    "stopped elsewhere" if r["settled"] else "still moving")
    return r


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"rollouts": 0}
    ok = [r for r in rows if not r["diverged"]]
    pct = lambda key, q: float(np.percentile([r[key] for r in ok], q)) if ok else float("nan")
    rate = lambda key: float(np.mean([bool(r.get(key)) for r in rows]))
    return {"rollouts": len(rows), "success_rate": rate("success"),
            "rod_clear_rate": rate("rod_clear"), "rod_inside_rate": rate("rod_inside"),
            "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in COLORS if any(r["outcome"] == o for r in rows)},
            "median_final_pos_error_cm": pct("final_pos_error_m", 50) * 100,
            "p90_final_pos_error_cm": pct("final_pos_error_m", 90) * 100,
            "median_final_rot_error_deg": pct("final_rot_error_deg", 50),
            "p90_final_rot_error_deg": pct("final_rot_error_deg", 90)}


# ----------------------------------------------------------------------------------------------------- plots
def box_edges(centre, half):
    """The 12 edges of a box, as pairs of corners."""
    c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + centre
    return [(c[i], c[j]) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(c[i] - c[j]) > 1e-9) == 1]


def draw_box(ax, centre, half, dims=None, **style):
    style = {"color": "k", "linestyle": "--", "linewidth": 1.0, **style}
    if dims is None:
        for a, b in box_edges(centre, half):
            ax.plot(*zip(a, b), **style)
    else:
        i, j = dims
        lo, hi = centre - half, centre + half
        ax.plot([lo[i], hi[i], hi[i], lo[i], lo[i]], [lo[j], lo[j], hi[j], hi[j], lo[j]], **style)


def set_equal_3d(ax, lo, hi):
    ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("z (m)")


def plot_all(out, names, starts, results, paths, episodes, train_ids, val_ids, feature, goal, centre, half,
             lo, hi, args, focus):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    train_starts = np.array([episodes[i][feature][0] for i in train_ids])
    val_starts = np.array([episodes[i][feature][0] for i in val_ids]) if val_ids else np.zeros((0, 7))
    S = np.array([s["pose"] for s in starts])
    projections = [((0, 1), "x (m)", "y (m)"), ((0, 2), "x (m)", "z (m)"), ((1, 2), "y (m)", "z (m)")]
    region = f"{args.region_pos_cm:g} cm and {args.region_rot_deg:g} deg"
    saved_files = []

    def save(fig, name):
        fig.savefig(out / name, dpi=130, bbox_inches="tight")
        plt.close(fig)
        saved_files.append(name)

    # 1. Where the starts are: the training starts, PUMA's box, the evaluated starts -------------------------------
    fig = plt.figure(figsize=(15, 11))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    for i in train_ids:
        ax.plot(*episodes[i][feature][:, :3].T, color="0.75", linewidth=0.8)
    ax.scatter(*S[:, :3].T, s=12, color="tab:red", alpha=0.8)
    ax.scatter(*train_starts[:, :3].T, s=70, color="tab:blue", edgecolor="k", depthshade=False)
    if len(val_starts):
        ax.scatter(*val_starts[:, :3].T, s=70, color="tab:cyan", marker="^", edgecolor="k", depthshade=False)
    ax.scatter(*goal[:3], s=200, color="k", marker="*")
    draw_box(ax, centre, half)
    set_equal_3d(ax, lo, hi)
    ax.set_title("3D view")
    for k, (dims, xl, yl) in enumerate(projections):
        ax = fig.add_subplot(2, 2, k + 2)
        for i in train_ids:
            ax.plot(*episodes[i][feature][:, dims].T, color="0.75", linewidth=0.8)
        ax.scatter(*S[:, dims].T, s=12, color="tab:red", alpha=0.8)
        ax.scatter(*train_starts[:, dims].T, s=70, color="tab:blue", edgecolor="k", zorder=5)
        if len(val_starts):
            ax.scatter(*val_starts[:, dims].T, s=70, color="tab:cyan", marker="^", edgecolor="k", zorder=5)
        ax.scatter(*goal[list(dims)], s=200, color="k", marker="*", zorder=6)
        draw_box(ax, centre, half, dims)
        ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_aspect("equal"), ax.grid(alpha=0.3)
    handles = [Line2D([], [], color="0.75", label="training demos"),
               Line2D([], [], marker="o", ls="", color="tab:blue", markeredgecolor="k", ms=9, label=f"training demo starts ({len(train_ids)})"),
               Line2D([], [], marker="^", ls="", color="tab:cyan", markeredgecolor="k", ms=9, label=f"validation demo starts ({len(val_ids)})"),
               Line2D([], [], color="k", ls="--", label="PUMA's sampled region: the normalised box [-1, 1]^3"),
               Line2D([], [], marker="o", ls="", color="tab:red", label=f"evaluated starts ({len(starts)})"),
               Line2D([], [], marker="*", ls="", color="k", ms=14, label="goal (the attractor)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Start positions: the training starts, PUMA's sampled box, and the {len(starts)} evaluated starts "
                 f"({args.out_min_cm:g}-{args.out_max_cm:g} cm outside the box, turned {args.rot_min_deg:g}-{args.rot_max_deg:g} deg)")
    fig.subplots_adjust(bottom=0.09)
    save(fig, "starts_distribution.png")

    # 2. How far the starts are from the training data -------------------------------------------------------------
    own = [(min(np.linalg.norm(p[:3] - o[:3]) for j, o in enumerate(train_starts) if j != k),
            min(rotation_deg(p[3:7], o[3:7]) for j, o in enumerate(train_starts) if j != k)) for k, p in enumerate(train_starts)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].hist([s["outside_box_m"] * 100 for s in starts], bins=25, color="tab:red", alpha=0.8)
    axes[0].set_xlabel("distance outside PUMA's sampled box (cm)")
    axes[0].set_title("Outside the sampled region")
    axes[1].hist([s["nearest_train_start_m"] * 100 for s in starts], bins=25, color="tab:red", alpha=0.8, label="evaluated starts")
    axes[2].hist([s["nearest_train_start_rot_deg"] for s in starts], bins=25, color="tab:red", alpha=0.8)
    for d, a in own:
        axes[1].axvline(d * 100, color="tab:blue", alpha=0.6)
        axes[2].axvline(a, color="tab:blue", alpha=0.6)
    axes[1].set_xlabel("distance to the nearest training start (cm)")
    axes[1].set_title("Position (blue: each training start to its nearest other one)")
    axes[2].set_xlabel("rotation to the nearest training start's orientation (deg)")
    axes[2].set_title("Orientation (blue: the same, for the training starts)")
    axes[1].legend()
    for a in axes:
        a.set_ylabel("starts"), a.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, "starts_offsets.png")

    # 3. Which starts succeed, per policy --------------------------------------------------------------------------
    fig, axes = plt.subplots(len(names), 3, figsize=(16, 5 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        outcome = [r["outcome"] for r in results[name]]
        rate = np.mean([r["success"] for r in results[name]])
        for col, (dims, xl, yl) in enumerate(projections):
            ax = axes[row, col]
            for o, c in COLORS.items():
                m = np.array([x == o for x in outcome])
                if m.any():
                    ax.scatter(*S[m][:, dims].T, s=12, color=c, label=f"{o} ({m.sum()})" if col == 0 else None, alpha=0.8)
            ax.scatter(*train_starts[:, dims].T, s=60, facecolor="none", edgecolor="tab:blue", linewidth=1.5,
                       label="training starts" if col == 0 else None)
            ax.scatter(*goal[list(dims)], s=200, color="k", marker="*")
            draw_box(ax, centre, half, dims)
            ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_aspect("equal"), ax.grid(alpha=0.3)
        axes[row, 0].set_title(f"{name}: {rate:.0%} converged", loc="left", fontweight="bold")
        axes[row, 0].legend(fontsize=8, loc="best")
    fig.suptitle(f"Outcome by start position (goal region: {region})")
    fig.tight_layout()
    save(fig, "outcomes_starts.png")

    # 4. Rollouts, per policy --------------------------------------------------------------------------------------
    rng = np.random.default_rng(args.seed + 1)
    shown = sorted(rng.permutation(len(starts))[:args.plot_rollouts])
    view_lo, view_hi = lo - 0.1, hi + 0.1
    for name in names:
        fig = plt.figure(figsize=(9, 8))
        ax = fig.add_subplot(projection="3d")
        for i in train_ids:
            ax.plot(*episodes[i][feature][:, :3].T, color="0.6", linewidth=1.2)
        for k in shown:
            p = paths[name][k]
            p = p[np.all(np.isfinite(p), axis=1)]
            outside = np.flatnonzero(np.any((p[:, :3] < view_lo) | (p[:, :3] > view_hi), axis=1))
            p = p[:outside[0]] if len(outside) else p
            if len(p) < 2:
                continue
            c = COLORS[results[name][k]["outcome"]]
            ax.plot(*p[:, :3].T, color=c, linewidth=0.8, alpha=0.8)
            ax.scatter(*p[0, :3], color=c, s=8)
        ax.scatter(*goal[:3], s=200, color="k", marker="*")
        draw_box(ax, centre, half)
        set_equal_3d(ax, view_lo, view_hi)
        ax.legend(handles=[Line2D([], [], color=c, label=o) for o, c in COLORS.items()] +
                  [Line2D([], [], color="0.6", label="training demos"), Line2D([], [], color="k", ls="--", label="PUMA's sampled box")],
                  fontsize=8, loc="upper left")
        ax.set_title(f"{name}: {len(shown)} of the {len(starts)} rollouts (cut where they leave the view)")
        save(fig, f"rollouts_{name}.png")

    # 5. Final errors to the attractor -----------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name in names:
        for ax, key, scale in ((axes[0], "final_pos_error_m", 100), (axes[1], "final_rot_error_deg", 1)):
            v = np.sort([r[key] * scale if not r["diverged"] else np.inf for r in results[name]])
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", label=name)
    axes[0].axvline(args.region_pos_cm, color="k", ls="--", label="goal region")
    axes[1].axvline(args.region_rot_deg, color="k", ls="--")
    axes[0].set_xscale("log"), axes[1].set_xscale("log")
    axes[0].set_xlabel("final position error to the attractor (cm)"), axes[1].set_xlabel("final rotation error to the attractor (deg)")
    for a in axes:
        a.set_ylabel("fraction of rollouts (cumulative)"), a.grid(alpha=0.3, which="both"), a.set_ylim(0, 1.02)
    axes[0].legend()
    fig.tight_layout()
    save(fig, "final_errors.png")

    # 6. Success rate against how far out the start is -------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    measures = [(np.array([s["outside_box_m"] * 100 for s in starts]), "start's distance outside PUMA's box (cm)"),
                (np.array([s["rot_offset_deg"] for s in starts]), "start turned from the nearest training start (deg)"),
                (np.array([s["start_pos_error_to_goal_m"] * 100 for s in starts]), "start's distance to the goal (cm)")]
    width = 0.8 / len(names)
    for n_i, name in enumerate(names):
        succ = np.array([r["success"] for r in results[name]])
        for ax, (values, xl) in zip(axes, measures):
            bins = np.quantile(values, np.linspace(0, 1, 6))  # 5 bins with as many starts each
            idx = np.clip(np.digitize(values, bins) - 1, 0, len(bins) - 2)
            rates = [succ[idx == b].mean() if np.any(idx == b) else np.nan for b in range(len(bins) - 1)]
            ax.bar(np.arange(len(rates)) + (n_i - (len(names) - 1) / 2) * width, rates, width, label=name)
            ax.set_xticks(range(len(rates)), [f"{bins[b]:.0f}-{bins[b + 1]:.0f}" for b in range(len(rates))])
            ax.set_xlabel(xl)
    for a in axes:
        a.set_ylabel("converged"), a.set_ylim(0, 1.05), a.grid(alpha=0.3, axis="y")
    axes[0].legend()
    fig.suptitle(f"Success rate (goal region: {region}) against how far the start is from the training data")
    fig.tight_layout()
    save(fig, "success_vs_distance.png")

    # 7. Failure examples of the focus policy: the rollouts that did not converge -----------------------------------
    if focus in names:
        fails = [k for k, r in enumerate(results[focus]) if not r["success"]]
        if len(fails) > args.examples:  # spread over the sorted list, so not only the most extreme
            fails = [fails[int(round(i))] for i in np.linspace(0, len(fails) - 1, args.examples)]
        other = [n for n in names if n != focus]
        if fails:
            cols = min(3, len(fails))
            rows = int(np.ceil(len(fails) / cols))
            fig = plt.figure(figsize=(6.5 * cols, 6 * rows))
            for j, k in enumerate(fails):
                ax = fig.add_subplot(rows, cols, j + 1, projection="3d")
                for i in train_ids:
                    ax.plot(*episodes[i][feature][:, :3].T, color="0.8", linewidth=0.8)
                p = paths[focus][k]
                p = p[np.all(np.isfinite(p), axis=1)]
                cut = np.flatnonzero(~np.all((p[:, :3] > lo - 0.4) & (p[:, :3] < hi + 0.4), axis=1))
                p = p[:cut[0]] if len(cut) else p
                ax.plot(*p[:, :3].T, color="tab:red", linewidth=1.8)
                for o in other:
                    q = paths[o][k]
                    q = q[np.all(np.isfinite(q), axis=1)]
                    q_cut = np.flatnonzero(~np.all((q[:, :3] > lo - 0.4) & (q[:, :3] < hi + 0.4), axis=1))
                    q = q[:q_cut[0]] if len(q_cut) else q
                    ax.plot(*q[:, :3].T, color="0.3", ls=":", linewidth=1.2)
                ax.scatter(*p[0, :3], color="k", s=30)
                ax.scatter(*goal[:3], s=180, color="k", marker="*")
                draw_box(ax, centre, half)
                vis = np.vstack([p[:, :3], lo[None], hi[None]])
                set_equal_3d(ax, vis.min(0) - 0.05, vis.max(0) + 0.05)
                r, s = results[focus][k], starts[k]
                ot = "; ".join(f"{o}: {results[o][k]['outcome']}" for o in other)
                ax.set_title(f"start #{k}: {s['outside_box_m'] * 100:.0f} cm outside the box, turned {s['rot_offset_deg']:.0f} deg\n"
                             f"{focus}: {r['outcome']}, ends {r.get('final_pos_error_m', np.nan) * 100:.1f} cm / "
                             f"{r.get('final_rot_error_deg', np.nan):.1f} deg from the goal" + (f"\n({ot})" if ot else ""), fontsize=9)
            fig.legend(handles=[Line2D([], [], color="tab:red", lw=2, label=focus)] +
                       [Line2D([], [], color="0.3", ls=":", label=f"{o}, same start") for o in other] +
                       [Line2D([], [], color="0.8", label="training demos"), Line2D([], [], color="k", ls="--", label="PUMA's sampled box")],
                       loc="lower center", ncol=5, frameon=False)
            fig.suptitle(f"{focus}: failure examples ({sum(not r['success'] for r in results[focus])} of {len(starts)} did not converge)")
            fig.subplots_adjust(bottom=0.06)
            save(fig, f"{focus}_failures.png")

            # The same examples over time: distance to the goal
            fig, ax = plt.subplots(figsize=(8, 4.5))
            for j, k in enumerate(fails):
                p = paths[focus][k]
                with np.errstate(invalid="ignore"):
                    ax.plot(np.arange(len(p)) * args.dt, np.linalg.norm(p[:, :3] - goal[:3], axis=1) * 100, color=f"C{j}", label=f"start #{k}")
            ax.axhline(args.region_pos_cm, color="k", ls="--", label="goal region")
            ax.set_xlabel("time (s)"), ax.set_ylabel("distance to the goal (cm)"), ax.set_yscale("log"), ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=8)
            ax.set_title(f"{focus}: the failure examples over time")
            fig.tight_layout()
            save(fig, f"{focus}_failures_time.png")
    return saved_files


# ----------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", help="name=checkpoint, once per policy (default: puma=best_bent.pt)")
    parser.add_argument("--focus", default="puma", help="the policy whose failures are drawn")
    parser.add_argument("--n", type=int, default=300, help="evaluated starts")
    parser.add_argument("--out-min-cm", type=float, default=3.0, help="cm: the starts' least distance outside PUMA's box")
    parser.add_argument("--out-max-cm", type=float, default=25.0, help="cm: their largest")
    parser.add_argument("--rot-min-deg", type=float, default=10.0, help="deg: the least turn from the nearest training start")
    parser.add_argument("--rot-max-deg", type=float, default=45.0)
    parser.add_argument("--margin", type=float, default=0.03, help="m: starts closer than this to the workspace walls are drawn again")
    parser.add_argument("--reach-m", type=float, default=0.65, help="m: the starts' largest distance from the left shoulder")
    parser.add_argument("--min-x-m", type=float, default=0.10, help="m: the starts' least x (in front of the torso)")
    parser.add_argument("--table-clearance-m", type=float, default=0.05, help="m: least height above the table's top, over it")
    parser.add_argument("--region-pos-cm", type=float, default=1.0, help="goal region: position")
    parser.add_argument("--region-rot-deg", type=float, default=5.0, help="goal region: orientation")
    parser.add_argument("--duration", type=float, default=25.0, help="s per rollout (the course's run times out at 25 s)")
    parser.add_argument("--examples", type=int, default=6, help="failure examples drawn")
    parser.add_argument("--plot-rollouts", type=int, default=80, help="rollouts drawn per policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "ood_eval")
    args = parser.parse_args()

    # Policies (all on the same dataset; the first one's split, and the focus policy's normalisation, define the data)
    specs = [s.split("=", 1) for s in (args.policy or DEFAULT_POLICIES)]
    policies = {}
    for name, path in specs:
        path = Path(path) if Path(path).is_absolute() else ROOT / path
        if not path.exists():
            raise SystemExit(f"{name}: no checkpoint {path} (train it first, or give --policy {name}=<checkpoint>)")
        policies[name] = load_policy(path)
        print(f"Loaded {name}: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    names = list(policies)
    first = policies[names[0]]
    feature = f"{moved_arms(first)[0]}.ee.pose"
    dataset = first["config"]["dataset"]
    if any(p["config"]["dataset"] != dataset for p in policies.values()):
        raise SystemExit("The policies were trained on different datasets")
    episodes = load_dataset(ROOT / dataset)
    first_path = ROOT / specs[0][1]
    run_folder = first_path.parent.parent if first_path.parent.name == "checkpoints" else first_path.parent
    split = json.loads((run_folder / "split.json").read_text()) if (run_folder / "split.json").exists() else \
        {"training": list(range(len(episodes))), "validation": []}
    train_ids, val_ids = split["training"], split.get("validation", [])

    goal = mean_pose(np.array([episodes[i][feature][-1] for i in train_ids]))  # PUMA's attractor: the bent demos' end
    centre, half = position_box(policies[args.focus] if args.focus in policies else first, feature)
    box = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
    low, high = np.array([box["x"][0], box["y"][0], box["z"][0]]), np.array([box["x"][1], box["y"][1], box["z"][1]])
    dt = float(first["dt"])
    args.dt = dt
    n_steps, settle_steps = int(round(args.duration / dt)), int(round(1.0 / dt))
    region_pos, region_rot = args.region_pos_cm / 100, args.region_rot_deg
    container = load_dataset(ROOT / dataset, features=["container.pose"])[0]["container.pose"][-1]  # fixed in this dataset
    T_rod = rod_in_hand(ROOT / dataset)
    print(f"Attractor (goal) {np.round(goal, 3)}; goal region {args.region_pos_cm:g} cm / {args.region_rot_deg:g} deg")
    print(f"PUMA's sampled box: x {centre[0] - half[0]:.3f}..{centre[0] + half[0]:.3f}, y {centre[1] - half[1]:.3f}.."
          f"{centre[1] + half[1]:.3f}, z {centre[2] - half[2]:.3f}..{centre[2] + half[2]:.3f} m")

    # Starts: outside PUMA's box, in a region the hand can reasonably be in
    train_starts = np.array([episodes[i][feature][0] for i in train_ids])
    table = table_top(ROOT / dataset)
    region = lambda p: reasonable(p, low, high, args.margin, args.reach_m, args.min_x_m, table, args.table_clearance_m)
    starts = sample_starts(train_starts, train_ids, np.random.default_rng(args.seed), args.n, centre, half,
                           (args.out_min_cm / 100, args.out_max_cm / 100), (args.rot_min_deg, args.rot_max_deg), region)
    for s in starts:
        d = np.linalg.norm(train_starts[:, :3] - s["pose"][:3], axis=1)
        s["nearest_train_start_m"] = float(d.min())
        s["nearest_train_start_rot_deg"] = nearest_rotation_deg(s["pose"][3:7], train_starts)
        s["start_pos_error_to_goal_m"] = float(np.linalg.norm(s["pose"][:3] - goal[:3]))
        s["start_rot_error_to_goal_deg"] = rotation_deg(s["pose"][3:7], goal[3:7])

    # Rollouts: from the evaluated starts, and from the demos' own starts (reference)
    metric_args = (goal, region_pos, region_rot, settle_steps, low, high, dt, container, T_rod)
    results, demo_results, paths = {}, {}, {}
    for name, saved in policies.items():
        results[name], paths[name] = [], []
        for k, s in enumerate(starts):
            with np.errstate(all="ignore"):
                path = rollout(saved, s["pose"], n_steps, context=start_context(episodes[s["anchor_demo"]], [feature]))
            r = {"start": k, **{key: v for key, v in s.items() if key != "pose"}, **measure(path, *metric_args)}
            results[name].append(r)
            paths[name].append(path)
            if (k + 1) % 50 == 0:
                print(f"  {name}: {k + 1}/{len(starts)}, converged so far {np.mean([x['success'] for x in results[name]]):.0%}")
        demo_results[name] = []
        for i in range(len(episodes)):
            with np.errstate(all="ignore"):
                path = rollout(saved, episodes[i][feature][0], n_steps, context=start_context(episodes[i], [feature]))
            demo_results[name].append({"demo": i, "split": "training" if i in train_ids else "validation", **measure(path, *metric_args)})

    # Save
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: {"evaluated starts": summarise(results[name]),
                      "demo starts (reference)": summarise(demo_results[name])} for name in names}
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    (out / "results.json").write_text(json.dumps(
        {"policies": {n: p for n, p in specs}, "dataset": dataset, "split": split, "settings": settings,
         "goal": goal.tolist(), "sampled_box": {"centre": centre.tolist(), "half_size": half.tolist()}, "summary": summary,
         "starts": [{**{k: v for k, v in s.items() if k != "pose"}, "pose": s["pose"].tolist()} for s in starts],
         "rollouts": results, "demo_rollouts": demo_results}, indent=1, default=float))
    keys = [k for k in results[names[0]][0] if k not in ("start",)]
    with open(out / "rollouts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "start"] + keys)
        for name in names:
            for r in results[name]:
                w.writerow([name, r["start"]] + [r.get(k) for k in keys])
    np.savez_compressed(out / "paths.npz", starts=np.array([s["pose"] for s in starts]),
                        **{name: np.array(paths[name]) for name in names})

    S = np.array([s["pose"][:3] for s in starts])
    demo_cloud = np.concatenate([episodes[i][feature][:, :3] for i in train_ids])
    files = plot_all(out, names, starts, results, paths, episodes, train_ids, val_ids, feature, goal, centre, half,
                     np.minimum(demo_cloud.min(0), S.min(0)) - 0.05, np.maximum(demo_cloud.max(0), S.max(0)) + 0.05, args, args.focus)
    from interactive_plot import build  # same folder
    build(out / "interactive.html", out)
    files.append("interactive.html")

    # Report
    def fmt(x, pct=False):
        return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.0%}" if pct else f"{x:.1f}")
    lines = [f"# Out-of-distribution evaluation\n",
             f"- Policies: " + ", ".join(f"**{n}** (`{p}`)" for n, p in specs),
             f"- {len(starts)} starts, every one outside PUMA's sampled box (x {centre[0] - half[0]:.3f}..{centre[0] + half[0]:.3f}, "
             f"y {centre[1] - half[1]:.3f}..{centre[1] + half[1]:.3f}, z {centre[2] - half[2]:.3f}..{centre[2] + half[2]:.3f} m) by "
             f"{args.out_min_cm:g}-{args.out_max_cm:g} cm (median {np.median([s['outside_box_m'] for s in starts]) * 100:.0f} cm), "
             f"turned {args.rot_min_deg:g}-{args.rot_max_deg:g} deg from the nearest training start; "
             f"{np.median([s['nearest_train_start_m'] for s in starts]) * 100:.0f} cm from the nearest training start (median)",
             f"- Start region: in the workspace, within {args.reach_m:g} m of the left shoulder, x >= {args.min_x_m:g} m, "
             f"over the table at least {args.table_clearance_m * 100:g} cm above its top",
             f"- Kinematic rollouts of {args.duration:g} s (dt {dt:g} s), no simulator",
             f"- Success: the end effector ends within {args.region_pos_cm:g} cm and {args.region_rot_deg:g} deg of the attractor "
             f"(the goal, the mean of the training demos' last poses)\n",
             "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [("Converged (ends in the goal region)", lambda s: fmt(s["evaluated starts"]["success_rate"], True)),
            ("Rod drops in cleanly at the end (course's rod test)", lambda s: fmt(s["evaluated starts"]["rod_clear_rate"], True)),
            ("Median final error (cm / deg)", lambda s: f"{fmt(s['evaluated starts']['median_final_pos_error_cm'])} / "
                                                         f"{fmt(s['evaluated starts']['median_final_rot_error_deg'])}"),
            ("90th percentile final error (cm / deg)", lambda s: f"{fmt(s['evaluated starts']['p90_final_pos_error_cm'])} / "
                                                                  f"{fmt(s['evaluated starts']['p90_final_rot_error_deg'])}"),
            ("Outcomes", lambda s: ", ".join(f"{o} {c}" for o, c in s["evaluated starts"]["outcomes"].items())),
            ("Reference: converged from the demos' own starts", lambda s: fmt(s["demo starts (reference)"]["success_rate"], True))]
    lines += [f"| {label} | " + " | ".join(f(summary[n]) for n in names) + " |" for label, f in rows]
    lines += ["", "Plots: " + ", ".join(f"`{f}`" for f in files)]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
