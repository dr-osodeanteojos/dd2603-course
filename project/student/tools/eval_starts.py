"""
Offline stability test: roll a trained policy out from many start poses and check where it ends.

The starts are the demos' starts, each also perturbed `--copies` times (Gaussian noise on the position, a random
rotation on the orientation). Each rollout integrates the policy's velocities kinematically with the course's
own rollout() (src/rbylearn/learning/evaluation.py): no simulator, no collisions, no safety limits. So it tests
the learned vector field itself, which is what stability is about, but not whether the rod goes in.

    python student/tools/eval_starts.py                                   # evaluate: checkpoint of student/project.yaml
    python student/tools/eval_starts.py --checkpoint policies/policy_baseline_2/checkpoints/best.pt --copies 20

Per rollout it measures the final position and orientation error to the goal (the mean of the training demos'
last poses: the one point a stable policy should converge to) and to the start demo's own last pose, whether it
settled (barely moves in its last second: it stopped somewhere instead of running away), and whether it left the
safety workspace box (the offline rollout does not stop there, the robot would). No success threshold: whether a given
deviation still puts the rod in the container is only known in the simulator. Writes starts_evaluation.json and starts_rollouts.png next to
the checkpoint's run folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from rbylearn.learning.data import load_dataset
from rbylearn.learning.evaluation import _path_distance, moved_arms, rollout, start_context
from rbylearn.learning.policies import load_policy
from rbylearn.project import project_section
from rbylearn.utils.geometry import matrix_to_quat, quat_to_matrix, so3_exp, so3_log

ROOT = Path(__file__).resolve().parents[2]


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


def perturb(pose: np.ndarray, rng: np.random.Generator, pos: float, rot_deg: float, fixed: bool = False) -> np.ndarray:
    """The pose moved and turned (the rotation applied in the base frame). Gaussian: noise of std ``pos`` (m) and
    ``rot_deg`` (deg) per axis. ``fixed``: moved by exactly ``pos`` and turned by exactly ``rot_deg``, in random directions."""
    if fixed:
        p = pose[:3] + pos * random_direction(rng)
        turn = np.deg2rad(rot_deg) * random_direction(rng)
    else:
        p = pose[:3] + rng.normal(0.0, pos, 3)
        turn = rng.normal(0.0, np.deg2rad(rot_deg), 3)
    R = so3_exp(turn) @ quat_to_matrix(pose[3:7])
    q = matrix_to_quat(R)
    return np.concatenate([p, q if q[0] >= 0 else -q])


def main():
    settings = project_section("evaluate")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=settings.get("checkpoint"))
    parser.add_argument("--demos", default="validation", help='"validation", "training", "all" or a comma list, e.g. 2,11')
    parser.add_argument("--copies", type=int, default=10, help="perturbed starts per demo start (besides the start itself)")
    parser.add_argument("--pos-std", type=float, default=0.05, help="m, position noise of the perturbed starts")
    parser.add_argument("--rot-std-deg", type=float, default=15.0, help="deg per axis, rotation noise of the perturbed starts")
    parser.add_argument("--fixed", action="store_true", help="perturb by exactly --pos-std m and --rot-std-deg deg, in random directions")
    parser.add_argument("--tag", default="", help="suffix of the output files, e.g. _30cm_30deg")
    parser.add_argument("--duration", type=float, default=15.0, help="s per rollout (the demos take 4 to 6 s)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot", type=int, default=40, help="rollouts drawn in starts_rollouts.png (0: no plot)")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    saved = load_policy(checkpoint)
    arm = moved_arms(saved)[0]
    feature = f"{arm}.ee.pose"
    run_folder = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    dataset = saved["config"]["dataset"]
    episodes = load_dataset(dataset)
    split = json.loads((run_folder / "split.json").read_text()) if (run_folder / "split.json").exists() else \
        {"training": list(range(len(episodes))), "validation": []}
    if args.demos in ("validation", "training"):
        demos = split[args.demos]
    elif args.demos == "all":
        demos = list(range(len(episodes)))
    else:
        demos = [int(d) for d in args.demos.split(",")]
    if not demos:
        raise SystemExit(f"No {args.demos} demos for this policy: use --demos all or a list")

    goal = mean_pose(np.array([episodes[i][feature][-1] for i in split["training"]]))
    box = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
    low, high = np.array([box["x"][0], box["y"][0], box["z"][0]]), np.array([box["x"][1], box["y"][1], box["z"][1]])
    dt = saved["dt"]
    n_steps = int(round(args.duration / dt))
    settle_steps = int(round(1.0 / dt))
    rng = np.random.default_rng(args.seed)

    results, paths = [], {}
    for d in demos:
        e = episodes[d]
        demo = e[feature]
        context = start_context(e, [feature])
        starts = [("demo", demo[0])] + [("perturbed", perturb(demo[0], rng, args.pos_std, args.rot_std_deg, args.fixed)) for _ in range(args.copies)]
        for k, (kind, start) in enumerate(starts):
            with np.errstate(all="ignore"):
                path = rollout(saved, start, n_steps, context=context)
            finite = bool(np.all(np.isfinite(path)))
            end = path[-1]
            r = {"demo": d, "start": k, "kind": kind, "diverged": not finite,
                 "start_pos_error_m": float(np.linalg.norm(start[:3] - goal[:3])),
                 "start_rot_error_deg": rotation_deg(start[3:7], goal[3:7])}
            if finite:
                last_moves = np.linalg.norm(np.diff(path[-settle_steps:, :3], axis=0), axis=1)
                r.update({"final_pos_error_m": float(np.linalg.norm(end[:3] - goal[:3])),
                          "final_rot_error_deg": rotation_deg(end[3:7], goal[3:7]),
                          "final_pos_error_to_demo_end_m": float(np.linalg.norm(end[:3] - demo[-1, :3])),
                          "final_rot_error_to_demo_end_deg": rotation_deg(end[3:7], demo[-1, 3:7]),
                          "settled": bool(last_moves.max() < 1e-3),  # under 1 mm per step during the last second
                          "left_workspace": bool(np.any(path[:, :3] < low) or np.any(path[:, :3] > high))})
                if kind == "demo":
                    r["path_distance_m"] = _path_distance(demo, path)
                    r["straight_line_path_distance_m"] = _path_distance(demo, np.linspace(demo[0, :3], demo[-1, :3], 200))
                paths[f"demo {d} start {k}"] = path
            else:
                r.update({"settled": False, "left_workspace": True})
            results.append(r)
        print(f"demo {d}: {sum(r['settled'] for r in results if r['demo'] == d)}/{len(starts)} settled")

    def summary(rows):
        ok = [r for r in rows if not r["diverged"]]
        mean = lambda key: float(np.mean([r[key] for r in ok])) if ok else float("nan")
        pct = lambda key, q: float(np.percentile([r[key] for r in ok], q)) if ok else float("nan")
        out = {"rollouts": len(rows), "settled_rate": float(np.mean([r["settled"] for r in rows])),
               "diverged": int(sum(r["diverged"] for r in rows)),
               "left_workspace": int(sum(r["left_workspace"] for r in rows)),
               "final_pos_error_m": mean("final_pos_error_m"), "final_rot_error_deg": mean("final_rot_error_deg"),
               "final_pos_error_to_demo_end_m": mean("final_pos_error_to_demo_end_m"),
               "final_rot_error_to_demo_end_deg": mean("final_rot_error_to_demo_end_deg"),
               "median_final_pos_error_m": pct("final_pos_error_m", 50), "median_final_rot_error_deg": pct("final_rot_error_deg", 50),
               "p90_final_pos_error_m": pct("final_pos_error_m", 90), "p90_final_rot_error_deg": pct("final_rot_error_deg", 90)}
        with_path = [r for r in ok if "path_distance_m" in r]
        if with_path:
            out["path_distance_m"] = float(np.mean([r["path_distance_m"] for r in with_path]))
            out["straight_line_path_distance_m"] = float(np.mean([r["straight_line_path_distance_m"] for r in with_path]))
        return out

    report = {"checkpoint": str(checkpoint), "dataset": dataset, "demos": demos, "settings": vars(args) | {"checkpoint": str(checkpoint)},
              "goal": goal.tolist(),
              "summary": {"demo starts": summary([r for r in results if r["kind"] == "demo"]),
                          "perturbed starts": summary([r for r in results if r["kind"] == "perturbed"]),
                          "all": summary(results)},
              "rollouts": results}
    out = run_folder / f"starts_evaluation{args.tag}.json"
    out.write_text(json.dumps(report, indent=2))
    for name, s in report["summary"].items():
        print(f"{name:17s} {s['rollouts']} rollouts: settled {s['settled_rate']:.0%}, "
              f"diverged {s['diverged']}, left the workspace {s['left_workspace']}; final error to the goal: median "
              f"{s['median_final_pos_error_m'] * 100:.1f} cm / {s['median_final_rot_error_deg']:.1f} deg, 90th percentile "
              f"{s['p90_final_pos_error_m'] * 100:.1f} cm / {s['p90_final_rot_error_deg']:.1f} deg")
    print(f"Saved {out}")

    if args.plot and paths:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from rbylearn.utils.plotting import plot_pose_trajectories
        settled = {f"demo {r['demo']} start {r['start']}": r["settled"] for r in results}
        demo_starts = [n for n in paths if n.endswith(" start 0")]
        perturbed = [n for n in paths if not n.endswith(" start 0")]
        picked = rng.permutation(len(perturbed))[:max(0, args.plot - len(demo_starts))]
        names = demo_starts + [perturbed[i] for i in sorted(picked)]
        # The region of the demos (plus a margin): runaway rollouts are cut where they leave it
        demo_positions = np.concatenate([episodes[d][feature][:, :3] for d in demos])
        lo, hi = demo_positions.min(0) - 0.15, demo_positions.max(0) + 0.15
        curves, styles = {}, {}
        for n in names:
            path = paths[n]
            outside = np.flatnonzero(np.any((path[:, :3] < lo) | (path[:, :3] > hi), axis=1))
            curves[n] = path[:outside[0]] if len(outside) else path
            if len(curves[n]) < 2:
                del curves[n]
                continue
            color = "C0" if n in demo_starts else ("C2" if settled[n] else "C3")
            styles[n] = {"color": color, "linewidth": 1.5 if n in demo_starts else 0.7}
        curves["goal"], styles["goal"] = goal[None].repeat(2, 0), {"color": "k"}
        fig = plot_pose_trajectories(curves, title="Rollouts: demo starts (blue), perturbed starts settled (green) or not (red)\n"
                                                   "(cut where they leave the demos' region)", styles=styles)
        ax = fig.axes[0]
        ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_zlim(lo[2], hi[2])
        if ax.get_legend():
            ax.get_legend().remove()
        fig.savefig(run_folder / f"starts_rollouts{args.tag}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {run_folder / f'starts_rollouts{args.tag}.png'}")


if __name__ == "__main__":
    main()
