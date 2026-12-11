"""
Score policies against the demos bent to the goal (eval_common.bend_to_goal, as in the bent dataset), next to the course's own score against the
demos as recorded.

The course's evaluation (scripts/train.py: evaluation.json, and the best.pt it keeps) rolls a policy out from each demo's
start and measures how far it ends from that demo's own last pose, and how far its path is from that demo's path. A
policy trained on the bent dataset learns one end for every demo: the goal, the mean of the training demos'
last poses, up to ~5 cm and ~30 deg from a demo's own end. So the course's numbers count that difference as an error
even when the policy stops exactly at the goal, where the rod is well inside the container. This tool computes the
same metrics against both references, for any policy (the baseline too), from the same rollouts:

    original   each demo as recorded (what the course's evaluation.json uses)
    bent       each demo bent the way puma_policy bends it, so it ends at the goal: the reference of a one-goal policy

Per split (training, validation demos of the policy's run) and reference: the final position (m) and orientation (deg)
distance between the rollout's end and the demo's end, the path distance (m; the course's: the mean distance from the
demo's positions to the rollout's path), and the course's straight-line reference (a straight line from the start to
the demo's end; a policy that learned the demos' shape should follow them more closely than that). The rollouts are the
course's own (rbylearn.learning.evaluation: kinematic, from each demo's start, 1.5 times the demo's duration).

--select also picks a checkpoint with the bent reference, as the trainer picks best.pt with the original one: every
checkpoint of the run is rolled out from the validation demos' starts and the one ending closest to the goal (the end of
every bent demo) is copied to checkpoints/best_bent.pt.

    python student/tools/eval_bent.py                                          # evaluate: checkpoint of project.yaml
    python student/tools/eval_bent.py --checkpoint policies/puma_policy/checkpoints/last.pt \\
                                                   policies/policy_baseline/checkpoints/best.pt
    python student/tools/eval_bent.py --select policies/puma_policy            # + best_bent.pt among its checkpoints

Writes results/eval_bent/summary.md (every checkpoint, side by side), and per checkpoint
results/eval_bent/<run>_<checkpoint>/evaluation.json and rollouts_<split>.png (bent demos dashed, original ones dotted).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "student"))

from rbylearn.learning.data import load_dataset  # noqa: E402
from rbylearn.learning.evaluation import _demo_rollout, _path_distance  # noqa: E402
from rbylearn.learning.policies import load_policy  # noqa: E402
from rbylearn.project import project_section  # noqa: E402

from eval_common import bend_to_goal, mean_pose, rotation_deg  # noqa: E402  (same folder)

FEATURE = "left.ee.pose"
DURATION_FACTOR = 1.5  # rollouts last this many times the demo's duration (as the course's evaluation)


def run_data(checkpoint: Path):
    """The policy's run: its training/validation demos (raw, as the trainer gets them), and the goal they are bent to."""
    run = checkpoint.parent.parent
    saved = load_policy(checkpoint)
    config = saved["config"]
    split = json.loads((run / "split.json").read_text())
    episodes = load_dataset(config["dataset"], features=config.get("dataset_features"))
    if "bent_to_goal" in episodes[0].get("meta", {}):  # trained on the bent dataset: "original" is still the recorded demos
        episodes = load_dataset(ROOT / episodes[0]["meta"]["bent_to_goal"]["source"], features=config.get("dataset_features"))
    raw = {name: [episodes[i] for i in ids] for name, ids in split.items() if ids}
    goal = mean_pose(np.array([e[FEATURE][-1] for e in raw["training"]]))  # puma_policy's goal: the training demos' mean end
    return saved, split, raw, goal


def bent(episode: dict, goal: np.ndarray) -> dict:
    """The episode with its hand poses bent to end at the goal (everything else as it is)."""
    return {**episode, FEATURE: bend_to_goal(episode[FEATURE], goal)}


def metrics(path: np.ndarray, demo: np.ndarray) -> dict:
    return {"final_pos_m": float(np.linalg.norm(path[-1, :3] - demo[-1, :3])),
            "final_rot_deg": rotation_deg(path[-1, 3:7], demo[-1, 3:7]),
            "path_m": _path_distance(demo, path),
            "straight_line_path_m": _path_distance(demo, np.linspace(demo[0, :3], demo[-1, :3], 200))}


def evaluate_checkpoint(checkpoint: Path, out: Path) -> dict:
    from rbylearn.utils.plotting import plot_pose_trajectories  # matplotlib only here
    import matplotlib.pyplot as plt

    saved, split, raw, goal = run_data(checkpoint)
    result = {"checkpoint": str(checkpoint), "goal": goal.tolist(),
              "bend_demos_to_goal": str(saved["config"]["dataset"]).rstrip("/").endswith("_bent")}  # trained on the bent dataset
    out.mkdir(parents=True, exist_ok=True)
    for name, episodes in raw.items():
        per_demo, curves, styles = {}, {}, {}
        for c, (i, e) in enumerate(zip(split[name], episodes)):
            path = _demo_rollout(saved, e, DURATION_FACTOR)[FEATURE.split(".")[0]]  # the left arm's poses
            original, bent_demo = e[FEATURE], bent(e, goal)[FEATURE]
            per_demo[f"demo {i}"] = {"original": metrics(path, original), "bent": metrics(path, bent_demo)}
            colour = f"C{c % 10}"
            curves[f"demo {i} bent"], styles[f"demo {i} bent"] = bent_demo, {"linestyle": "--", "color": colour}
            curves[f"demo {i}"], styles[f"demo {i}"] = original, {"linestyle": ":", "color": colour, "alpha": 0.5}
            curves[f"policy {i}"], styles[f"policy {i}"] = path, {"color": colour}
        result[name] = {ref: {k: float(np.mean([d[ref][k] for d in per_demo.values()])) for k in next(iter(per_demo.values()))[ref]}
                        for ref in ("original", "bent")}
        result[name]["per_demo"] = per_demo
        fig = plot_pose_trajectories(curves, title=f"{checkpoint.parent.parent.name}/{checkpoint.name}, {name}: "
                                                   f"bent demos (dashed), original (dotted), rollouts (solid)", styles=styles)
        fig.savefig(out / f"rollouts_{name}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    return result


def select(run: Path, out: Path) -> Path:
    """Every checkpoint of the run rolled out from the validation demos' starts (as the trainer's rollout_distance), scored
    against the original ends (the trainer's best.pt) and the bent ones (the goal); the best by the latter -> best_bent.pt."""
    folder = run / "checkpoints"
    if not folder.is_dir() or not any(folder.glob("*.pt")):
        runs = sorted(p.parent.parent.name for p in (ROOT / "policies").glob("*/checkpoints/*.pt"))
        raise SystemExit(f"No checkpoints in {folder}. Runs with checkpoints: {', '.join(sorted(set(runs))) or 'none'}")
    names = sorted((p for p in folder.glob("*.pt") if p.name != "best_bent.pt"),
                   key=lambda p: (not p.stem.startswith("epoch_"), int(p.stem[6:]) if p.stem.startswith("epoch_") else 0, p.name))
    _, _, raw, goal = run_data(names[0])
    demos = raw.get("validation") or raw["training"]
    rows = []
    for p in names:
        saved = load_policy(p)
        ends = [_demo_rollout(saved, e, DURATION_FACTOR)[FEATURE.split(".")[0]][-1] for e in demos]
        finite = all(np.all(np.isfinite(end)) for end in ends)
        rows.append({"checkpoint": p.name,
                     "to_original_ends_m": float(np.mean([np.linalg.norm(end[:3] - e[FEATURE][-1, :3]) for end, e in zip(ends, demos)])) if finite else np.inf,
                     "to_goal_m": float(np.mean([np.linalg.norm(end[:3] - goal[:3]) for end in ends])) if finite else np.inf,
                     "to_goal_deg": float(np.mean([rotation_deg(end[3:7], goal[3:7]) for end in ends])) if finite else np.inf})
        print(f"  {p.name:16s} to the demos' own ends {rows[-1]['to_original_ends_m'] * 100:5.2f} cm | "
              f"to the goal {rows[-1]['to_goal_m'] * 100:5.2f} cm {rows[-1]['to_goal_deg']:5.1f} deg")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"select_{run.name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = min((r for r in rows if r["checkpoint"] != "best.pt"), key=lambda r: r["to_goal_m"])
    shutil.copyfile(folder / best["checkpoint"], folder / "best_bent.pt")
    print(f"Closest to the goal: {best['checkpoint']} ({best['to_goal_m'] * 100:.2f} cm, {best['to_goal_deg']:.1f} deg) "
          f"-> {folder / 'best_bent.pt'}")
    return folder / "best_bent.pt"


def summary(results: list[dict]) -> str:
    lines = ["# Rollouts from the demos' starts, against the original demos and the demos bent to the goal", "",
             "final = distance between the rollout's end and the demo's end (original: the demo's own end; bent: the goal). "
             "path = mean distance from the demo's positions to the rollout's path. line = the same for a straight line "
             "from the start to the demo's end. Means over the split's demos.", "",
             "| checkpoint | bent training | split | final original (cm / deg) | final bent (cm / deg) | path original (cm) | path bent (cm) | line original / bent (cm) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for name in ("training", "validation"):
            if name not in r:
                continue
            o, b = r[name]["original"], r[name]["bent"]
            lines.append(f"| {r['checkpoint']} | {r['bend_demos_to_goal'] if r['bend_demos_to_goal'] is not None else '-'} | {name} | "
                         f"{o['final_pos_m'] * 100:.2f} / {o['final_rot_deg']:.1f} | {b['final_pos_m'] * 100:.2f} / {b['final_rot_deg']:.1f} | "
                         f"{o['path_m'] * 100:.2f} | {b['path_m'] * 100:.2f} | "
                         f"{o['straight_line_path_m'] * 100:.2f} / {b['straight_line_path_m'] * 100:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, nargs="*", default=None,
                        help="the policies to score (default: evaluate: checkpoint of student/project.yaml)")
    parser.add_argument("--select", type=Path, nargs="*", default=[],
                        help="runs (policies/<name>) to pick best_bent.pt in; it is then scored too")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "eval_bent")
    args = parser.parse_args()

    checkpoints = list(args.checkpoint or ([] if args.select else [Path(project_section("evaluate")["checkpoint"])]))
    for run in args.select:
        print(f"Choosing a checkpoint of {run} by its rollouts' distance to the goal:")
        checkpoints.append(select(run, args.out))
    results = []
    for p in checkpoints:
        print(f"Scoring {p}...")
        results.append(evaluate_checkpoint(p, args.out / f"{p.parent.parent.name}_{p.stem}"))
    table = summary(results)
    (args.out / "summary.md").write_text(table)
    print(table)
    print(f"Results in {args.out}")


if __name__ == "__main__":
    main()
