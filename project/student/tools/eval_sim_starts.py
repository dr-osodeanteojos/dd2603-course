"""
Score a policy in the simulator from new start poses: perturbed copies of the demos' starts.

1. Writes a small dataset of start poses (datasets/starts_<tag>/, git-ignored): per start a demo_<i>/ with
   left.ee.pose = [perturbed start, the demo's last pose] and the demo's meta.json (where the right arm and torso were).
   Without joint positions in it, run_policy moves the hand to the start with the robot's Cartesian controller
   (the rod stays in the hand) instead of jumping there.
2. Runs scripts/evaluate_sim.py once per start, each in its own process with a timeout, so a start that fails (the
   hand can't reach it, a safety stop, a crash) is recorded and the next one still runs. The rod check is the
   course's own (rod_inside, insertion depth).
3. Adds the offline rollout from the same start (as eval_starts.py) and writes everything, after every start, to
   policies/<policy>/sim_starts_<tag>.json (run it again with the same settings to continue where it stopped).

    python student/tools/eval_sim_starts.py --checkpoint policies/policy_baseline_2/checkpoints/best.pt --copies 3
    python student/tools/eval_sim_starts.py ... --fixed --pos-std 0.3 --rot-std-deg 30 --copies 2

The starts are drawn exactly as in eval_starts.py (same --seed, --copies, --pos-std, --rot-std-deg, --fixed, --demos).
rby1-sim must be running.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import yaml

from rbylearn.learning.data import episode_folders, load_dataset
from rbylearn.learning.evaluation import moved_arms, rollout, start_context
from rbylearn.learning.policies import load_policy
from rbylearn.project import project_section

from eval_starts import mean_pose, perturb, rotation_deg  # same folder

ROOT = Path(__file__).resolve().parents[2]


def write_start_dataset(folder: Path, source: Path, episodes: list, starts: list, feature: str) -> None:
    """One demo_<i>/ per start: the start and the demo's last pose as `feature`, and the demo's meta.json."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    config = json.loads((source / "dataset_config.json").read_text())
    with_joints = all("left_arm_q" in s for s in starts)
    joints = {"torso.joints.position": "torso_q", "right.arm.joints.position": "right_arm_q", "left.arm.joints.position": "left_arm_q"}
    # Only the hand's pose: without joints the robot moves there (Cartesian control); with them (--reachable) the
    # simulator puts the robot there at once
    config["features"] = {f: config["features"][f] for f in [feature] + (list(joints) if with_joints else [])}
    (folder / "dataset_config.json").write_text(json.dumps(config, indent=2))
    source_folders = episode_folders(source)
    for i, s in enumerate(starts):
        demo = folder / f"demo_{i}"
        (demo / feature).mkdir(parents=True)
        end = episodes[s["demo"]][feature][-1]
        duration_us = int(round((episodes[s["demo"]][feature + ".timestamps"][-1]) * 1e6))
        with h5py.File(demo / feature / "data.h5", "w") as f:
            f["data"] = np.stack([s["pose"], end]).astype(np.float64)
            f["timestamps"] = np.array([0, max(duration_us, 1)], dtype=np.int64)
        if with_joints:
            for f_name, key in joints.items():
                q = np.asarray(s[key], dtype=np.float64)
                (demo / f_name).mkdir(parents=True)
                with h5py.File(demo / f_name / "data.h5", "w") as f:
                    f["data"] = np.stack([q, q])
                    f["timestamps"] = np.array([0, max(duration_us, 1)], dtype=np.int64)
        meta = json.loads((source_folders[s["demo"]] / "meta.json").read_text())
        meta = {k: v for k, v in meta.items() if k in ("t_start", "t_end", "right_arm_q", "torso_q", "container_pose", "container_offset")}
        meta.update(source_demo=s["demo"], start_index=s["start"], kind=s["kind"], start_pose=list(map(float, s["pose"])))
        (demo / "meta.json").write_text(json.dumps(meta, indent=2))


def offline(saved, episode, start, feature, goal, n_steps, settle_steps, low, high) -> dict:
    """The offline rollout from ``start`` (as eval_starts.py)."""
    with np.errstate(all="ignore"):
        path = rollout(saved, start, n_steps, context=start_context(episode, [feature]))
    if not np.all(np.isfinite(path)):
        return {"offline_diverged": True, "offline_settled": False}
    moves = np.linalg.norm(np.diff(path[-settle_steps:, :3], axis=0), axis=1)
    return {"offline_diverged": False, "offline_settled": bool(moves.max() < 1e-3),
            "offline_left_workspace": bool(np.any(path[:, :3] < low) or np.any(path[:, :3] > high)),
            "offline_final_pos_error_m": float(np.linalg.norm(path[-1, :3] - goal[:3])),
            "offline_final_rot_error_deg": rotation_deg(path[-1, 3:7], goal[3:7])}


def failure_reason(output: str) -> str | None:
    """Why a run did not give a result, from evaluate_sim's output."""
    lines = output.splitlines()
    for k, line in enumerate(lines):
        if "SAFETY STOP" in line:
            detail = next((l.strip() for l in lines[k + 1:k + 4] if ":" in l and "stopped at" not in l), "")
            return f"safety stop: {detail}"
    for pattern in ("Moving to the end-effector poses failed[^\n]*", "outside the workspace[^\n]*", "did not reach the pose[^\n]*",
                    "No gripper server[^\n]*"):
        m = re.search(pattern, output)
        if m:
            return m.group(0)
    errors = [l for l in lines if re.match(r"^\w*(Error|Exception)\b", l)]
    return errors[-1] if errors else None


def main():
    settings = project_section("evaluate")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=settings.get("checkpoint"))
    parser.add_argument("--demos", default="validation", help='"validation", "training", "all" or a comma list, e.g. 2,11')
    parser.add_argument("--copies", type=int, default=3, help="perturbed starts per demo start (besides the start itself)")
    parser.add_argument("--pos-std", type=float, default=0.05)
    parser.add_argument("--rot-std-deg", type=float, default=15.0)
    parser.add_argument("--fixed", action="store_true", help="perturb by exactly --pos-std m and --rot-std-deg deg, in random directions")
    parser.add_argument("--no-demo-starts", action="store_true", help="only the perturbed starts")
    parser.add_argument("--reachable", type=int, default=0,
                        help="instead of perturbed copies: this many starts the robot can really take (reachable.py; the "
                             "same as eval_starts.py --reachable with the same --seed, which draws them in the same order)")
    parser.add_argument("--min-distance", type=float, default=0.0,
                        help="m, with --reachable: keep only starts at least this far from every training pose")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--duration", type=float, default=20.0, help="s per run at most")
    parser.add_argument("--speed", type=float, default=settings.get("speed", 0.7))
    parser.add_argument("--timeout", type=float, default=90.0, help="s before a run's process is killed")
    parser.add_argument("--margin", type=float, default=0.03, help="m: starts closer than this to the workspace box's walls are skipped")
    parser.add_argument("--tag", default=None, help="names the starts dataset and the results (default: from the settings)")
    parser.add_argument("--restart", action="store_true", help="ignore earlier results with the same tag")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    saved = load_policy(checkpoint)
    feature = f"{moved_arms(saved)[0]}.ee.pose"
    run_folder = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    source = ROOT / saved["config"]["dataset"]
    episodes = load_dataset(source)
    split = json.loads((run_folder / "split.json").read_text()) if (run_folder / "split.json").exists() else \
        {"training": list(range(len(episodes))), "validation": []}
    demos = (split[args.demos] if args.demos in ("validation", "training") else
             list(range(len(episodes))) if args.demos == "all" else [int(d) for d in args.demos.split(",")])
    tag = args.tag or (f"reachable{args.reachable}_min{args.min_distance * 100:g}cm_seed{args.seed}" if args.reachable else
                       f"{'fixed' if args.fixed else 'std'}_{args.pos_std * 100:g}cm_{args.rot_std_deg:g}deg_"
                       f"{args.demos.replace(',', '-')}_x{args.copies}_seed{args.seed}")
    goal = mean_pose(np.array([episodes[i][feature][-1] for i in split["training"]]))
    box = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
    low, high = np.array([box["x"][0], box["y"][0], box["z"][0]]), np.array([box["x"][1], box["y"][1], box["z"][1]])

    # The starts, drawn as in eval_starts.py
    rng = np.random.default_rng(args.seed)
    starts = []
    if args.reachable:  # poses the robot can really take, with their joints (the torso and right arm as in the demos)
        from reachable import robot_for
        robot = robot_for(source, episodes)
        train_poses = np.concatenate([episodes[i][feature] for i in split["training"]])
        firsts = np.array([episodes[d][feature][0, :3] for d in demos])
        count = {d: 0 for d in demos}
        sampled, _ = robot.sample(args.reachable if args.min_distance <= 0 else 50 * args.reachable, rng)
        for p in sampled:
            if np.min(np.linalg.norm(train_poses[:, :3] - p["pose"][:3], axis=1)) < args.min_distance:
                continue
            d = demos[int(np.argmin(np.linalg.norm(firsts - p["pose"][:3], axis=1)))]
            count[d] += 1
            starts.append({"demo": d, "start": count[d], "kind": "reachable", "pose": p["pose"], "left_arm_q": p["left_arm_q"],
                           "torso_q": robot.torso_q, "right_arm_q": robot.right_q})
            if len(starts) == args.reachable:
                break
    for d in ([] if args.reachable else demos):
        start = episodes[d][feature][0]
        candidates = [("demo", start)] + [("perturbed", perturb(start, rng, args.pos_std, args.rot_std_deg, args.fixed)) for _ in range(args.copies)]
        for k, (kind, pose) in enumerate(candidates):
            if kind == "demo" and args.no_demo_starts:
                continue
            starts.append({"demo": d, "start": k, "kind": kind, "pose": pose})
    dataset = ROOT / "datasets" / f"starts_{tag}"
    write_start_dataset(dataset, source, episodes, starts, feature)

    # A copy of the checkpoint outside checkpoints/, so evaluate_sim writes its results next to the copy (one start at
    # a time) and not over the policy's own sim_evaluation.json
    work = dataset / "_policy"
    work.mkdir(exist_ok=True)
    policy_copy = work / "policy.pt"
    shutil.copy(checkpoint, policy_copy)
    sim_json = policy_copy.with_name("policy_sim_evaluation.json")

    out = run_folder / f"sim_starts_{tag}.json"
    done = {}
    if out.exists() and not args.restart:
        done = {(r["demo"], r["start"]): r for r in json.loads(out.read_text())["runs"]}
        print(f"Continuing {out}: {len(done)} starts already done")
    dt = saved["dt"]
    n_steps, settle_steps = int(round(args.duration / dt)), int(round(1.0 / dt))
    runs = []

    def save():
        ok = [r for r in runs if r["status"] == "ran"]
        reached = [r for r in runs if r["status"] not in ("start unreachable", "start outside the workspace")]
        summary = {"starts": len(runs), "ran": len(ok),
                   "success_rate_of_ran": float(np.mean([r["rod_inside"] for r in ok])) if ok else float("nan"),
                   "success_rate_of_reached_starts": float(np.mean([r.get("rod_inside", False) for r in reached])) if reached else float("nan"),
                   "failures": {s: sum(r["status"] == s for r in runs) for s in sorted({r["status"] for r in runs}) if s != "ran"},
                   "median_distance_to_demo_end_m": float(np.median([r["distance_to_demo_end_m"] for r in ok])) if ok else float("nan")}
        for kind in ("demo", "perturbed"):
            rows = [r for r in ok if r["kind"] == kind]
            if rows:
                summary[f"success_rate_{kind}_starts"] = float(np.mean([r["rod_inside"] for r in rows]))
        out.write_text(json.dumps({"checkpoint": str(checkpoint), "dataset": str(dataset.relative_to(ROOT)),
                                   "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                                   "goal": goal.tolist(), "summary": summary, "runs": runs}, indent=2))
        return summary

    for i, s in enumerate(starts):
        key = (s["demo"], s["start"])
        row = {"index": i, "demo": s["demo"], "start": s["start"], "kind": s["kind"], "start_pose": list(map(float, s["pose"])),
               **({"left_arm_q": list(map(float, s["left_arm_q"]))} if "left_arm_q" in s else {}),
               "start_pos_offset_m": float(np.linalg.norm(s["pose"][:3] - episodes[s["demo"]][feature][0, :3])),
               "start_rot_offset_deg": rotation_deg(s["pose"][3:7], episodes[s["demo"]][feature][0, 3:7]),
               "start_pos_error_to_goal_m": float(np.linalg.norm(s["pose"][:3] - goal[:3])),
               "start_rot_error_to_goal_deg": rotation_deg(s["pose"][3:7], goal[3:7])}
        if key in done and done[key].get("last_step", "").startswith("Moving to the demonstration's start pose"):
            done[key]["status"] = "start unreachable"  # (results from before this status existed)
        if key in done and done[key]["status"] not in ("timeout", "no result"):
            runs.append(done[key])
            continue
        row.update(offline(saved, episodes[s["demo"]], s["pose"], feature, goal, n_steps, settle_steps, low, high))
        label = f"[{i + 1}/{len(starts)}] demo {s['demo']} start {s['start']} ({s['kind']}, moved {row['start_pos_offset_m'] * 100:.0f} cm, turned {row['start_rot_offset_deg']:.0f} deg)"
        if np.any(s["pose"][:3] < low + args.margin) or np.any(s["pose"][:3] > high - args.margin):
            row["status"] = "start outside the workspace"
            runs.append(row)
            print(f"{label}: skipped, start outside the workspace")
            save()
            continue
        sim_json.unlink(missing_ok=True)
        command = [sys.executable, "-u", "scripts/evaluate_sim.py", "--checkpoint", str(policy_copy), "--dataset", str(dataset),
                   "--demos", str(i), "--duration", str(args.duration), "--speed", str(args.speed)]
        t0 = time.time()
        try:
            process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=args.timeout)
            output = process.stdout + process.stderr
        except subprocess.TimeoutExpired as e:
            output = "".join((x.decode() if isinstance(x, bytes) else x) for x in (e.stdout, e.stderr) if x)
            row["status"] = "timeout"
            row["last_step"] = next((l.strip() for l in reversed(output.splitlines()) if l.strip()), "")
            if row["last_step"].startswith("Moving to the demonstration's start pose"):
                row["status"] = "start unreachable"  # the robot's Cartesian move to the start never finished
        row["seconds"] = round(time.time() - t0, 1)
        (work / f"start_{i}.log").write_text(output)
        if row.get("status") != "timeout":
            if sim_json.exists():
                result = next(iter(json.loads(sim_json.read_text())["runs"].values()))
                row.update(status="ran", **result)
            reason = failure_reason(output)
            if reason and reason.startswith("safety stop"):
                row["safety_stop"] = reason  # the run stopped early: the hand holds; still a result if the rod check ran
                row.setdefault("status", "safety stop")
            elif "status" not in row:
                row["status"] = "no result"
                row["error"] = reason or f"exit code {process.returncode}"
        runs.append(row)
        if row["status"] == "ran":
            print(f"{label}: {'INSIDE' if row['rod_inside'] else 'outside'}, depth {row['insertion_depth_m'] * 100:.1f} cm, "
                  f"{row['distance_to_demo_end_m'] * 100:.1f} cm from the demo's end"
                  + (f" ({row['safety_stop']})" if "safety_stop" in row else "") + f" [{row['seconds']:.0f} s]")
        else:
            print(f"{label}: {row['status']}" + (f": {row['error']}" if "error" in row else "") +
                  (f" (last: {row['last_step']})" if row.get("last_step") else "") +
                  (f" ({row['safety_stop']})" if "safety_stop" in row else "") + f" [log: {work / f'start_{i}.log'}]")
        save()

    summary = save()
    print(f"\n{'═' * 60}\nRod in the container: {summary['success_rate_of_ran']:.0%} of the {summary['ran']} runs that ran "
          f"({summary['success_rate_of_reached_starts']:.0%} of the starts the robot could reach); of {summary['starts']} starts, "
          f"failures {summary['failures']}")
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
