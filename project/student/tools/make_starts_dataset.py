"""
The starts of an eval_ood.py run as a dataset, so the course's scripts can start the robot there, as they start it at a
demo's start:

    python student/tools/make_starts_dataset.py                                    # results/ood_eval -> datasets/ood_starts
    python scripts/run_policy.py --dataset datasets/ood_starts --demo 17           # start #17 (the number in eval_ood's plots)
    python scripts/evaluate_sim.py --dataset datasets/ood_starts --demos 17 42     # with the rod check

Each start k becomes datasets/ood_starts/demo_<k>/ with what run_policy.py's set_demo reads from a demo:
  - left.ee.pose: the start pose, then the attractor (the goal eval_ood measured against). run_policy starts there;
    evaluate_sim.py's distance_to_demo_end_m is then the distance to the attractor.
  - left.arm.joints.position, torso.joints.position, right.arm.joints.position: where the robot is at that start. The left
    arm's are found by inverse kinematics (robot_scene.py, the simulator's own model), with the torso and the right arm
    where the start's anchor demo (its nearest training start) has them. As with a demo, the simulator then puts the
    robot there at once. A start the inverse kinematics can't reach gets no joint positions: run_policy then moves the
    hand there with the robot's Cartesian controller, as it does for any demo without them.
  - meta.json: the anchor demo's torso_q, right_arm_q and container pose (the right arm holds the container there), and
    which start it is.
  - dataset_config.json: the original dataset's (same scene, same features).
The rod is put back in the left hand before every run (run_policy), so it starts in the hand wherever the hand is.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from rbylearn.learning.data import load_dataset

from robot_scene import RobotScene  # same folder

ROOT = Path(__file__).resolve().parents[2]
JOINTS = {"left_arm": "left.arm.joints.position", "torso": "torso.joints.position", "right_arm": "right.arm.joints.position"}
DURATION_US = 10_000_000  # the timestamps of the two frames: 0 and 10 s (run_policy only reads the first frame)


def write_feature(folder: Path, name: str, frames: np.ndarray) -> None:
    """One feature as the course's datasets store it: <name>/data.h5 with "data" (T, ...) and "timestamps" (T,) in us."""
    (folder / name).mkdir(parents=True, exist_ok=True)
    with h5py.File(folder / name / "data.h5", "w") as h:
        h["data"] = np.asarray(frames, dtype=np.float64)
        h["timestamps"] = np.linspace(0, DURATION_US, len(frames)).astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "ood_eval", help="an eval_ood.py output folder")
    parser.add_argument("--out", type=Path, default=ROOT / "datasets" / "ood_starts")
    parser.add_argument("--seed", type=int, default=0, help="random seeds of the inverse kinematics")
    args = parser.parse_args()

    results = json.loads((args.results / "results.json").read_text())
    dataset = ROOT / results["dataset"]
    episodes = load_dataset(dataset)
    goal = np.asarray(results["goal"])
    starts = results["starts"]
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    shutil.copy(dataset / "dataset_config.json", args.out / "dataset_config.json")

    # Inverse kinematics seeds: the anchor demo's start, and the nearest frame of any training demo
    scene, rng = RobotScene(), np.random.default_rng(args.seed)
    frames = [(i, t) for i in results["split"]["training"] for t in range(0, len(episodes[i]["left.ee.pose"]), 5)]
    frame_poses = np.array([episodes[i]["left.ee.pose"][t] for i, t in frames])
    frame_q = np.array([episodes[i][JOINTS["left_arm"]][t] for i, t in frames])

    jump, move = [], []
    for k, s in enumerate(starts):
        pose, anchor = np.asarray(s["pose"]), episodes[s["anchor_demo"]]
        folder = args.out / f"demo_{k}"
        folder.mkdir()
        write_feature(folder, "left.ee.pose", [pose, goal])

        scene.set_fixed(anchor)
        near = np.argmin(np.linalg.norm(frame_poses[:, :3] - pose[:3], axis=1) + 0.2 * (1 - np.abs(frame_poses[:, 3:7] @ pose[3:7])))
        for q0 in [anchor[JOINTS["left_arm"]][0], frame_q[near]] + [rng.uniform(scene.lo, scene.hi) for _ in range(6)]:
            q, reached = scene.ik(pose, q0)
            if reached:
                break
        if reached:
            q_start = {"left_arm": q, "torso": anchor[JOINTS["torso"]][0], "right_arm": anchor[JOINTS["right_arm"]][0]}
            for chain, name in JOINTS.items():
                write_feature(folder, name, [q_start[chain], q_start[chain]])
            jump.append(k)
        else:
            move.append(k)

        meta = {key: anchor["meta"][key] for key in ("torso_q", "right_arm_q", "container_pose") if key in anchor["meta"]}
        meta.update({"ood_start": k, "anchor_demo": s["anchor_demo"], "outside_box_m": s["outside_box_m"],
                     "rot_offset_deg": s["rot_offset_deg"], "joint_positions": bool(reached), "from": str(args.results)})
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"Wrote {len(starts)} starts to {args.out}")
    print(f"  {len(jump)} with joint positions (the simulator puts the robot there at once)")
    print(f"  {len(move)} out of the inverse kinematics' reach (run_policy moves the hand there with the Cartesian controller): "
          f"{move if move else 'none'}")
    print(f"Run one: python scripts/run_policy.py --dataset {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out} --demo <k>")


if __name__ == "__main__":
    main()
