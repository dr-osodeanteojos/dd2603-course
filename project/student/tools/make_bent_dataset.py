"""
A copy of the dataset with every demo bent to the goal (eval_common.bend_to_goal), to train any policy on it as on any
other dataset, e.g. the baseline on the same data PUMA's imitation loss uses.

The goal is the mean of the training demos' last poses (those of --split, default PUMA's run). Each demo's left.ee.pose
gets a correction growing linearly in time from 0 at its start to its end's error at its end (position, and rotation
about the base frame), so it starts where it did and ends exactly at the goal. Everything else is copied as it is (the
cameras, the joints, the recorded commands, the gripper, the other hand): the course's pipeline computes the velocities the
policies learn from left.ee.pose (pose_to_velocity), so they follow the bent poses.

The new dataset gets the same split (its split.json): the trainer uses it, so the training demos are those the goal was
computed from, and validation demos 2 and 11 are bent to that same goal.

    python student/tools/make_bent_dataset.py           # -> datasets/insertion_fixed_container_pose_bent

Then train on it with student/project.yaml's dataset: datasets/insertion_fixed_container_pose_bent (and a policy_name of its
own), for PUMA as for the baseline (puma_policy trains on the demos of the dataset as they are).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from eval_common import DATASET, FEATURE, ROOT, bend_to_goal, goal_of, rotation_deg  # (same folder; puts student/ on the path)
from rbylearn.learning.data import episode_folders, load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / DATASET, help="the dataset to bend")
    parser.add_argument("--split", type=Path, default=ROOT / "policies" / "puma_policy" / "split.json",
                        help="split.json whose training demos give the goal (written into the new dataset)")
    parser.add_argument("--out", type=Path, default=None, help="default: <dataset>_bent")
    parser.add_argument("--force", action="store_true", help="replace --out if it exists")
    args = parser.parse_args()
    source = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    out = args.out or source.with_name(source.name + "_bent")
    out = out if out.is_absolute() else ROOT / out
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (--force to replace it)")
        shutil.rmtree(out)

    split = json.loads(args.split.read_text())
    episodes = load_dataset(source, features=[FEATURE])
    goal = goal_of(episodes, split["training"])
    shutil.copytree(source, out)  # everything; then the hand poses are replaced
    (out / "split.json").write_text(json.dumps({"training": split["training"], "validation": split["validation"]}))

    print(f"Goal: {np.round(goal, 4).tolist()} (mean end of training demos {split['training']}, from {args.split.name})")
    print("demo | end moved (cm / deg)")
    for i, folder in enumerate(episode_folders(out)):
        file = folder / FEATURE / "data.h5"
        with h5py.File(file, "r+") as f:
            poses = np.asarray(f["data"])
            bent = bend_to_goal(poses, goal)
            f["data"][...] = bent  # same shape and timestamps
        meta_file = folder / "meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        meta["bent_to_goal"] = {"goal": goal.tolist(), "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT)
                                else str(source), "split": str(args.split), "feature": FEATURE}
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"{i:4d} | {np.linalg.norm(poses[-1, :3] - bent[-1, :3]) * 100:4.1f} / {rotation_deg(poses[-1, 3:7], bent[-1, 3:7]):4.1f}"
              f"{'  (validation)' if i in split['validation'] else ''}")
    print(f"Saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} (with split.json: the same split)")


if __name__ == "__main__":
    main()
