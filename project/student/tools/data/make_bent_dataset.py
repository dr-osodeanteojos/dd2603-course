from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from rbylearn.learning.data import episode_folders, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # student/tools
from common.eval_common import DATASET, FEATURE, ROOT, bend_to_goal, course_split, goal_of, rotation_deg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=ROOT / DATASET, help="the dataset to bend")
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

    split = course_split()
    episodes = load_dataset(source, features=[FEATURE])
    goal = goal_of(episodes, split["training"])
    shutil.copytree(source, out)
    (out / "split.json").write_text(json.dumps({"training": split["training"], "validation": split["validation"]}))

    print(f"Goal: {np.round(goal, 4).tolist()} (mean end of training demos {split['training']})")
    print("demo | end moved (cm / deg)")
    for i, folder in enumerate(episode_folders(out)):
        file = folder / FEATURE / "data.h5"
        with h5py.File(file, "r+") as f:
            poses = np.asarray(f["data"])
            bent = bend_to_goal(poses, goal)
            f["data"][...] = bent
        meta_file = folder / "meta.json"
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        meta["bent_to_goal"] = {"goal": goal.tolist(), "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT)
                                else str(source), "feature": FEATURE}
        meta_file.write_text(json.dumps(meta, indent=2))
        print(f"{i:4d} | {np.linalg.norm(poses[-1, :3] - bent[-1, :3]) * 100:4.1f} / {rotation_deg(poses[-1, 3:7], bent[-1, 3:7]):4.1f}"
              f"{'  (validation)' if i in split['validation'] else ''}")
    print(f"Saved {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out} (with split.json: the same split)")


if __name__ == "__main__":
    main()
