from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from rbylearn.learning.data import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # student/tools
from common.eval_common import DATASET, EVAL_DATASET, FEATURE, ROOT, SIM_PER_CELL, STARTS, course_split, goal_of, rotations_deg, workspace
from common.robot_scene import FEATURES, RobotScene

DISTANCE_CM = [0, 10, 20, 40, 60, 100]
ROTATION_DEG = [0, 30, 60, 120, 180]
SIM_DISTANCE_CM = [0, 20, 40, 100]
SIM_ROTATION_DEG = [0, 30, 120, 180]
SIM_NAMES = (["near", "mid", "far"], ["small", "medium", "large"])
FIGURES = ROOT / "results" / "starts"


def label(bins, i, unit):
    return f"{bins[i]:g}-{bins[i + 1]:g} {unit}"


def farthest_order(candidates: list[dict], rng) -> list[dict]:
    """Candidates in farthest-point order (position per 10 cm, rotation per 30 deg)."""
    if not candidates:
        return []
    P = np.array([c["pose"] for c in candidates])
    def dist(i):
        return np.linalg.norm(P[:, :3] - P[i, :3], axis=1) / 0.10 + rotations_deg(P[:, 3:7], P[i, 3:7]) / 30.0
    order = [int(rng.integers(len(candidates)))]
    nearest = dist(order[0])
    nearest[order[0]] = -1
    while len(order) < len(candidates):
        i = int(np.argmax(nearest))
        order.append(i)
        nearest = np.minimum(nearest, dist(i))
        nearest[order] = -1
    return [candidates[i] for i in order]


def rank_for_simulator(starts: list[dict], per_sim_cell: int, seed: int) -> None:
    """sim_cell, sim_cell_label, sim_rank of every start; sim: whether it is one of the simulator's default starts."""
    rng = np.random.default_rng([seed, 1])
    for i in range(len(SIM_DISTANCE_CM) - 1):
        for j in range(len(SIM_ROTATION_DEG) - 1):
            cand = [s for s in starts if SIM_DISTANCE_CM[i] <= s["distance_m"] * 100 < SIM_DISTANCE_CM[i + 1]
                    and SIM_ROTATION_DEG[j] <= s["rotation_deg"] < SIM_ROTATION_DEG[j + 1]]
            for rank, s in enumerate(farthest_order(cand, rng)):
                s.update(sim_cell=[i, j], sim_cell_label=f"{SIM_NAMES[0][i]}, {SIM_NAMES[1][j]}", sim_rank=rank,
                         sim=rank < per_sim_cell)


def write_feature(folder: Path, name: str, frames, duration_us: int = 10_000_000) -> None:
    """One feature as the course's datasets store it: <name>/data.h5 with "data" (T, ...) and "timestamps" (T,) in us."""
    (folder / name).mkdir(parents=True, exist_ok=True)
    with h5py.File(folder / name / "data.h5", "w") as h:
        h["data"] = np.asarray(frames, dtype=np.float64)
        h["timestamps"] = np.linspace(0, duration_us, len(frames)).astype(np.int64)


def write_dataset(data: dict, out: Path = EVAL_DATASET) -> None:
    """datasets/eval_starts/demo_<k>: start #k as a demo (what run_policy.py's set_demo reads), and split.json."""
    source = ROOT / data["dataset"]
    episodes = load_dataset(source, features=[FEATURE])
    goal = goal_of(episodes, course_split()["training"])
    meta0 = json.loads((source / "demo_0" / "meta.json").read_text())
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(source / "dataset_config.json", out / "dataset_config.json")
    for s in data["starts"]:
        folder = out / f"demo_{s['id']}"
        folder.mkdir()
        write_feature(folder, FEATURE, [s["pose"], goal])
        q = {"left_arm": s["q_left"], "torso": data["torso_q"], "right_arm": data["right_arm_q"]}
        for chain in ("left_arm", "torso", "right_arm"):
            write_feature(folder, FEATURES[chain], [q[chain], q[chain]])
        meta = {"torso_q": data["torso_q"], "right_arm_q": data["right_arm_q"], "container_pose": meta0.get("container_pose"),
                "goal": goal.tolist(),
                **{k: s[k] for k in ("id", "anchor_demo", "distance_m", "rotation_deg", "cell_label", "sim",
                                     "sim_cell_label", "sim_rank")}}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    sim = [s["id"] for s in sorted(data["starts"], key=lambda s: (s["sim_cell"], s["sim_rank"])) if s["sim_rank"] < SIM_PER_CELL]
    (out / "split.json").write_text(json.dumps({"training": [], "validation": sim}))
    print(f"Wrote {len(data['starts'])} starts to {out.relative_to(ROOT)} (demo_<k> = start #k; split.json validation: "
          f"the {len(sim)} simulator starts)")


def plot(starts: list[dict], demo_starts: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = np.array([s["pose"] for s in starts])
    d = np.array([s["distance_m"] * 100 for s in starts])
    r = np.array([s["rotation_deg"] for s in starts])
    sim = np.array([s["sim"] for s in starts])
    band = np.array([s["cell"][0] for s in starts])
    fig = plt.figure(figsize=(17, 10))
    ax = fig.add_subplot(2, 3, 1)
    ax.scatter(d[~sim], r[~sim], s=6, c=band[~sim], cmap="viridis", alpha=0.7, label="offline starts")
    ax.scatter(d[sim], r[sim], s=40, facecolor="none", edgecolor="tab:red", linewidth=1.5, label="simulator starts")
    for v in DISTANCE_CM:
        ax.axvline(v, color="0.6", lw=0.8)
    for v in ROTATION_DEG:
        ax.axhline(v, color="0.6", lw=0.8)
    ax.set_xlabel("distance from the demo start (cm)"), ax.set_ylabel("rotation from the demo start (deg)")
    ax.set_title("Grid cells"), ax.legend(fontsize=8, loc="upper left")
    for k, (dims, xl, yl) in enumerate((((0, 1), "x", "y"), ((0, 2), "x", "z"), ((1, 2), "y", "z"))):
        ax = fig.add_subplot(2, 3, k + 2)
        ax.scatter(*S[~sim][:, dims].T, s=5, c=band[~sim], cmap="viridis", alpha=0.6)
        ax.scatter(*S[sim][:, dims].T, s=40, facecolor="none", edgecolor="tab:red", linewidth=1.5)
        ax.scatter(*demo_starts[:, dims].T, s=70, color="tab:blue", edgecolor="k", zorder=5, label="demo starts")
        ax.set_xlabel(f"{xl} (m)"), ax.set_ylabel(f"{yl} (m)"), ax.set_aspect("equal"), ax.grid(alpha=0.3)
        if k == 0:
            ax.legend(fontsize=8)
    ax = fig.add_subplot(2, 3, 5)
    counts = np.zeros((len(DISTANCE_CM) - 1, len(ROTATION_DEG) - 1), int)
    for s in starts:
        counts[s["cell"][0], s["cell"][1]] += 1
    ax.imshow(counts.T, origin="lower", cmap="Blues")
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            ax.text(i, j, counts[i, j], ha="center", va="center")
    ax.set_xticks(range(counts.shape[0]), [label(DISTANCE_CM, i, "cm") for i in range(counts.shape[0])], fontsize=8)
    ax.set_yticks(range(counts.shape[1]), [label(ROTATION_DEG, j, "deg") for j in range(counts.shape[1])], fontsize=8)
    ax.set_title("Offline starts per cell")
    fig.suptitle(f"{len(starts)} starts (colour: distance band), {sim.sum()} of them for the simulator (red circles)")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "starts.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=int, default=200_000, help="joint angle samples drawn")
    parser.add_argument("--per-cell", type=int, default=50, help="offline starts per grid cell")
    parser.add_argument("--per-sim-cell", type=int, default=4, help="simulator starts per coarse cell")
    parser.add_argument("--limit-margin-deg", type=float, default=5.0, help="deg kept from each joint limit")
    parser.add_argument("--margin", type=float, default=0.03, help="m: least distance from the workspace's walls")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=STARTS)
    parser.add_argument("--dataset-only", action="store_true",
                        help="keep the starts of --out: only rank them for the simulator and write the dataset again")
    parser.add_argument("--force", action="store_true", help="make new starts even if --out exists")
    args = parser.parse_args()
    if args.dataset_only:
        data = json.loads(args.out.read_text())
        rank_for_simulator(data["starts"], args.per_sim_cell, data["settings"].get("seed", args.seed))
        data["settings"]["per_sim_cell"] = args.per_sim_cell
        args.out.write_text(json.dumps(data, indent=1))
        plot(data["starts"], np.asarray(data["demo_starts"]))
        write_dataset(data)
        return
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists: the results so far are for its starts. --dataset-only to only write the "
                         f"dataset again, --force for new starts")
    rng = np.random.default_rng(args.seed)

    episodes = load_dataset(ROOT / DATASET)
    demo_starts = np.array([e[FEATURE][0] for e in episodes])
    scene = RobotScene()
    scene.calibrate(episodes)
    scene.set_fixed(episodes[0])
    torso_q, right_q = (np.asarray(episodes[0][FEATURES[c]][0], float) for c in ("torso", "right_arm"))
    low, high = workspace()

    margin = np.deg2rad(args.limit_margin_deg)
    Q = rng.uniform(scene.lo + margin, scene.hi - margin, (args.pool, len(scene.lo)))
    poses = np.zeros((args.pool, 7))
    from rbylearn.utils.geometry import matrix_to_quat
    for k, q in enumerate(Q):
        scene.set_q(q)
        p, R = scene.ee_pose()
        quat = matrix_to_quat(R)
        poses[k] = np.concatenate([p, quat if quat[0] >= 0 else -quat])
    in_ws = np.all((poses[:, :3] >= low + args.margin) & (poses[:, :3] <= high - args.margin), axis=1)
    Q, poses = Q[in_ws], poses[in_ws]
    print(f"Pool: {args.pool} joint samples, {len(poses)} with the hand in the workspace")

    D = np.linalg.norm(poses[:, None, :3] - demo_starts[None, :, :3], axis=2) * 100
    A = np.stack([rotations_deg(poses[:, 3:7], s[3:7]) for s in demo_starts], axis=1)
    di = np.digitize(D, DISTANCE_CM) - 1
    ri = np.clip(np.digitize(A, ROTATION_DEG) - 1, 0, len(ROTATION_DEG) - 2)
    ok = di < len(DISTANCE_CM) - 1
    used, checked, starts, rejected = set(), {}, [], {}
    n_demos = len(demo_starts)
    for i in range(len(DISTANCE_CM) - 1):
        for j in range(len(ROTATION_DEG) - 1):
            pairs = np.argwhere(ok & (di == i) & (ri == j))
            rng.shuffle(pairs)
            by_demo = {d: pairs[pairs[:, 1] == d, 0].tolist() for d in range(n_demos)}
            got, turn, stalled = 0, 0, 0
            while got < args.per_cell and stalled < n_demos:
                d = turn % n_demos
                turn += 1
                found = False
                while by_demo[d]:
                    p = by_demo[d].pop()
                    if p in used:
                        continue
                    if p not in checked:
                        scene.set_q(Q[p])
                        checked[p] = scene.valid()
                    if checked[p] is not None:
                        reason = checked[p].split(":")[0]
                        rejected[reason] = rejected.get(reason, 0) + 1
                        continue
                    used.add(p)
                    starts.append({"pose": poses[p].tolist(), "q_left": Q[p].tolist(), "anchor_demo": d,
                                   "distance_m": float(D[p, d] / 100), "rotation_deg": float(A[p, d]), "cell": [i, j],
                                   "cell_label": f"{label(DISTANCE_CM, i, 'cm')}, {label(ROTATION_DEG, j, 'deg')}"})
                    got += 1
                    found = True
                    break
                stalled = 0 if found else stalled + 1
            if got < args.per_cell:
                print(f"  cell {label(DISTANCE_CM, i, 'cm')}, {label(ROTATION_DEG, j, 'deg')}: only {got} starts (use a larger --pool)")
    print(f"{len(starts)} offline starts; candidates rejected: {rejected}")

    for k, s in enumerate(starts):
        s["id"] = k
    rank_for_simulator(starts, args.per_sim_cell, args.seed)
    n_sim = sum(s["sim"] for s in starts)
    print(f"{n_sim} simulator starts")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "dataset": DATASET, "torso_q": torso_q.tolist(), "right_arm_q": right_q.tolist(),
        "grid": {"distance_cm": DISTANCE_CM, "rotation_deg": ROTATION_DEG},
        "sim_grid": {"distance_cm": SIM_DISTANCE_CM, "rotation_deg": SIM_ROTATION_DEG, "names": SIM_NAMES},
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "demo_starts": demo_starts.tolist(), "starts": starts}, indent=1))
    plot(starts, demo_starts)
    lines = ["# Evaluation starts\n", f"{len(starts)} offline starts ({args.per_cell} per cell), {n_sim} for the simulator.\n",
             "| distance \\ rotation | " + " | ".join(label(ROTATION_DEG, j, "deg") for j in range(len(ROTATION_DEG) - 1)) + " |",
             "|---|" + "---|" * (len(ROTATION_DEG) - 1)]
    for i in range(len(DISTANCE_CM) - 1):
        lines.append(f"| {label(DISTANCE_CM, i, 'cm')} | " + " | ".join(
            str(sum(s["cell"] == [i, j] for s in starts)) for j in range(len(ROTATION_DEG) - 1)) + " |")
    (FIGURES / "starts.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {args.out}, {FIGURES}/starts.png, starts.md")
    write_dataset(json.loads(args.out.read_text()))


if __name__ == "__main__":
    main()
