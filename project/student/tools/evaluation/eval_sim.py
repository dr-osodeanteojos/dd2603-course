from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # student/tools
from common import eval_common as ec

OUT = ec.ROOT / "results" / "sim"
DURATION_S, SPEED, PER_CELL = 25.0, 0.7, ec.SIM_PER_CELL


def select(starts: list[dict], per_cell: int, ids: list[int] | None) -> list[dict]:
    """The starts to run: these ids, or the first per_cell of each coarse cell (by sim_rank), by cell."""
    if ids:
        by_id = {s["id"]: s for s in starts}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"No starts {missing} (there are {len(starts)})")
        return [by_id[i] for i in ids]
    if "sim_rank" not in starts[0]:
        raise SystemExit("The starts have no simulator ranks: python student/tools/data/make_starts.py --dataset-only")
    chosen = [s for s in starts if s["sim_rank"] < per_cell]
    return sorted(chosen, key=lambda s: (s["sim_cell"], s["sim_rank"]))


def check_dataset(starts: list[dict]) -> None:
    """datasets/eval_starts must be there and made from these starts."""
    folders = list(ec.EVAL_DATASET.glob("demo_*")) if ec.EVAL_DATASET.exists() else []
    sample = ec.EVAL_DATASET / f"demo_{starts[-1]['id']}" / "meta.json"
    ok = len(folders) == len(starts) and sample.exists()
    if ok:
        meta = json.loads(sample.read_text())
        ok = meta.get("id") == starts[-1]["id"] and np.isclose(meta.get("distance_m", -1), starts[-1]["distance_m"])
    if not ok:
        raise SystemExit(f"{ec.EVAL_DATASET.relative_to(ec.ROOT)} is missing or not made from these starts: "
                         f"python student/tools/data/make_starts.py --dataset-only")


class Interrupted(Exception):
    """Ctrl+C during a run (run_policy catches it, so it is told by how the run ended)."""


def one_run(checkpoint: str, demo: int, goal: np.ndarray, duration: float, speed: float) -> dict:
    """Run the policy from start demo_<demo> as scripts/evaluate_sim.py does."""
    sys.path.insert(0, str(ec.ROOT / "scripts"))
    from run_policy import PolicyController
    from evaluate_sim import last_pose, task_result

    controller = PolicyController(checkpoint, demo, speed, duration=duration, dataset=str(ec.EVAL_DATASET),
                                  goal_tolerance=(0.0, 0.0), wait_for_enter=False)
    try:
        controller.run()
    finally:
        if controller.vision is not None:
            controller._vision_stop.set()
    if controller._hands is None:
        raise SystemExit("No gripper server: the simulator can't say where the rod and the container are")
    if controller.logger.path is None:
        raise Interrupted
    run = Path(controller.logger.path)
    if (run / ec.FEATURE / "data.h5").exists():
        T_right = last_pose(run, "right.ee.pose")
        with h5py.File(run / ec.FEATURE / "data.h5", "r") as f:
            path, t = np.asarray(f["data"]), np.asarray(f["timestamps"]) / 1e6
    else:
        from rbylearn.learning.features import pose_to_vector
        obs = controller.get_observation()
        T_right, path, t = obs.ee_poses["right"], pose_to_vector(obs.ee_poses["left"])[None], np.zeros(1)
    result = task_result(controller._hands.objects(), T_right, controller.demo_objects)
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    ended = meta.get("ended") or getattr(controller, "stop_reason", None) or "unknown"
    if "ctrl+c" in ended.lower():
        raise Interrupted
    out = {**result, **sim_convergence(path, goal, t), "ended": ended, "duration_s": float(t[-1] - t[0]) if len(t) else 0.0,
           "run": str(run.relative_to(ec.ROOT)) if run.is_relative_to(ec.ROOT) else str(run)}
    return out


def ended_kind(ended: str) -> str:
    e = ended.lower()
    for key, kind in (("safety", "safety stop"), ("released", "released"), ("stopped moving", "stopped moving"),
                      ("timed out", "timed out"), ("goal reached", "goal reached"), ("process", "process failed")):
        if key in e:
            return kind
    return "other"


def sim_convergence(path: np.ndarray, goal: np.ndarray, t) -> dict:
    """ec.convergence, with converged = reached the region and stayed in it until the run ended (no stopped test)."""
    c = ec.convergence(path, goal, t)
    return {**c, "converged": c["inside"], "convergence_time_s": c["reached_time_s"]}


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    times = [r["convergence_time_s"] for r in rows if r.get("converged")]
    kinds = {}
    for r in rows:
        kinds[ended_kind(r.get("ended", ""))] = kinds.get(ended_kind(r.get("ended", "")), 0) + 1
    return {"n": n, "rod_inside": sum(bool(r.get("rod_inside")) for r in rows) / n,
            "converged": sum(bool(r.get("converged")) for r in rows) / n,
            "converged_not_rod_inside": sum(bool(r.get("converged")) and not r.get("rod_inside") for r in rows) / n,
            "convergence_time_median_s": float(np.median(times)) if times else None,
            "convergence_time_max_s": float(np.max(times)) if times else None, "ended": kinds}


def report(runs: dict, sim: list[dict], names: list[str]):
    names = [n for n in names if n in runs] + [n for n in runs if n not in names]
    pct = lambda x: "-" if x is None else f"{x:.0%}"  # noqa: E731
    sec = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
    lines = ["# Simulator evaluation\n",
             f"{len(sim)} starts (datasets/eval_starts; the coarse 3 x 3 grid's cells below), "
             f"run_policy.py at speed {SPEED:g} for at most {DURATION_S:g} s; region {ec.REGION_POS_M * 100:g} cm / "
             f"{ec.REGION_ROT_DEG:g} deg around the goal.\n",
             "## Overall\n",
             "| Policy | Runs | Rod inside | Converged | Converged, rod not inside | Conv. time median / max (s) | How the runs ended |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    per_cell = {}
    for n in names:
        rows = [runs[n][str(s["id"])] for s in sim if str(s["id"]) in runs[n]]
        if not rows:
            continue
        o = summarise(rows)
        ended = ", ".join(f"{k} {v}" for k, v in sorted(o["ended"].items(), key=lambda kv: -kv[1]))
        lines.append(f"| {n} | {o['n']}/{len(sim)} | {pct(o['rod_inside'])} | {pct(o['converged'])} | "
                     f"{pct(o['converged_not_rod_inside'])} | {sec(o['convergence_time_median_s'])} / "
                     f"{sec(o['convergence_time_max_s'])} | {ended} |")
        cells = {}
        for s in sim:
            if str(s["id"]) in runs[n]:
                cells.setdefault(s["sim_cell_label"], []).append(runs[n][str(s["id"])])
        per_cell[n] = cells
    for n, cells in per_cell.items():
        lines += [f"\n## {n} per cell\n", "| Cell | Runs | Rod inside | Converged | Conv. time median / max (s) |",
                  "| --- | --- | --- | --- | --- |"]
        for label, rows in cells.items():
            o = summarise(rows)
            lines.append(f"| {label} | {o['n']} | {pct(o['rod_inside'])} | {pct(o['converged'])} | "
                         f"{sec(o['convergence_time_median_s'])} / {sec(o['convergence_time_max_s'])} |")
    lines += ["\n## Runs that did not put the rod in\n",
              "Watch one again: python scripts/run_policy.py --checkpoint <policy.pt> --dataset datasets/eval_starts "
              "--demo <start> --duration 25\n", "| Policy | Start | Cell | Ended | Final error | Run |",
              "| --- | --- | --- | --- | --- | --- |"]
    for n in per_cell:
        for s in sim:
            r = runs[n].get(str(s["id"]))
            if r and not r.get("rod_inside"):
                err = ("-" if r.get("final_pos_error_m") is None else
                       f"{r['final_pos_error_m'] * 100:.1f} cm / {r['final_rot_error_deg']:.1f} deg")
                lines.append(f"| {n} | #{s['id']} | {s['sim_cell_label']} | {r.get('ended', '')} | {err} | {r.get('run', '')} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    with open(OUT / "runs.csv", "w", newline="") as f:
        keys = ["policy", "start", "sim_cell_label", "rod_inside", "insertion_depth_m", "converged", "convergence_time_s",
                "final_pos_error_m", "final_rot_error_deg", "ended", "duration_s", "run"]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for n in per_cell:
            for s in sim:
                if str(s["id"]) in runs[n]:
                    w.writerow({"policy": n, "start": s["id"], "sim_cell_label": s["sim_cell_label"], **runs[n][str(s["id"])]})
    print("\n".join(lines[:5 + len(per_cell)]))
    print(f"\nSaved {OUT / 'summary.md'}, {OUT / 'runs.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", help="name=checkpoint (repeatable; default: the four presented models)")
    parser.add_argument("--starts", type=Path, default=ec.STARTS)
    parser.add_argument("--per-cell", type=int, default=PER_CELL, help="the first N starts of each coarse cell")
    parser.add_argument("--ids", type=int, nargs="*", help="only these starts (their ids: demo_<id> in datasets/eval_starts)")
    parser.add_argument("--duration", type=float, default=DURATION_S, help="s per run at most")
    parser.add_argument("--redo", action="store_true", help="run again the runs already in runs.json")
    parser.add_argument("--report", action="store_true", help="only write the summary from runs.json")
    args = parser.parse_args()

    starts_file = ec.load_starts(args.starts)
    policies = ec.parse_policies(args.policy)
    from rbylearn.learning.data import load_dataset
    episodes = load_dataset(ec.ROOT / starts_file.get("dataset", ec.DATASET), features=[ec.FEATURE])
    goal = ec.goal_of(episodes, ec.run_split(next(iter(policies.values())))["training"])

    sim = select(starts_file["starts"], args.per_cell, args.ids)
    OUT.mkdir(parents=True, exist_ok=True)
    runs_file = OUT / "runs.json"
    runs = json.loads(runs_file.read_text()) if runs_file.exists() else {}
    if args.report:
        report(runs, sim, list(policies))
        return

    check_dataset(starts_file["starts"])
    todo = [(n, s["id"], s) for n in policies for s in sim if args.redo or str(s["id"]) not in runs.get(n, {})]
    print(f"{len(sim)} starts selected")
    per_policy = ", ".join(f"{n} {sum(t[0] == n for t in todo)} of {len(sim)}"
                           f"{f' ({len(sim) - sum(t[0] == n for t in todo)} already in runs.json)' if len(sim) - sum(t[0] == n for t in todo) else ''}"
                           for n in policies)
    print(f"{len(todo)} runs to do: {per_policy} (results kept in {runs_file.relative_to(ec.ROOT)})")
    for k, (name, j, s) in enumerate(todo, 1):
        print(f"\n{'─' * 60}\n{name}, start #{s['id']} ({s['sim_cell_label']}, {s['cell_label']}) - run {k} of {len(todo)}\n{'─' * 60}")
        t0 = time.time()
        try:
            result = one_run(str(policies[name]), j, goal, args.duration, SPEED)
        except (Interrupted, KeyboardInterrupt):
            print("\nStopped (Ctrl+C): this run is not saved; the same command goes on from it.")
            break
        except ConnectionError as error:
            raise SystemExit(f"{error}\nIs the simulator running (rby1-sim in another terminal)?")
        except Exception as error:
            import traceback
            traceback.print_exc()
            result = {"rod_inside": False, "converged": False, "ended": f"process failed: {error!r}"}
        result.update(policy=name, start=s["id"], wall_s=round(time.time() - t0, 1))
        runs.setdefault(name, {})[str(s["id"])] = result
        runs_file.write_text(json.dumps(runs, indent=1))
        print(f"Result: rod {'inside' if result.get('rod_inside') else 'NOT inside'}, "
              f"{'converged' if result.get('converged') else 'not converged'}, ended: {result.get('ended')}")
    report(runs, sim, list(policies))


if __name__ == "__main__":
    main()
