"""
Simulator evaluation (METRICS.md, "Metrics", simulator rows): every policy run on the robot in the simulator from a fixed
set of the evaluation starts. By default the 36 simulator starts of make_starts.py (the coarse 3 x 3 grid: near/mid/far
by small/medium/large rotation, the 4 most different starts of each); --per-cell N takes the first N of each cell instead
(nested: --per-cell 8 is those 36 and the next 36), --ids any starts.

Per run:

    rod inside        the course's test (scripts/evaluate_sim.py's task_result) on where the simulator has the rod at the end
    converged         the logged hand path entered the region of convergence (1 cm and 5 deg around the goal) and stayed
                      in it until the run ended. Unlike offline, no "stopped moving" test: run_policy.py ends a run 3 s
                      after the gripper opens, often before the hand has fully settled
    convergence time  when the hand entered the region for good (s)
    ended             why the run stopped (run_policy.py: released the rod, stopped moving, timed out; or a safety stop)

Each run is the course's: scripts/run_policy.py's PolicyController (speed 0.7, no Enter), as scripts/evaluate_sim.py runs
it, from datasets/eval_starts (make_starts.py), where demo_<k> is start #k: the simulator puts the robot at the start's
joint angles at once, the torso, right arm and container as in every demo, and the rod back in the left hand.

    rby1-sim                                          # in another terminal
    python student/tools/eval_sim.py                  # baseline, PUMA, PUMA tuned, sNMODE; the 36 starts each
    python student/tools/eval_sim.py --policy puma=policies/policy_puma_bent/checkpoints/best.pt
    python student/tools/eval_sim.py --per-cell 8     # 72 starts (the 36 already run are kept)
    python student/tools/eval_sim.py --ids 17 42      # these starts
    python student/tools/eval_sim.py --report         # only the summary, from the runs done so far
    python student/tools/eval_sim.py --check-starts --per-cell 1000   # the robot holds still at every start? (~10 min)

One start by hand: python scripts/run_policy.py --checkpoint <policy.pt> --dataset datasets/eval_starts --demo 17 --duration 25

The runs are made one after the other in this process, as scripts/evaluate_sim.py makes them (a new PolicyController
for each); the results are kept in results/sim/runs.json as they come, so an evaluation stopped with Ctrl+C goes on
where it stopped (--redo to run them again).
Writes results/sim/summary.md, runs.csv and, with results/offline/results.json, the offline-vs-simulator comparison
(over the starts selected).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

import eval_common as ec  # noqa: E402  (same folder; puts student/ on the path)

OUT = ec.ROOT / "results" / "sim"
DURATION_S, SPEED = 25.0, 0.7


# ----------------------------------------------------------------------------------------------------- the starts
def select(starts: list[dict], per_cell: int | None, ids: list[int] | None) -> list[dict]:
    """The starts to run: these ids, or the first per_cell of each coarse cell (by sim_rank), by cell."""
    if ids:
        by_id = {s["id"]: s for s in starts}
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise SystemExit(f"No starts {missing} (there are {len(starts)})")
        return [by_id[i] for i in ids]
    if "sim_rank" not in starts[0]:
        raise SystemExit("The starts have no simulator ranks: python student/tools/make_starts.py --dataset-only")
    chosen = [s for s in starts if (s["sim_rank"] < per_cell if per_cell is not None else s["sim"])]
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
                         f"python student/tools/make_starts.py --dataset-only")


# ----------------------------------------------------------------------------------------------------- one run
class Interrupted(Exception):
    """Ctrl+C during a run (run_policy catches it, so it is told by how the run ended)."""


def one_run(checkpoint: str, demo: int, goal: np.ndarray, duration: float, speed: float) -> dict:
    """Run the policy from start demo_<demo> as scripts/evaluate_sim.py does (in this process, one controller after the
    other), and what came of it."""
    sys.path.insert(0, str(ec.ROOT / "scripts"))
    from run_policy import PolicyController
    from evaluate_sim import last_pose, task_result

    # goal_tolerance (0, 0): run_policy would stop the run as soon as the hand is within 0.5 cm / 3 deg of the goal, before
    # it stands still (so "converged" could not be told) and before the policy releases the rod. Without it the run ends
    # when the policy releases the rod (plus 3 s), stops moving for 3 s, or times out
    controller = PolicyController(checkpoint, demo, speed, duration=duration, dataset=str(ec.EVAL_DATASET),
                                  goal_tolerance=(0.0, 0.0), wait_for_enter=False)
    try:
        controller.run()
    finally:
        if controller.vision is not None:
            controller._vision_stop.set()
    if controller._hands is None:
        raise SystemExit("No gripper server: the simulator can't say where the rod and the container are")
    if controller.logger.path is None:  # stopped before the rollout began (Ctrl+C while going to the start)
        raise Interrupted
    run = Path(controller.logger.path)
    if (run / ec.FEATURE / "data.h5").exists():
        T_right = last_pose(run, "right.ee.pose")
        with h5py.File(run / ec.FEATURE / "data.h5", "r") as f:
            path, t = np.asarray(f["data"]), np.asarray(f["timestamps"]) / 1e6
    else:  # stopped before its first step (e.g. a safety stop at once): nothing logged, the robot is where it started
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


def check_starts(starts: list[dict], window_s: float = 0.5) -> list[tuple]:
    """Put the robot at each start in the simulator (as run_policy does, no command) and list those it doesn't hold still
    (a joint over 5 deg/s, or more than 1 deg from the start): the simulator snaps a joint back inside its limits."""
    from rbylearn.control_robot import ControlRobot
    c = ControlRobot(initial_pose="insertion", wait_for_enter=False, gripper=True, log_dir=None)
    c.jump_to_pose(c.q_init, 1.0)
    bad = []
    for k, s in enumerate(starts, 1):
        target = np.asarray(s["q_left"])
        c.jump_to_pose({"left_arm": target}, 1.0)
        peak, t0 = 0.0, time.time()
        while time.time() - t0 < window_s:
            peak = max(peak, float(np.rad2deg(np.abs(c.get_observation().qd["left_arm"])).max()))
            time.sleep(0.05)
        drift = np.rad2deg(np.abs(c.get_observation().q["left_arm"] - target))
        if peak > 5 or drift.max() > 1:
            bad.append((s["id"], int(np.argmax(drift)), round(peak), round(float(drift.max()), 1)))
            print(f"  start #{s['id']}: joint left_arm_{bad[-1][1]} moved {bad[-1][3]} deg (up to {bad[-1][2]} deg/s)")
        if k % 100 == 0:
            print(f"  {k} of {len(starts)} checked")
    c.jump_to_pose(c.q_init, 1.0)
    return bad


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


def rescore(r: dict, goal: np.ndarray) -> dict:
    """A run saved before sim_convergence: its convergence again, from its log (left unchanged without one)."""
    log = ec.ROOT / r.get("run", "") / ec.FEATURE / "data.h5"
    if "reached_time_s" in r or not r.get("run") or not log.exists():
        return r
    with h5py.File(log, "r") as f:
        path, t = np.asarray(f["data"]), np.asarray(f["timestamps"]) / 1e6
    return {**r, **sim_convergence(path, goal, t)}


# ----------------------------------------------------------------------------------------------------- summary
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


def report(runs: dict, sim: list[dict], names: list[str], starts_file: dict, goal: np.ndarray):
    rescored = {n: {s: rescore(r, goal) for s, r in rs.items()} for n, rs in runs.items()}
    if rescored != runs:  # runs saved before sim_convergence: kept with the new convergence, for the other tools too
        (OUT / "runs.json").write_text(json.dumps(rescored, indent=1))
    runs = rescored
    names = [n for n in names if n in runs] + [n for n in runs if n not in names]
    pct = lambda x: "-" if x is None else f"{x:.0%}"  # noqa: E731
    sec = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
    offline_file = ec.ROOT / "results" / "offline" / "results.json"
    offline = json.loads(offline_file.read_text())["rollouts"] if offline_file.exists() else {}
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
    if offline:
        lines += ["\n## Offline vs simulator (same starts)\n",
                  "Converged offline but not in the simulator points to the robot (joint limits, safety stops, the "
                  "controller); converged in the simulator but rod not inside points to the task (release, fall).\n",
                  "| Policy | Both converged | Offline only | Simulator only | Neither |", "| --- | --- | --- | --- | --- |"]
        for n in per_cell:
            if n not in offline:
                continue
            off = {r["start"]: r["converged"] for r in offline[n]}
            pairs = [(off.get(s["id"]), runs[n][str(s["id"])].get("converged")) for s in sim if str(s["id"]) in runs[n]]
            pairs = [(a, bool(b)) for a, b in pairs if a is not None]
            count = lambda a, b: sum(p == (a, b) for p in pairs)  # noqa: E731
            lines.append(f"| {n} | {count(True, True)} | {count(True, False)} | {count(False, True)} | {count(False, False)} |")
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


# ----------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", help="name=checkpoint (repeatable; default: the four presented models)")
    parser.add_argument("--starts", type=Path, default=ec.STARTS)
    parser.add_argument("--per-cell", type=int, default=None,
                        help="the first N starts of each coarse cell (default: the 36 simulator starts, 4 per cell)")
    parser.add_argument("--ids", type=int, nargs="*", help="only these starts (their ids: demo_<id> in datasets/eval_starts)")
    parser.add_argument("--duration", type=float, default=DURATION_S, help="s per run at most")
    parser.add_argument("--redo", action="store_true", help="run again the runs already in runs.json")
    parser.add_argument("--report", action="store_true", help="only write the summary from runs.json")
    parser.add_argument("--check-starts", action="store_true",
                        help="only check that the simulator holds the robot still at the selected starts (--per-cell 1000: all)")
    args = parser.parse_args()

    starts_file = ec.load_starts(args.starts)
    policies = ec.parse_policies(args.policy)
    episodes = __import__("rbylearn.learning.data", fromlist=["load_dataset"]).load_dataset(
        ec.ROOT / starts_file.get("dataset", ec.DATASET), features=[ec.FEATURE])
    goal = ec.goal_of(episodes, ec.run_split(next(iter(policies.values())))["training"])

    sim = select(starts_file["starts"], args.per_cell, args.ids)
    OUT.mkdir(parents=True, exist_ok=True)
    runs_file = OUT / "runs.json"
    runs = json.loads(runs_file.read_text()) if runs_file.exists() else {}
    if args.report:
        report(runs, sim, list(policies), starts_file, goal)
        return
    if args.check_starts:
        bad = check_starts(sim)
        print(f"{len(sim)} starts checked: " + ("the robot holds still at every one" if not bad else
              f"{len(bad)} where it doesn't (start, joint, deg/s, deg): {bad}"))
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
        except Exception as error:  # a run that fails is marked so; the others go on
            import traceback
            traceback.print_exc()
            result = {"rod_inside": False, "converged": False, "ended": f"process failed: {error!r}"}
        result.update(policy=name, start=s["id"], wall_s=round(time.time() - t0, 1))
        runs.setdefault(name, {})[str(s["id"])] = result
        runs_file.write_text(json.dumps(runs, indent=1))
        print(f"Result: rod {'inside' if result.get('rod_inside') else 'NOT inside'}, "
              f"{'converged' if result.get('converged') else 'not converged'}, ended: {result.get('ended')}")
    report(runs, sim, list(policies), starts_file, goal)


if __name__ == "__main__":
    main()
