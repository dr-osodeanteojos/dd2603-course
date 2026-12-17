"""
Collisions in the simulator runs (eval_sim.py), from their logs: every run replayed geometrically, without the simulator.

The policies know nothing of the scene (future work: obstacle-aware policies). The simulator makes some contacts physical
and lets others pass through (their contype / conaffinity bits): the left arm passes through itself, the torso, the right
arm and the container, but the rod in the hand hits the container and the table, and the arm hits the table. So only a
physical collision can change how a simulator run ends; the pass-through ones would only matter on the real robot.

Per run (logs/PolicyController/run_<n>, the joint positions of the left arm, the torso and the right arm at 20 Hz):

  - every logged step is checked, and between two steps the joints are interpolated (sub-steps of at most --step-deg in any
    joint), so a short contact between two logged steps is not missed
  - the rod is in the left hand until the gripper opens (left.gripper.closing below half its starting value); after that
    the rod is no longer checked (in the simulator it falls), only the robot is
  - contacts (robot_scene.RobotScene, the simulator's own MuJoCo model, the rod in the hand included): every contact whose
    pair of bodies does not touch in the demos, or touches deeper than in the demos (plus --tol for the pass-through
    pairs: the physical ones the simulator keeps shallow, so any contact beyond the demos' counts)
  - grouped by what touches what:
        self           robot / robot, or the rod / robot            pass-through
        container      robot / the container (in the right hand)    pass-through
        environment    robot or rod / table or floor                physical
        rod-rim        the rod / the container, its tip outside the tube (the rim, the outside wall)   physical
        rod-insertion  the rod / the container, its tip inside the tube: the insertion itself, not counted

A run "collided" if it has a counted contact (all but rod-insertion) before the release (after it, the insertion is decided).
A run "reached a joint limit" if, before the release, a left-arm joint came within LIMIT_DEG of its limit (the rby1-sdk's,
which the simulator holds; the demos never come that close): the arm is clamped there, so the hand stops following the
policy, and it would not work on the real robot either. Reported (collisions.md), for rod inside and converged:

    simulator            as run
    collision-free       succeeded and did not collide (physical or pass-through) before the release
    valid runs           each policy's runs that did not reach a joint limit: the simulator and collision-free results on them
    real robot           collision-free and no joint limit, over all runs (a run that reached a limit counts as a failure)

with 95% intervals, how the colliding runs ended, which bodies collided first, and paired tests (McNemar, exact) between the
policies on the same starts for the simulator and collision-free results.

Only the policies run on the same starts are compared (--policy to choose them; by default those run on the most starts).

    python student/tools/sim_collisions.py                       # every run of results/sim/runs.json
    python student/tools/sim_collisions.py --logs /path/to/logs  # the logs are elsewhere (run_<n> folders)
    python student/tools/sim_collisions.py --report              # only the summary again, from collisions.json
    python student/tools/sim_collisions.py --log logs/PolicyController/run_1   # one log, printed

Writes results/sim/collisions.json, collisions.csv and collisions.md. Runs already in collisions.json are not replayed
again unless --redo.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from math import comb, sqrt
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import eval_common as ec  # noqa: E402
from robot_scene import FEATURES, SDK_LIMITS_DEG, RobotScene  # noqa: E402

PHYSICAL = ("environment", "rod-rim")  # the simulator makes these contacts physical: they can change how a run ends
PASS_THROUGH = ("self", "container")  # the simulator lets these pass through: they only matter on the real robot
COUNTED = (*PHYSICAL, *PASS_THROUGH)  # the groups that make a run "collided"
GROUPS = (*COUNTED, "rod-insertion")
LIMIT_DEG = 2.0  # deg: a left-arm joint this close to its limit (the rby1-sdk's, what the simulator holds) reached it
TIP_MARGIN = 0.002  # m: the rod's tip counts as inside the tube up to this far beyond its inner radius
TABLE_GEOMS = {"table_top", "floor"}
CLOSED_FRACTION = 0.5  # the rod is held while left.gripper.closing is above this fraction of its starting value


# ----------------------------------------------------------------------------------------------------- the scene
class Checker:
    """The robot and the scene, with the contacts the demos have allowed (as make_starts.py)."""

    def __init__(self, tol: float):
        from rbylearn.learning.data import load_dataset
        self.scene = RobotScene()
        episodes = load_dataset(ec.ROOT / ec.DATASET)
        self.scene.calibrate(episodes)
        self.tol = tol
        m = self.scene.m
        self.qadr = {c: np.array([m.jnt_qposadr[m.joint(j).id] for j in js])
                     for c, js in {"left_arm": [f"left_arm_{i}" for i in range(7)],
                                   "torso": [f"torso_{i}" for i in range(6)],
                                   "right_arm": [f"right_arm_{i}" for i in range(7)]}.items()}
        self.rod = m.body("rod_in_hand").id
        self.container = m.body("container").id
        self.table = {m.geom(n).id for n in TABLE_GEOMS}
        self.robot = self.scene.robot_bodies
        # The container's tube, in its own frame (its walls along z, open at the top): inner radius and the rim's height
        walls = [g for g in range(m.ngeom) if m.geom(g).name.startswith("container_wall")]
        self.tube_radius = min(np.linalg.norm(m.geom_pos[g][:2]) - m.geom_size[g][0] for g in walls)
        self.tube_top = max(m.geom_pos[g][2] + m.geom_size[g][2] for g in walls)
        self.tube_bottom = min(m.geom_pos[g][2] - m.geom_size[g][2] for g in walls)

    def part(self, geom: int) -> str:
        body = self.scene.m.geom_bodyid[geom]
        if geom in self.table:
            return "table"
        if body == self.rod:
            return "rod"
        if body == self.container:
            return "container"
        return "robot"

    def tip_inside(self) -> bool:
        """Whether the held rod's tip is inside the container's tube (below its rim, within its inner radius)."""
        d = self.scene.d
        tip = self.scene.rod_segment()[1]
        local = d.xmat[self.container].reshape(3, 3).T @ (tip - d.xpos[self.container])
        return bool(np.linalg.norm(local[:2]) < self.tube_radius + TIP_MARGIN and self.tube_bottom < local[2] < self.tube_top)

    def group(self, a: str, b: str) -> str:
        parts = {a, b}
        if "table" in parts:
            return "environment"
        if parts == {"rod", "container"}:
            return "rod-insertion" if self.tip_inside() else "rod-rim"
        if "container" in parts:
            return "container"
        return "self"  # robot / robot, rod / robot

    def contacts(self, q: dict[str, np.ndarray], rod_held: bool) -> list[dict]:
        """The contacts at these joint positions that the demos do not have (or deeper), with their group."""
        m, d = self.scene.m, self.scene.d
        for c, adr in self.qadr.items():
            d.qpos[adr] = q[c]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        deepest = {}
        for c in d.contact[:d.ncon]:
            pa, pb = self.part(c.geom1), self.part(c.geom2)
            if not rod_held and "rod" in (pa, pb):
                continue
            a, b = sorted((m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name))
            if a == b:
                continue
            depth = -float(c.dist)
            if depth < 0:
                continue  # not touching
            physical = "table" in (pa, pb) or {pa, pb} == {"rod", "container"}
            allowed = self.scene.allowed.get((a, b))
            if allowed is not None and depth <= allowed + (0.0 if physical else self.tol):
                continue  # as in the demos
            key = (a, b)
            if key not in deepest or depth > deepest[key]["depth_m"]:
                deepest[key] = {"pair": f"{a} / {b}", "group": self.group(pa, pb), "depth_m": depth}
        return list(deepest.values())


# ----------------------------------------------------------------------------------------------------- one run
def _load_one(folder: Path) -> dict:
    """One log folder (load_dataset reads a whole folder of runs: read this one through a temporary link)."""
    import tempfile
    from rbylearn.learning.data import load_dataset
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / folder.name).symlink_to(folder.resolve(), target_is_directory=True)
        cfg = folder.parent / "dataset_config.json"
        if cfg.exists():
            (Path(tmp) / "dataset_config.json").symlink_to(cfg.resolve())
        return load_dataset(tmp)[0]


def check_run(chk: Checker, log: dict, step_deg: float) -> dict:
    """Replays one run's joint positions (interpolated between the logged steps) and collects its contacts."""
    t = np.asarray(log[FEATURES["left_arm"] + ".timestamps"], float)
    Q = {c: np.asarray(log[FEATURES[c]], float) for c in ("left_arm", "torso", "right_arm")}
    n = min(len(t), *(len(v) for v in Q.values()))
    closing = np.asarray(log["left.gripper.closing"], float)[:n, 0]
    open_at = np.flatnonzero(closing < CLOSED_FRACTION * closing[0])
    release_k = int(open_at[0]) if closing[0] > 0.1 and len(open_at) else None
    t_release = float(t[release_k] - t[0]) if release_k is not None else None

    first = {g: None for g in GROUPS}
    first_any = {"before": None, "after": None}
    first_kind = {"physical": None, "pass_through": None}  # before the release
    deepest = {g: 0.0 for g in GROUPS}
    pairs = {}
    checked = 0
    for k in range(n):
        if k == 0:
            subs = [(0.0, k)]
        else:
            dq = max(np.abs(Q[c][k] - Q[c][k - 1]).max() for c in Q)
            m = int(np.clip(np.ceil(np.rad2deg(dq) / step_deg), 1, 50))
            subs = [(s / m, k) for s in range(1, m + 1)]
        for frac, kk in subs:
            q = {c: Q[c][kk] if kk == 0 else (1 - frac) * Q[c][kk - 1] + frac * Q[c][kk] for c in Q}
            tt = float((t[kk] if kk == 0 else (1 - frac) * t[kk - 1] + frac * t[kk]) - t[0])
            held = release_k is None or kk < release_k
            checked += 1
            for c in chk.contacts(q, held):
                g = c["group"]
                phase = "before" if held else "after"
                if first[g] is None:
                    first[g] = {"t_s": round(tt, 3), "pair": c["pair"], "depth_m": round(c["depth_m"], 4), "phase": phase}
                deepest[g] = max(deepest[g], c["depth_m"])
                pairs[c["pair"]] = max(pairs.get(c["pair"], 0.0), c["depth_m"])
                if g in COUNTED and first_any[phase] is None:
                    first_any[phase] = {"t_s": round(tt, 3), "pair": c["pair"], "group": g, "depth_m": round(c["depth_m"], 4)}
                kind = "physical" if g in PHYSICAL else "pass_through" if g in PASS_THROUGH else None
                if kind and held and first_kind[kind] is None:
                    first_kind[kind] = {"t_s": round(tt, 3), "pair": c["pair"], "group": g, "depth_m": round(c["depth_m"], 4)}
    before = first_any["before"]
    # Joint limits (the demos never come within LIMIT_DEG of one): the first logged step, before the release, where a
    # left-arm joint is that close to its limit
    q = np.rad2deg(Q["left_arm"][:n])
    lo, hi = np.array(SDK_LIMITS_DEG[0]), np.array(SDK_LIMITS_DEG[1])
    at = (q < lo + LIMIT_DEG) | (q > hi - LIMIT_DEG)
    held = np.arange(n) < (release_k if release_k is not None else n)
    hits = np.flatnonzero(at.any(1) & held)
    limit = None
    if len(hits):
        k = int(hits[0])
        j = int(np.flatnonzero(at[k])[0])
        limit = {"t_s": round(float(t[k] - t[0]), 3), "joint": f"left_arm_{j}", "q_deg": round(float(q[k, j]), 1),
                 "joints": [f"left_arm_{i}" for i in np.flatnonzero(at[held].any(0))],
                 "share_of_time": round(float(at[held].any(1).mean()), 3)}
    return {"collided": before is not None, "joint_limit": limit, "first_collision": before, "first_collision_after_release": first_any["after"],
            "first_physical": first_kind["physical"], "first_pass_through": first_kind["pass_through"],
            "groups_before_release": sorted(g for g in COUNTED if first[g] and first[g]["phase"] == "before"),
            "groups": {g: v for g, v in first.items() if v}, "deepest_m": {g: round(v, 4) for g, v in deepest.items() if v},
            "pairs": {p: round(v, 4) for p, v in sorted(pairs.items(), key=lambda x: -x[1])},
            "release_t_s": t_release, "duration_s": round(float(t[n - 1] - t[0]), 2), "logged_steps": int(n),
            "checked_poses": checked}


# ----------------------------------------------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact McNemar test: starts only a succeeded on, only b, and the two-sided p-value."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    p = 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, p)


# ----------------------------------------------------------------------------------------------------- report
def ended_kind(ended: str) -> str:
    for key, kind in (("released", "released"), ("Timed out", "timed out"), ("faster than", "safety stop: joint speed"),
                      ("moved at", "safety stop: joint speed"), ("workspace", "safety stop: workspace"),
                      ("stopped moving", "stopped moving")):
        if key in ended:
            return kind
    return ended[:40]


def report(runs: dict, col: dict, names: list[str], out: Path) -> str:
    def pct(x):
        return "-" if x is None or x != x else f"{x:.0%}"

    def rate(k: int, n: int) -> str:
        if n == 0:
            return "-"
        lo, hi = wilson(k, n)
        return f"{k / n:.0%} [{lo:.0%}, {hi:.0%}]"

    starts = sorted(set.intersection(*[set(runs[n]) for n in names]) & set.intersection(*[set(col[n]) for n in names]), key=int)
    collided = {n: np.array([col[n][s]["collided"] for s in starts]) for n in names}
    physical = {n: np.array([col[n][s].get("first_physical") is not None for s in starts]) for n in names}
    passing = {n: np.array([col[n][s].get("first_pass_through") is not None for s in starts]) for n in names}
    limited = {n: np.array([col[n][s].get("joint_limit") is not None for s in starts]) for n in names}
    no_limit_any = ~np.any([limited[n] for n in names], axis=0)  # starts where no policy reached a joint limit

    def ok(n, key):
        return np.array([bool(runs[n][s].get(key)) for s in starts])

    L = ["# Collisions in the simulator runs\n",
         f"{len(starts)} starts run by every policy ({', '.join(names)}), replayed from their logs (the rod in the hand "
         "included). Contacts beyond the demos' before the rod is released, in two kinds:\n",
         "- physical (the simulator makes them real, so they can change how a run ends): the rod against the container "
         "with its tip outside the tube (rim, outside wall), the robot or the rod against the table or the floor",
         "- pass-through (the simulator lets the arm through, so they only matter on the real robot): the robot against "
         "itself, the rod against the robot, the robot against the container\n",
         "The rod against the container with its tip inside the tube is the insertion itself: listed, not counted.\n",
         "## Collisions per policy\n",
         "| Policy | Collided | Physical | Rod on the rim / outside | Table / floor | Pass-through | Self | Arm on the container | "
         "Rod inside the tube (not counted) | Reached a joint limit | Collided or reached a limit |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for n in names:
        rs = [col[n][s] for s in starts]
        by = {g: sum(g in r["groups_before_release"] for r in rs) / len(rs) for g in COUNTED}
        ins = sum("rod-insertion" in r["groups"] for r in rs) / len(rs)
        L.append(f"| {n} | {rate(int(collided[n].sum()), len(rs))} | {pct(physical[n].mean())} | {pct(by['rod-rim'])} | "
                 f"{pct(by['environment'])} | {pct(passing[n].mean())} | {pct(by['self'])} | {pct(by['container'])} | {pct(ins)} | "
                 f"{pct(limited[n].mean())} | {pct((collided[n] | limited[n]).mean())} |")

    kinds = ("released", "timed out", "safety stop: joint speed", "safety stop: workspace", "stopped moving")
    L += ["\n## How the runs with a physical collision ended\n",
          "| Policy | " + " | ".join(kinds) + " | Rod inside anyway | Converged anyway |", "| --- " * (len(kinds) + 3) + "|"]
    for n in names:
        rs = [runs[n][s] for s, c in zip(starts, physical[n]) if c]
        ends = [ended_kind(r["ended"]) for r in rs]
        L.append(f"| {n} ({len(rs)}) | " + " | ".join(str(ends.count(k)) for k in kinds) +
                 f" | {sum(bool(r.get('rod_inside')) for r in rs)} | {sum(bool(r.get('converged')) for r in rs)} |")

    pair_count = {}
    for n in names:
        for s in starts:
            f = col[n][s]["first_collision"]
            if f:
                key = (f["group"], f["pair"])
                pair_count[key] = pair_count.get(key, 0) + 1
    L += ["\n## First collisions: which bodies (all policies)\n", "| Group | Bodies | Runs |", "| --- | --- | --- |"]
    L += [f"| {g} | {p} | {k} |" for (g, p), k in sorted(pair_count.items(), key=lambda x: -x[1])[:15]]

    lj = {}
    for n in names:
        for s in starts:
            f = col[n][s].get("joint_limit")
            if f:
                lj[f["joint"]] = lj.get(f["joint"], 0) + 1
    L += ["\n## Joint limits\n",
          f"A run reached a joint limit if, before the release, a left-arm joint came within {LIMIT_DEG:g} deg of its limit "
          "(the rby1-sdk's, which the simulator holds): the demos never do. The safety layer clamps the arm there, so the hand "
          "stops following the policy. First joint to reach its limit, runs (all policies): " +
          ", ".join(f"{j} {k}" for j, k in sorted(lj.items())) + ".\n"]

    for key, title in (("rod_inside", "Rod inside"), ("converged", "Converged (reached the region and stayed)")):
        L += [f"\n## {title}\n",
              "95% intervals (Wilson). Collision-free: succeeded with no collision (physical or pass-through) before the "
              "release. Valid runs: the runs that did not reach a joint limit (each policy has its own). Real robot: "
              "collision-free and no joint limit, over all runs (a run that reached a limit counts as a failure).\n",
              "| Policy | Simulator | Collision-free | Valid runs | Simulator, valid runs | Collision-free, valid runs | "
              "Real robot (limits = failures) |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for n in names:
            sim = ok(n, key)
            free = sim & ~collided[n]
            valid = ~limited[n]
            L.append(f"| {n} | {rate(int(sim.sum()), len(sim))} | {rate(int(free.sum()), len(sim))} | {int(valid.sum())} | "
                     f"{rate(int(sim[valid].sum()), int(valid.sum()))} | {rate(int(free[valid].sum()), int(valid.sum()))} | "
                     f"{rate(int((free & valid).sum()), len(sim))} |")
        m = int(no_limit_any.sum())
        L += [f"\nOn the {m} starts where no policy reached a joint limit (the same starts for every policy): " +
              ", ".join(f"{n} {rate(int((ok(n, key) & ~collided[n])[no_limit_any].sum()), m)}" for n in names) +
              " (collision-free).\n"]
        L += [f"Paired test (exact McNemar) on the {len(starts)} starts, p-value: simulator / collision-free / real robot.\n",
              "| | " + " | ".join(names[1:]) + " |", "| --- " * len(names) + "|"]
        for i, a in enumerate(names[:-1]):
            cells = []
            for j, b in enumerate(names[1:], start=1):
                if j <= i:
                    cells.append("")
                    continue
                sa, sb = ok(a, key), ok(b, key)
                fa, fb = sa & ~collided[a], sb & ~collided[b]
                cells.append(f"{mcnemar(sa, sb)[2]:.2f} / {mcnemar(fa, fb)[2]:.2f} / "
                             f"{mcnemar(fa & ~limited[a], fb & ~limited[b])[2]:.2f}")
            L.append(f"| {a} | " + " | ".join(cells) + " |")

    L += ["\n## Notes\n",
          "- Replayed with robot_scene.py (the simulator's MuJoCo model, with the rod in the left hand): every logged step "
          "(20 Hz), and between two steps the joints interpolated so no joint moves more than the sub-step (default 1 deg).",
          "- Allowed: the contacts the demos themselves have (neighbouring links' meshes, the hand on the container, the rod "
          "barely touching the tube), up to their depth in the demos (plus the tolerance, for the pass-through pairs).",
          "- The rod is checked while held: until left.gripper.closing falls below half its starting value.",
          "- 'Valid runs' compares the policies on different starts (each its own runs without a joint limit): the paired "
          "tests and the real-robot column use the same starts for every policy."]
    text = "\n".join(L) + "\n"
    (out / "collisions.md").write_text(text)
    return text


# ----------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", type=Path, default=ec.ROOT / "results" / "sim", help="eval_sim.py's folder (runs.json)")
    parser.add_argument("--logs", type=Path, help="folder with the run_<n> logs (default: where runs.json says)")
    parser.add_argument("--policy", action="append", help="policy name in runs.json (repeatable; default: all)")
    parser.add_argument("--step-deg", type=float, default=1.0, help="largest joint change between two checks (deg)")
    parser.add_argument("--tol", type=float, default=0.002, help="depth beyond the demos' that counts (m)")
    parser.add_argument("--redo", action="store_true", help="replay runs already in collisions.json again")
    parser.add_argument("--report", action="store_true", help="only write the summary from collisions.json")
    parser.add_argument("--log", type=Path, action="append", help="check these log folders only, and print the result")
    args = parser.parse_args()

    if args.log:
        chk = Checker(args.tol)
        for folder in args.log:
            folder = folder if folder.is_absolute() else ec.ROOT / folder
            t0 = time.time()
            res = check_run(chk, _load_one(folder), args.step_deg)
            print(f"{folder.name}: {json.dumps(res, indent=1)}\n({time.time() - t0:.1f} s)")
        return

    runs = json.loads((args.sim / "runs.json").read_text())
    most = max(len(v) for v in runs.values())
    names = args.policy or [n for n in runs if len(runs[n]) == most]  # the policies run on the most starts
    path = args.sim / "collisions.json"
    col = json.loads(path.read_text()) if path.exists() else {}
    if not args.report:
        chk, missing, done = None, [], 0
        todo = [(n, s) for n in names for s in runs[n] if args.redo or s not in col.get(n, {})]
        print(f"{len(todo)} runs to replay")
        t0 = time.time()
        for i, (n, s) in enumerate(todo):
            r = runs[n][s]
            folder = Path(r["run"])
            folder = (args.logs / folder.name) if args.logs else (folder if folder.is_absolute() else ec.ROOT / folder)
            if not folder.exists():
                missing.append(str(folder))
                continue
            chk = chk or Checker(args.tol)
            log = _load_one(folder)
            meta = log.get("meta", {})
            if "demo" in meta and int(meta["demo"]) != int(s):
                print(f"warning: {folder} is start {meta['demo']}, not {s} ({n}): skipped")
                continue
            col.setdefault(n, {})[s] = {"policy": n, "start": int(s), "run": r["run"], **check_run(chk, log, args.step_deg)}
            done += 1
            if done % 20 == 0:
                path.write_text(json.dumps(col, indent=1))
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f} s)")
        if not col:
            raise SystemExit(f"No run replayed: {len(missing)} runs without a log (e.g. {missing[0] if missing else '-'}): "
                             "pass --logs <folder with the run_<n> logs>")
        path.write_text(json.dumps(col, indent=1))
        if missing:
            print(f"{len(missing)} runs without a log (e.g. {missing[0]}): pass --logs <folder with the run_<n> logs>")
        with open(args.sim / "collisions.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["policy", "start", "run", "collided", "first_t_s", "first_pair", "first_group", "first_depth_m",
                        "first_physical_t_s", "first_physical_pair", "first_pass_through_t_s", "first_pass_through_pair",
                        "groups_before_release", "release_t_s", "ended", "rod_inside", "converged"])
            for n in col:
                for s, c in col[n].items():
                    fc, r = c["first_collision"] or {}, runs.get(n, {}).get(s, {})
                    fp, ft = c.get("first_physical") or {}, c.get("first_pass_through") or {}
                    w.writerow([n, s, c["run"], c["collided"], fc.get("t_s"), fc.get("pair"), fc.get("group"),
                                fc.get("depth_m"), fp.get("t_s"), fp.get("pair"), ft.get("t_s"), ft.get("pair"),
                                ";".join(c["groups_before_release"]), c["release_t_s"],
                                r.get("ended"), r.get("rod_inside"), r.get("converged")])
    names = [n for n in names if col.get(n)]
    if not names:
        raise SystemExit("No replayed runs: the logs are needed (see --logs)")
    print(report(runs, col, names, args.sim))
    print(f"Saved {args.sim / 'collisions.json'}, collisions.csv, collisions.md")


if __name__ == "__main__":
    main()
