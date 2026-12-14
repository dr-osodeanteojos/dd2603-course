"""
Interactive 3D view (one HTML file, opens in a browser) of the demos, the start points, PUMA's sampled points, the
robot and the scene and, given an eval_offline.py folder, the rollouts.

Everything is in the robot's base frame (that of left.ee.pose). The robot, the rod in its left hand, the container in
its right hand and the table are drawn from the simulator's own MuJoCo model (robot_scene.py). Pick a trajectory (a demo, or a policy's rollout) and play it: the robot follows it (a demo: its recorded
joint positions; a rollout: inverse kinematics, only to draw the arm).

The panel on the left shows or hides each part (checkboxes, or their keys), and has presets; press ? in the page for
the keys. Mouse: drag to turn, scroll to zoom, right-drag to move.

    python student/tools/interactive_plot.py                              # demos, starts, robot and scene
    python student/tools/interactive_plot.py --results results/offline    # plus the rollouts of an eval_offline.py run
    python student/tools/interactive_plot.py --sim results/sim            # plus the simulator runs of eval_sim.py (by outcome)

Writes <results>/interactive.html, or results/interactive.html without --results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from robot_scene import RobotScene  # noqa: E402  (same folder)
from rbylearn.learning.data import load_dataset  # noqa: E402
from rbylearn.project import load_project  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FEATURE = "left.ee.pose"
OUTCOME_COLORS = {"converged": "#2ca02c", "did not converge": "#ff7f0e", "diverged": "#000000"}  # eval_offline.py's outcomes
POLICY_KEYS = ("q", "w", "e", "r")
SIM_KEYS = ("z", "x", "c", "v")
# eval_sim.py runs, by how they ended
SIM_COLORS = {"rod inside": "#2ca02c", "released, rod lost": "#ff7f0e", "timed out": "#9467bd", "safety stop": "#d62728",
              "other": "#7f7f7f"}
MAX_FRAMES = 90


def r3(a):
    """Rounded to mm, NaN as None (JSON null)."""
    a = np.round(np.asarray(a, float), 3)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()]


def joined(segments) -> tuple[list, list, list]:
    """x, y, z lists of several polylines in one trace (None between them)."""
    xs, ys, zs = [], [], []
    for p in segments:
        p = np.asarray(p)
        xs += r3(p[:, 0]) + [None]
        ys += r3(p[:, 1]) + [None]
        zs += r3(p[:, 2]) + [None]
    return xs, ys, zs


def box_lines(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return joined([np.array([c[i], c[j]]) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(c[i] - c[j]) > 1e-9) == 1])


class Drawing:
    """The robot drawn in two parts: what never moves in these demos (base, torso, right arm and the container) and
    the left arm with its hand and the rod."""

    def __init__(self, scene: RobotScene):
        self.scene = scene
        m = scene.m
        left_root = m.body("link_left_arm_0").id

        def in_left(b):
            while b > 0:
                if b == left_root:
                    return True
                b = m.body_parentid[b]
            return False
        self.left = {b for b in scene.robot_bodies if in_left(b)}

    def segments(self, left: bool):
        m, d = self.scene.m, self.scene.d
        segs = []
        for b in self.scene.robot_bodies:
            parent = m.body_parentid[b]
            if parent in self.scene.robot_bodies and "FT_SENSOR" not in m.body(b).name and (b in self.left) == left:
                segs.append(np.array([d.xpos[parent], d.xpos[b]]))
        return segs

    def frame(self) -> dict:
        """The moving part at the current joint positions: arm segments, rod, hand."""
        d = self.scene.d
        return {"arm": joined(self.segments(left=True)), "rod": joined([self.scene.rod_segment()]),
                "hand": r3(d.xpos[self.scene.ee])}


# ----------------------------------------------------------------------------------------------------- trajectories
def demo_animation(drawing: Drawing, e: dict, i: int, split: str) -> dict:
    scene = drawing.scene
    scene.set_fixed(e)
    poses, qs = e[FEATURE], e["left.arm.joints.position"]
    ts = e[FEATURE + ".timestamps"] - e[FEATURE + ".timestamps"][0]
    idx = np.unique(np.linspace(0, len(poses) - 1, min(MAX_FRAMES, len(poses))).astype(int))
    frames = []
    for t in idx:
        scene.set_q(qs[t])
        f = drawing.frame()
        f["t"], f["status"] = round(float(ts[t]), 2), ""
        frames.append(f)
    return {"label": f"demo {i} ({split})", "group": "Demos", "info": f"Demo {i} ({split}): recorded joint positions, {ts[-1]:.1f} s",
            "path": joined([poses[:, :3]]), "frames": frames}


def rollout_animation(drawing: Drawing, path: np.ndarray, q0, anchor: dict, label: str, group: str, info: str, dt: float) -> dict:
    """The robot following a rollout with inverse kinematics (only to draw it); the arm stays where it last could follow."""
    scene = drawing.scene
    scene.set_fixed(anchor)
    finite = np.all(np.isfinite(path), axis=1) & (np.linalg.norm(np.nan_to_num(path[:, :3]), axis=1) < 3)
    last = int(np.flatnonzero(~finite)[0]) if not finite.all() else len(path)
    idx = np.unique(np.linspace(0, max(last - 1, 0), min(MAX_FRAMES, max(last, 1))).astype(int))
    q, frames, reach_lost = np.asarray(q0, float), [], False
    for t in idx:
        status = ""
        if not reach_lost:
            q_new, reached = scene.ik(path[t], q, iterations=60)
            if reached:
                q = q_new
            else:
                reach_lost = True
        scene.set_q(q)
        f = drawing.frame()
        if reach_lost:
            f["hand"] = r3(path[t, :3])  # the hand marker goes on along the path the arm can't follow
            status = "the drawn arm can't follow here (the hand marker goes on along the path)"
        f["t"], f["status"] = round(float(t * dt), 2), status
        frames.append(f)
    view = path[:last][np.all(np.abs(path[:last, :3]) < 3, axis=1)]
    return {"label": label, "group": group, "info": info, "path": joined([view[:, :3]]), "frames": frames}


def sim_kind(r: dict) -> str:
    e = r.get("ended", "").lower()
    if r.get("rod_inside"):
        return "rod inside"
    return ("released, rod lost" if "released" in e else "timed out" if "timed out" in e else
            "safety stop" if "safety" in e else "other")


def sim_log(run: str) -> dict | None:
    """A simulator run's log (logs/PolicyController/run_<k>): hand path, joints, gripper command, times."""
    import h5py
    d = ROOT / run
    if not (d / FEATURE / "data.h5").exists():
        return None
    out = {}
    for key, feature in (("pose", FEATURE), ("q", "left.arm.joints.position"), ("grip", "left.commands.gripper")):
        if (d / feature / "data.h5").exists():
            with h5py.File(d / feature / "data.h5", "r") as f:
                out[key], out[key + "_t"] = np.asarray(f["data"]), np.asarray(f["timestamps"]) / 1e6
    g = out.get("grip")
    closed = np.flatnonzero(g[:, 0] > 0.5) if g is not None else []
    out["release_t"] = (out["grip_t"][closed[-1] + 1] if len(closed) and closed[-1] + 1 < len(g) else None)
    return out


def sim_animation(drawing: Drawing, anchor: dict, log: dict, label: str, group: str, info: str) -> dict:
    """The robot as the simulator logged it (its joint positions)."""
    scene = drawing.scene
    scene.set_fixed(anchor)
    qs, tq, t0 = log["q"], log["q_t"], log["pose_t"][0]
    idx = np.unique(np.linspace(0, len(qs) - 1, min(MAX_FRAMES, len(qs))).astype(int))
    frames = []
    for k in idx:
        scene.set_q(qs[k])
        f = drawing.frame()
        released = log["release_t"] is not None and tq[k] >= log["release_t"]
        f["t"], f["status"] = round(float(tq[k] - t0), 2), "gripper open: the rod was released" if released else ""
        frames.append(f)
    return {"label": label, "group": group, "info": info, "path": joined([log["pose"][:, :3]]), "frames": frames}


# ----------------------------------------------------------------------------------------------------- page
def build(out_html: Path, results_dir: Path | None = None, n_puma_samples: int = 300, seed: int = 0,
          sim_dir: Path | None = None) -> Path:
    import plotly.graph_objects as go

    traces, groups = [], {}

    def add(trace, key, label, visible=True):
        trace.showlegend = False
        trace.visible = visible
        traces.append(trace)
        g = groups.setdefault(label, {"key": key, "ids": [], "visible": visible})
        g["ids"].append(len(traces) - 1)
        return len(traces) - 1

    # Data -------------------------------------------------------------------------------------------------------
    results = None
    if results_dir is not None:
        results = json.loads((results_dir / "results.json").read_text())
        paths_npz = np.load(results_dir / "paths.npz")
        dataset, split = results["dataset"], results["split"]
        centre, half = np.array(results["sampled_box"]["centre"]), np.array(results["sampled_box"]["half_size"])
        goal = np.array(results["goal"])
        region_cm = results["settings"]["region_pos_cm"]
        dt = results["settings"].get("dt", 0.05)
    else:
        config = load_project()
        dataset = config["dataset"]
        run = ROOT / "policies" / config["policy_name"]
        split_file = next((p / "split.json" for p in (run, ROOT / "policies" / "policy_baseline") if (p / "split.json").exists()), None)
        split = json.loads(split_file.read_text()) if split_file else None
        region_cm, dt = 1.0, 0.05
    episodes = load_dataset(ROOT / dataset)
    split = split or {"training": list(range(len(episodes))), "validation": []}
    train_ids, val_ids = split["training"], split.get("validation", [])
    if results is None:
        from eval_common import mean_pose
        goal = mean_pose(np.array([episodes[i][FEATURE][-1] for i in train_ids]))
        positions = np.concatenate([episodes[i][FEATURE][:, :3] for i in train_ids])
        centre, half = (positions.max(0) + positions.min(0)) / 2, (positions.max(0) - positions.min(0)) / 2
    import yaml
    ws = yaml.safe_load((ROOT / "configs" / "safety_configs.yaml").read_text())["workspace"]
    ws_lo, ws_hi = np.array([ws["x"][0], ws["y"][0], ws["z"][0]]), np.array([ws["x"][1], ws["y"][1], ws["z"][1]])

    # Robot and scene --------------------------------------------------------------------------------------------
    scene = RobotScene()
    drawing = Drawing(scene)
    first = episodes[train_ids[0]]
    scene.set_fixed(first)
    scene.set_q(first["left.arm.joints.position"][0])
    ROBOT = "Robot, rod, container, table"
    xs, ys, zs = joined(drawing.segments(left=False))
    add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines+markers", line=dict(color="#4d4d4d", width=10), marker=dict(size=3, color="#222"),
                     hoverinfo="skip"), "1", ROBOT)
    v, f = scene.mesh("container_look")
    add(go.Mesh3d(x=r3(v[:, 0]), y=r3(v[:, 1]), z=r3(v[:, 2]), i=f[:, 0], j=f[:, 1], k=f[:, 2], color="#2667cc", opacity=0.6,
                  hovertext="container (held by the right hand)", hoverinfo="text"), "1", ROBOT)
    v, f = scene.box("table_top")
    add(go.Mesh3d(x=r3(v[:, 0]), y=r3(v[:, 1]), z=r3(v[:, 2]), i=f[:, 0], j=f[:, 1], k=f[:, 2], color="#555", opacity=0.35,
                  hovertext="table top", hoverinfo="text"), "1", ROBOT)
    add(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["robot base (0, 0, 0)"], textposition="bottom center",
                     marker=dict(size=5, color="black"), hovertext="robot base: x forward, y left, z up", hoverinfo="text"), "1", ROBOT)
    f0 = drawing.frame()
    arm_id = add(go.Scatter3d(x=f0["arm"][0], y=f0["arm"][1], z=f0["arm"][2], mode="lines+markers", line=dict(color="#222", width=10),
                              marker=dict(size=3, color="#000"), hoverinfo="skip"), "1", ROBOT)
    rod_id = add(go.Scatter3d(x=f0["rod"][0], y=f0["rod"][1], z=f0["rod"][2], mode="lines", line=dict(color="#d9480f", width=12),
                              hovertext="rod", hoverinfo="text"), "1", ROBOT)
    hand_id = add(go.Scatter3d(x=[f0["hand"][0]], y=[f0["hand"][1]], z=[f0["hand"][2]], mode="markers",
                               marker=dict(size=7, color="#f2c200", line=dict(color="black", width=1)), hovertext="hand (left.ee.pose)",
                               hoverinfo="text"), "1", ROBOT)
    sel_id = add(go.Scatter3d(x=[], y=[], z=[], mode="lines", line=dict(color="#f2c200", width=7), hoverinfo="skip"),
                 "1", ROBOT)

    # Demos and starts -------------------------------------------------------------------------------------------
    for ids, key, label, color in ((train_ids, "2", "Training demos", "#7f7f7f"), (val_ids, "3", "Validation demos", "#17becf")):
        for i in ids:
            p = episodes[i][FEATURE]
            t = episodes[i][FEATURE + ".timestamps"] - episodes[i][FEATURE + ".timestamps"][0]
            add(go.Scatter3d(x=r3(p[:, 0]), y=r3(p[:, 1]), z=r3(p[:, 2]), mode="lines", line=dict(color=color, width=4),
                             text=[f"demo {i}, t = {s:.1f} s" for s in t], hoverinfo="text"), key, label)
    for ids, color, symbol, name in ((train_ids, "#1f77b4", "circle", "training"), (val_ids, "#17becf", "diamond", "validation")):
        if ids:
            S = np.array([episodes[i][FEATURE][0] for i in ids])
            add(go.Scatter3d(x=r3(S[:, 0]), y=r3(S[:, 1]), z=r3(S[:, 2]), mode="markers",
                             marker=dict(size=7, color=color, symbol=symbol, line=dict(color="black", width=1)),
                             text=[f"demo {i} start ({name})" for i in ids], hoverinfo="text"), "4", "Demo starts")

    if results is not None:
        S = np.array([s["pose"] for s in results["starts"]])
        hover = [f"start #{k} ({s['cell_label']}): {s['distance_m'] * 100:.0f} cm and {s['rotation_deg']:.0f} deg from "
                 f"demo {s['anchor_demo']}'s start" for k, s in enumerate(results["starts"])]
        add(go.Scatter3d(x=r3(S[:, 0]), y=r3(S[:, 1]), z=r3(S[:, 2]), mode="markers", marker=dict(size=3, color="#d62728"),
                         text=hover, hoverinfo="text"), "5", "Evaluated starts")

    # PUMA's box, samples, goal, workspace -----------------------------------------------------------------------
    xs, ys, zs = box_lines(centre - half, centre + half)
    add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="black", dash="dash", width=3), hoverinfo="skip"),
        "7", "PUMA's sampled box")
    rng = np.random.default_rng(seed)
    samples = centre + half * rng.uniform(-1, 1, (n_puma_samples, 3))
    add(go.Scatter3d(x=r3(samples[:, 0]), y=r3(samples[:, 1]), z=r3(samples[:, 2]), mode="markers", marker=dict(size=2, color="#9467bd", opacity=0.6),
                     hovertext="a state PUMA's stability and boundary losses sample (uniform in the box, any orientation)", hoverinfo="text"),
        "8", f"PUMA's sampled points ({n_puma_samples}, one batch)", visible=False)
    u, w = np.mgrid[0:2 * np.pi:24j, 0:np.pi:12j]
    rad = region_cm / 100
    add(go.Surface(x=goal[0] + rad * np.cos(u) * np.sin(w), y=goal[1] + rad * np.sin(u) * np.sin(w), z=goal[2] + rad * np.cos(w),
                   opacity=0.3, showscale=False, colorscale=[[0, "#2ca02c"], [1, "#2ca02c"]], hoverinfo="skip"),
        "9", f"Goal (attractor) and goal region ({region_cm:g} cm)")
    add(go.Scatter3d(x=[goal[0]], y=[goal[1]], z=[goal[2]], mode="markers", marker=dict(size=6, color="black", symbol="diamond"),
                     hovertext=f"goal {np.round(goal[:3], 3)}", hoverinfo="text"), "9", f"Goal (attractor) and goal region ({region_cm:g} cm)")
    xs, ys, zs = box_lines(ws_lo, ws_hi)
    add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color="#d62728", dash="dot", width=2), hoverinfo="skip"),
        "0", "Safety workspace box", visible=False)

    # Rollouts -------------------------------------------------------------------------------------------
    animations = [demo_animation(drawing, episodes[i], i, "training" if i in train_ids else "validation")
                  for i in sorted(train_ids + val_ids)]
    if results is not None:
        names = list(results["rollouts"])
        for n_i, name in enumerate(names):
            rows, P = results["rollouts"][name], paths_npz[name]
            label = f"Rollouts: {name}"
            for outcome, color in OUTCOME_COLORS.items():
                ks = [k for k, r in enumerate(rows) if r["outcome"] == outcome]
                if not ks:
                    continue
                segs, text = [], []
                for k in ks:
                    p = P[k][::4]
                    ok = np.all(np.isfinite(p), axis=1) & np.all((p[:, :3] > ws_lo - 0.3) & (p[:, :3] < ws_hi + 0.3), axis=1)
                    cut = np.flatnonzero(~ok)
                    p = p[:cut[0]] if len(cut) else p
                    if len(p) < 2:
                        continue
                    segs.append(p[:, :3])
                    text += [f"{name} #{k}: {outcome}"] * len(p) + [None]
                xs, ys, zs = joined(segs)
                add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=2), opacity=0.6, text=text, hoverinfo="text"),
                    POLICY_KEYS[n_i % 4], label, visible=False)

            # Trajectories to play: the failures, and some successes
            pick_rng = np.random.default_rng(seed + n_i)
            fails = [k for k, r in enumerate(rows) if not r["success"]]
            successes = [k for k, r in enumerate(rows) if r["success"]]
            chosen = ([("did not converge", k) for k in fails[:20]] +
                      [("converged", int(k)) for k in pick_rng.permutation(successes)[:20]])
            for kind, k in chosen:
                r, s = rows[k], results["starts"][k]
                info = (f"{name}, start #{k} ({s['distance_m'] * 100:.0f} cm and {s['rotation_deg']:.0f} deg from demo "
                        f"{s['anchor_demo']}'s start): {r['outcome']}, ends {r.get('final_pos_error_m', np.nan) * 100:.1f} cm / "
                        f"{r.get('final_rot_error_deg', np.nan):.1f} deg from the goal")
                q0 = s.get("q_start", episodes[s["anchor_demo"]]["left.arm.joints.position"][0])
                animations.append(rollout_animation(drawing, P[k], q0, episodes[s["anchor_demo"]], f"{name} #{k}",
                                                    f"{name}: {kind}", info, dt))
        print(f"{len(animations)} trajectories to play")

    # Simulator runs (eval_sim.py) ---------------------------------------------------------------------------
    sim_starts = []
    if sim_dir is not None:
        from eval_common import load_starts
        runs = json.loads((sim_dir / "runs.json").read_text())
        by_id = {s["id"]: s for s in load_starts()["starts"]}
        anchor = episodes[train_ids[0]]
        for n_i, (name, rs) in enumerate(runs.items()):
            label = f"Simulator: {name} (start: dot, release: x)"
            for kind, color in SIM_COLORS.items():
                picked = [(int(sid), r) for sid, r in rs.items() if sim_kind(r) == kind]
                if not picked:
                    continue
                segs, text, S, R, rtext = [], [], [], [], []
                for sid, r in picked:
                    log = sim_log(r.get("run", ""))
                    pose = np.asarray(by_id[sid]["pose"])
                    S.append(pose[:3]); sim_starts.append(pose[:3])
                    err = ("" if r.get("final_pos_error_m") is None else
                           f", ends {r['final_pos_error_m'] * 100:.1f} cm / {r['final_rot_error_deg']:.1f} deg from the goal")
                    tip = f"{name} #{sid}: {kind}{err}"
                    if log is None:
                        continue
                    segs.append(log["pose"][:, :3]); text += [tip] * len(log["pose"]) + [None]
                    if log["release_t"] is not None:
                        k = min(np.searchsorted(log["pose_t"], log["release_t"]), len(log["pose"]) - 1)
                        R.append(log["pose"][k, :3])
                        rtext.append(f"{name} #{sid}: gripper opened here, "
                                     f"{np.linalg.norm(log['pose'][k, :3] - goal[:3]) * 100:.1f} cm from the goal")
                    if "q" in log:
                        animations.append(sim_animation(drawing, anchor, log, f"{name} #{sid}: {kind}",
                                                        f"Simulator: {name}", tip + f" ({r.get('ended', '')})"))
                key = SIM_KEYS[n_i % 4]
                xs, ys, zs = joined(segs)
                add(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=3), opacity=0.7, text=text,
                                 hoverinfo="text"), key, label, visible=False)
                S = np.array(S)
                add(go.Scatter3d(x=r3(S[:, 0]), y=r3(S[:, 1]), z=r3(S[:, 2]), mode="markers",
                                 marker=dict(size=6, color=color, line=dict(color="black", width=1)),
                                 text=[f"{name} #{sid}: {kind}" for sid, _ in picked], hoverinfo="text"), key, label, visible=False)
                if R:
                    R = np.array(R)
                    add(go.Scatter3d(x=r3(R[:, 0]), y=r3(R[:, 1]), z=r3(R[:, 2]), mode="markers",
                                     marker=dict(size=5, color=color, symbol="x"), text=rtext, hoverinfo="text"),
                        key, label, visible=False)
        print(f"{len(animations)} trajectories to play (with the simulator runs)")

    # Figure and page --------------------------------------------------------------------------------------------
    fig = go.Figure(data=traces)
    pts = np.vstack([np.zeros(3), centre - half, centre + half, np.array([0.3, -0.35, 1.45])])
    if results is not None:
        pts = np.vstack([pts, S[:, :3]])
    if sim_starts:
        pts = np.vstack([pts, np.array(sim_starts)])
    lo, hi = pts.min(0) - 0.15, pts.max(0) + 0.15
    lo[2] = 0.0
    fig.update_layout(scene=dict(xaxis=dict(title="x (m)", range=[lo[0], hi[0]]), yaxis=dict(title="y (m)", range=[lo[1], hi[1]]),
                                 zaxis=dict(title="z (m)", range=[lo[2], hi[2]]), aspectmode="manual",
                                 aspectratio=dict(x=(hi - lo)[0], y=(hi - lo)[1], z=(hi - lo)[2]),
                                 camera=dict(eye=dict(x=1.3, y=-1.2, z=0.7))),
                      margin=dict(l=0, r=0, t=0, b=0), uirevision="keep")
    plot_html = fig.to_html(full_html=False, include_plotlyjs=True, div_id="plot", config={"responsive": True, "displaylogo": False})
    title = f"{dataset}" + (f" — {results_dir.name}" if results is not None else "") + (" — simulator runs" if sim_dir else "")
    data = {"groups": [{"label": k, **v} for k, v in groups.items()], "ids": {"arm": arm_id, "rod": rod_id, "hand": hand_id, "sel": sel_id},
            "anims": animations, "camera": {"eye": {"x": 1.3, "y": -1.2, "z": 0.7}}}
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(PAGE.replace("__TITLE__", title).replace("__PLOT__", plot_html).replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"Saved {out_html} ({out_html.stat().st_size / 1e6:.1f} MB)")
    return out_html


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
 body { margin: 0; font-family: system-ui, sans-serif; font-size: 13px; display: flex; height: 100vh; overflow: hidden; }
 #panel { width: 340px; padding: 10px 12px; overflow-y: auto; border-right: 1px solid #ddd; background: #fafafa; box-sizing: border-box; }
 #plotwrap { flex: 1; position: relative; }
 #plot { width: 100%; height: 100vh; }
 h3 { margin: 4px 0 6px; font-size: 14px; } h4 { margin: 12px 0 4px; font-size: 12px; text-transform: uppercase; color: #666; }
 label.g { display: flex; align-items: center; gap: 6px; padding: 2px 0; cursor: pointer; }
 kbd { background: #eee; border: 1px solid #bbb; border-radius: 3px; padding: 0 4px; font-size: 11px; min-width: 10px; text-align: center; }
 button { margin: 2px 2px 2px 0; padding: 3px 8px; cursor: pointer; }
 select { width: 100%; padding: 3px; } input[type=range] { width: 100%; }
 #info { margin-top: 6px; color: #333; } #status { margin-top: 4px; font-weight: 600; color: #c92a2a; min-height: 16px; }
 #time { font-variant-numeric: tabular-nums; }
 #help { display: none; position: absolute; top: 10px; right: 10px; background: white; border: 1px solid #aaa; padding: 10px 14px; z-index: 10; box-shadow: 0 2px 8px #0003; }
</style></head><body>
<div id="panel">
 <h3>__TITLE__</h3>
 <h4>Play a trajectory</h4>
 <select id="traj"></select>
 <div style="margin-top:6px"><button id="play">&#9654; Play</button><button id="prev">&#9664;</button><button id="next">&#9654;&#9654;</button>
  speed <button id="slower">&minus;</button><span id="speed">1x</span><button id="faster">+</button></div>
 <input type="range" id="slider" min="0" max="0" value="0"><div>t = <span id="time">0.00</span> s</div>
 <div id="status"></div><div id="info"></div>
 <h4>Show</h4><div id="groups"></div>
 <h4>Presets</h4>
 <button data-preset="overview">Overview <kbd>o</kbd></button><button data-preset="all">All <kbd>a</kbd></button><button data-preset="none">Only robot <kbd>h</kbd></button>
 <h4>Keys</h4>
 <div><kbd>space</kbd> play / pause &nbsp; <kbd>&larr;</kbd><kbd>&rarr;</kbd> step &nbsp; <kbd>&uarr;</kbd><kbd>&darr;</kbd> previous / next trajectory<br>
 <kbd>[</kbd><kbd>]</kbd> slower / faster &nbsp; <kbd>g</kbd> reset the view &nbsp; <kbd>?</kbd> this help</div>
</div>
<div id="plotwrap">__PLOT__<div id="help"></div></div>
<script>
const D = __DATA__;
const plot = document.getElementById('plot');
const groupsDiv = document.getElementById('groups');
// --- show / hide -------------------------------------------------------------------------------------------
function setGroup(g, on) {
  g.visible = on; g.box.checked = on;
  Plotly.restyle(plot, {visible: on}, g.ids);
}
D.groups.forEach(g => {
  const l = document.createElement('label'); l.className = 'g';
  l.innerHTML = `<input type=checkbox ${g.visible ? 'checked' : ''}><kbd>${g.key}</kbd><span>${g.label}</span>`;
  g.box = l.querySelector('input'); g.box.onchange = () => setGroup(g, g.box.checked);
  groupsDiv.appendChild(l);
});
const PRESETS = {
  overview: g => ['1','2','3','4','5','7','9'].includes(g.key),
  all: g => true,
  none: g => g.key === '1',
};
function preset(name) { D.groups.forEach(g => { const on = PRESETS[name](g); if (on !== g.visible) setGroup(g, on); }); }
document.querySelectorAll('[data-preset]').forEach(b => b.onclick = () => preset(b.dataset.preset));
// --- trajectories ------------------------------------------------------------------------------------------
const sel = document.getElementById('traj'), slider = document.getElementById('slider');
let cur = null, frame = 0, timer = null, speed = 1;
const byGroup = {};
D.anims.forEach((a, i) => { (byGroup[a.group] = byGroup[a.group] || []).push([i, a]); });
Object.entries(byGroup).forEach(([g, list]) => {
  const og = document.createElement('optgroup'); og.label = g;
  list.forEach(([i, a]) => { const o = document.createElement('option'); o.value = i; o.textContent = a.label; og.appendChild(o); });
  sel.appendChild(og);
});
function show(f) {
  frame = Math.max(0, Math.min(f, cur.frames.length - 1));
  const F = cur.frames[frame];
  Plotly.restyle(plot, {x: [F.arm[0], F.rod[0], [F.hand[0]]], y: [F.arm[1], F.rod[1], [F.hand[1]]], z: [F.arm[2], F.rod[2], [F.hand[2]]]},
                 [D.ids.arm, D.ids.rod, D.ids.hand]);
  Plotly.restyle(plot, {'marker.color': F.status ? '#e03131' : '#f2c200'}, [D.ids.hand]);
  slider.value = frame;
  document.getElementById('time').textContent = F.t.toFixed(2);
  document.getElementById('status').textContent = F.status;
}
function select(i) {
  stop(); cur = D.anims[i]; sel.value = i;
  slider.max = cur.frames.length - 1;
  document.getElementById('info').textContent = cur.info;
  Plotly.restyle(plot, {x: [cur.path[0]], y: [cur.path[1]], z: [cur.path[2]]}, [D.ids.sel]);
  show(0);
}
function stop() { if (timer) { clearInterval(timer); timer = null; } document.getElementById('play').innerHTML = '&#9654; Play'; }
function play() {
  if (timer) { stop(); return; }
  if (frame >= cur.frames.length - 1) show(0);
  document.getElementById('play').innerHTML = '&#10074;&#10074; Pause';
  timer = setInterval(() => { if (frame >= cur.frames.length - 1) stop(); else show(frame + 1); }, 90 / speed);
}
function setSpeed(s) { speed = Math.max(0.25, Math.min(8, s)); document.getElementById('speed').textContent = speed + 'x'; if (timer) { stop(); play(); } }
function step(di) { const o = [...sel.options].map(o => +o.value); const k = o.indexOf(+sel.value); select(o[Math.max(0, Math.min(o.length - 1, k + di))]); }
sel.onchange = () => select(+sel.value);
slider.oninput = () => { stop(); show(+slider.value); };
document.getElementById('play').onclick = play;
document.getElementById('prev').onclick = () => step(-1);
document.getElementById('next').onclick = () => step(1);
document.getElementById('slower').onclick = () => setSpeed(speed / 2);
document.getElementById('faster').onclick = () => setSpeed(speed * 2);
// --- keys --------------------------------------------------------------------------------------------------
const help = document.getElementById('help');
help.innerHTML = '<b>Keys</b><br>' + D.groups.map(g => `<kbd>${g.key}</kbd> ${g.label}`).join('<br>') +
  '<br><kbd>o</kbd> overview &nbsp;<kbd>a</kbd> all &nbsp;<kbd>h</kbd> only the robot<br><kbd>space</kbd> play / pause, <kbd>&larr;</kbd><kbd>&rarr;</kbd> step, ' +
  '<kbd>&uarr;</kbd><kbd>&darr;</kbd> trajectory, <kbd>[</kbd><kbd>]</kbd> speed, <kbd>g</kbd> reset the view, <kbd>?</kbd> close';
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'SELECT' && ev.key.startsWith('Arrow')) return;  // the list's own arrows
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key;
  const g = D.groups.find(g => g.key === k.toLowerCase());
  if (g) { setGroup(g, !g.visible); ev.preventDefault(); return; }
  if (k === 'o') preset('overview'); else if (k === 'a') preset('all'); else if (k === 'h') preset('none');
  else if (k === ' ') play(); else if (k === 'ArrowRight') { stop(); show(frame + 1); } else if (k === 'ArrowLeft') { stop(); show(frame - 1); }
  else if (k === 'ArrowUp') step(-1); else if (k === 'ArrowDown') step(1);
  else if (k === '[') setSpeed(speed / 2); else if (k === ']') setSpeed(speed * 2);
  else if (k === 'g') Plotly.relayout(plot, {'scene.camera': D.camera});
  else if (k === '?') help.style.display = help.style.display === 'block' ? 'none' : 'block';
  else return;
  ev.preventDefault();
});
select(0);
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=None, help="an eval_offline.py output folder (results.json, paths.npz)")
    parser.add_argument("--out", type=Path, default=None, help="HTML file (default: <results>/interactive.html or results/interactive.html)")
    parser.add_argument("--puma-samples", type=int, default=300, help="PUMA's sampled points drawn (its batch size: 300)")
    parser.add_argument("--sim", type=Path, default=None, help="an eval_sim.py output folder (runs.json): its runs, by outcome")
    args = parser.parse_args()
    results = args.results if args.results is None or args.results.is_absolute() else ROOT / args.results
    sim = args.sim if args.sim is None or args.sim.is_absolute() else ROOT / args.sim
    out = args.out or ((sim or results or ROOT / "results") / "interactive.html")
    build(out if out.is_absolute() else ROOT / out, results, args.puma_samples, sim_dir=sim)


if __name__ == "__main__":
    main()
