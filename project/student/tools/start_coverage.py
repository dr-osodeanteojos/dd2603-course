"""
Where are the start points of an evaluation with respect to the data the policy learned from?

An interactive page (plotly, opens in any browser). A panel on the left has collapsible menus, one per section, with a
checkbox per set (and one per section to show or hide all of it):
  - Scene: the table, the robot (rough), the container, the rod at the demo starts and at the goal, the axes
    (sizes and places read from the dataset's own scene file),
  - Training data: the training and validation demos' paths, the demo starts, the goal (mean of the training demos'
    last poses), the normalised box [-1, 1] (what the policy calls +-1), the course's noisy copies (corrective_noise)
    and random samples like PUMA's space_sample (where its triplet and boundary losses look),
  - Evaluation, per results file: its start points, one set per outcome (hover for the numbers).
Views: 3D positions on top; below, the positions from above, the side and the front; at the bottom the orientations,
as each pose's rotation from the goal (a vector: direction = rotation axis in the goal's frame, length = angle in
degrees; circles at 30, 60, 90 and 180 deg).

    python student/tools/start_coverage.py --checkpoint policies/puma_policy/checkpoints/best.pt \\
        --results policies/puma_policy/starts_evaluation_sweep.json policies/puma_policy/sim_starts_fixed_30cm_30deg_all_x1_seed0.json

Results files: starts_evaluation*.json (eval_starts.py: the starts are drawn again from its settings) and
sim_starts_*.json (eval_sim_starts.py: the starts are stored in it). Writes start_coverage.html in the run folder
and prints, per results file, the outcomes by distance from the data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rbylearn.learning.data import load_dataset
from rbylearn.learning.training import vision_steps_for
from rbylearn.preprocessing import Pipeline
from rbylearn.project import project_section

from eval_starts import mean_pose, perturb  # same folder

ROOT = Path(__file__).resolve().parents[2]
POSE = "left.ee.pose"


def angle_deg(q: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rotation angle (deg) between the unit quaternion q and each row of Q (sign-invariant)."""
    return np.rad2deg(2 * np.arccos(np.clip(np.abs(Q @ q), 0.0, 1.0)))


def box_edges(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The 12 edges of a box as one line (segments separated by NaN)."""
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(corners[a] != corners[b]) == 1]
    return np.concatenate([np.vstack([corners[a], corners[b], [np.nan] * 3]) for a, b in pairs])


def quat_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a unit quaternion [w, x, y, z]."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cylinder(centre, R, radius, half_length, n=24):
    """Vertices and triangles of a closed cylinder along R's z axis (for go.Mesh3d)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([radius * np.cos(a), radius * np.sin(a), np.zeros(n)])
    local = np.vstack([ring + [0, 0, -half_length], ring + [0, 0, half_length], [[0, 0, -half_length], [0, 0, half_length]]])
    v = local @ R.T + centre
    tri = [(i, (i + 1) % n, n + i) for i in range(n)] + [((i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    tri += [(2 * n, (i + 1) % n, i) for i in range(n)] + [(2 * n + 1, n + i, n + (i + 1) % n) for i in range(n)]
    return v, np.array(tri)


def box(centre, half):
    """Vertices and triangles of an axis-aligned box (for go.Mesh3d)."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + centre
    tri = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v, np.array(tri)


def meshes(parts, name, color, opacity=1.0, visible=True):
    """Several meshes as one legend entry."""
    import plotly.graph_objects as go
    vs, ts, k = [], [], 0
    for v, t in parts:
        vs.append(v); ts.append(t + k); k += len(v)
    v, t = np.vstack(vs), np.vstack(ts)
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=t[:, 0], j=t[:, 1], k=t[:, 2], color=color, opacity=opacity,
                     name=name, legendgroup=name, showlegend=True, visible=visible, flatshading=True, hoverinfo="name")


def paths(poses: list[np.ndarray]) -> np.ndarray:
    """Several paths as one line (separated by NaN)."""
    return np.concatenate([np.vstack([p[:, :3], [np.nan] * 3]) for p in poses])


def starts_of(results: dict, path: Path, episodes: list, split: dict) -> list[dict]:
    """The start points of a results file, with their outcome."""
    rows = []
    if "rollouts" in results and all("start_pose" in r for r in results["rollouts"]):  # eval_starts.py, with the starts stored
        for r in results["rollouts"]:
            kind = "validation" if r["demo"] in split["validation"] else "training"
            outcome = f"{kind} demo start" if r["kind"] == "demo" else ("settled" if r["settled"] else "ran away")
            rows.append({"demo": r["demo"], "start": r["start"], "pose": np.asarray(r["start_pose"]), "outcome": outcome, "kind": kind,
                         "info": f"final error {r.get('final_pos_error_m', np.nan) * 100:.1f} cm / {r.get('final_rot_error_deg', np.nan):.0f} deg"
                                 + (", rod inside" if r.get("rod_inside") else ", rod NOT inside")})
    elif "rollouts" in results:  # eval_starts.py (older results): draw the starts again, exactly as it did
        s = results["settings"]
        rng = np.random.default_rng(s["seed"])
        by_key = {(r["demo"], r["start"]): r for r in results["rollouts"]}
        for d in results["demos"]:
            start = episodes[d][POSE][0]
            poses = [start] + [perturb(start, rng, s["pos_std"], s["rot_std_deg"], s.get("fixed", False)) for _ in range(s["copies"])]
            for k, pose in enumerate(poses):
                r = by_key[(d, k)]
                kind = "validation" if d in split["validation"] else "training"
                outcome = f"{kind} demo start" if k == 0 else ("settled" if r["settled"] else "ran away")
                rows.append({"demo": d, "start": k, "pose": pose, "outcome": outcome, "kind": kind,
                             "info": f"final error {r.get('final_pos_error_m', np.nan) * 100:.1f} cm / {r.get('final_rot_error_deg', np.nan):.0f} deg"})
    else:  # eval_sim_starts.py: the starts are in the file
        for r in results["runs"]:
            status = r["status"]
            if status == "ran":
                outcome = "inside" if r["rod_inside"] else "outside"
                info = f"{r['distance_to_demo_end_m'] * 100:.1f} cm from the demo's end, depth {r['insertion_depth_m'] * 100:.1f} cm"
            else:
                outcome, info = status, r.get("last_step", "")
            kind = "validation" if r["demo"] in split["validation"] else "training"
            if r["kind"] == "demo":
                outcome = f"{kind} demo start, {outcome}"
            rows.append({"demo": r["demo"], "start": r["start"], "pose": np.asarray(r["start_pose"]), "outcome": outcome,
                         "kind": kind, "info": info})
    return rows


def scene_geometry(scene_file: Path) -> dict:
    """The table and the rod/container sizes and the rod's place in the hand, from the dataset's scene (MuJoCo XML)."""
    import re
    import xml.etree.ElementTree as ET
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", scene_file.read_text(), flags=re.S))  # its comments hold "--", which XML forbids
    floats = lambda s: np.array([float(v) for v in s.split()])
    table = root.find(".//geom[@name='table_top']")
    rod_body = next(b for b in root.iter("body") if b.get("name", "").startswith("rod@"))
    rod = root.find(".//geom[@name='rod']")
    container = root.find(".//geom[@name='container']")
    return {"table_centre": floats(table.get("pos")), "table_half": floats(table.get("size")),
            "rod_in_hand": floats(rod_body.get("pos")), "rod_rot_in_hand": quat_matrix(floats(rod_body.get("quat"))),
            "rod_radius": floats(rod.get("size"))[0], "rod_half": floats(rod.get("size"))[1],
            "container_radius": floats(container.get("size"))[0], "container_half": floats(container.get("size"))[1]}


def rotvec_deg(Q: np.ndarray, q_goal: np.ndarray) -> np.ndarray:
    """Each orientation's rotation from the goal, as a vector in the goal's frame: direction = axis, length = angle (deg)."""
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    w0, v0 = q_goal[0], -q_goal[1:] / np.linalg.norm(q_goal)  # conjugate of the goal
    w, v = Q[:, 0], Q[:, 1:]
    rw = w0 * w - v @ v0
    rv = w0 * v + w[:, None] * v0 + np.cross(np.broadcast_to(v0, v.shape), v)
    rv = rv * np.where(rw < 0, -1.0, 1.0)[:, None]
    rw = np.abs(rw)
    n = np.linalg.norm(rv, axis=1)
    angle = 2 * np.arctan2(n, rw)
    return np.degrees(rv * (angle / np.maximum(n, 1e-12))[:, None])


def with_gaps(arrays: list[np.ndarray]) -> np.ndarray:
    """Several polylines as one (separated by NaN rows)."""
    return np.concatenate([np.vstack([a, [np.nan] * a.shape[1]]) for a in arrays])


OUTCOMES = {  # outcome -> (label, colour, explanation)
    "settled": ("Offline: settled", "seagreen", "the offline rollout stopped moving (under 1 mm per step during its last second)"),
    "ran away": ("Offline: ran away", "crimson", "the offline rollout left the robot's workspace box and kept going"),
    "inside": ("Sim: rod inside", "seagreen", "the rod's tip ended inside the container (the course's success test)"),
    "outside": ("Sim: rod not inside", "crimson", "the run finished but the rod's tip is not inside the container"),
    "start unreachable": ("Sim: start unreachable", "darkorange", "the robot could not move its hand to this start pose, so the policy never ran"),
    "start outside the workspace": ("Sim: start outside the workspace", "goldenrod", "the start lies outside the safety box, so it was skipped"),
    "safety stop": ("Sim: safety stop", "purple", "the safety layer stopped the run (a command too large or a joint too fast)"),
    "timeout": ("Sim: timeout", "grey", "the run did not finish in time"),
}


def main():
    settings = project_section("evaluate")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=settings.get("checkpoint"))
    parser.add_argument("--results", type=Path, nargs="*", default=[], help="starts_evaluation*.json and sim_starts_*.json files")
    parser.add_argument("--random", type=int, default=1500, help="random samples shown (like PUMA's space_sample)")
    parser.add_argument("--out", type=Path, default=None, help="the page (default: start_coverage.html in the run folder)")
    args = parser.parse_args()

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    checkpoint = Path(args.checkpoint)
    saved = torch.load(checkpoint, weights_only=False)
    run_folder = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    config = saved["config"]
    split = json.loads((run_folder / "split.json").read_text())
    dataset = ROOT / config["dataset"]
    episodes = load_dataset(dataset)
    container = load_dataset(dataset, features=["container.pose"])[0]["container.pose"][0]
    scene = scene_geometry(ROOT / json.loads((dataset / "dataset_config.json").read_text())["scene"])

    # The course's preprocessing (as in training) for the noisy copies; its fitted min-max gives the box
    steps = vision_steps_for(config["preprocessing"]["steps"], config["policy"]["input_features"])
    pipeline = Pipeline.from_config(steps)
    processed = pipeline.process_dataset([episodes[i] for i in split["training"]], fit=True)
    norm = next(s for s in pipeline.steps if getattr(s, "method", None) == "minmax" and POSE in s.scale)
    offset, scale = norm.offset[POSE][:3], norm.scale[POSE][:3]
    noisy = []
    for e in processed:  # the rows after each demo: corrective_noise's copies
        jumps = np.flatnonzero(np.diff(e[POSE + ".timestamps"]) < 0)
        if len(jumps):
            x = e[POSE][jumps[0] + 1:]
            noisy.append(np.column_stack([x[:, :3] * scale + offset, x[:, 3:7]]))
    noisy = np.concatenate(noisy) if noisy else np.zeros((0, 7))

    train = [episodes[i][POSE] for i in split["training"]]
    val = [episodes[i][POSE] for i in split["validation"]]
    train_poses = np.concatenate(train)
    train_q = train_poses[:, 3:7] / np.linalg.norm(train_poses[:, 3:7], axis=1, keepdims=True)
    demo_starts = np.array([p[0] for p in train])
    goal = mean_pose(np.array([p[-1] for p in train]))
    qg = goal[3:7] / np.linalg.norm(goal[3:7])
    low, high = offset - scale, offset + scale
    rng = np.random.default_rng(0)
    random_x = rng.uniform(-1, 1, (args.random, 7))  # as PUMA's space_sample: 7 numbers in [-1, 1], quaternion normalised
    random_p = random_x[:, :3] * scale + offset
    random_q = random_x[:, 3:7] / np.linalg.norm(random_x[:, 3:7], axis=1, keepdims=True)

    # Layout: the 3D scene on top; below, the positions seen from three sides and the orientations (rotation from the goal)
    views = [(0, 1, "x (m)", "y (m)", "Positions from above (x-y)"), (0, 2, "x (m)", "z (m)", "Positions from the side (x-z)"),
             (1, 2, "y (m)", "z (m)", "Positions from the front (y-z)")]
    rviews = [(0, 1, "rotation about the goal's x (deg)", "about y (deg)", "Orientation: rotation from the goal, x-y"),
              (0, 2, "rotation about the goal's x (deg)", "about z (deg)", "Orientation: rotation from the goal, x-z"),
              (1, 2, "rotation about the goal's y (deg)", "about z (deg)", "Orientation: rotation from the goal, y-z")]
    fig = make_subplots(rows=3, cols=3, row_heights=[0.5, 0.25, 0.25], vertical_spacing=0.06, horizontal_spacing=0.07,
                        specs=[[{"type": "scene", "colspan": 3}, None, None], [{"type": "xy"}] * 3, [{"type": "xy"}] * 3],
                        subplot_titles=["3D: positions (m, robot base frame)"] + [v[4] for v in views] + [v[4] for v in rviews])
    sets = {}  # section -> list of (label, colour, [trace indices], visible, explanation)

    def add(section, label, color, traces, visible=True, explanation=""):
        """Add one set (one checkbox): traces = [(trace, row, col)]."""
        idx = []
        for trace, row, col in traces:
            trace.visible = visible
            trace.showlegend = False
            fig.add_trace(trace, row, col)
            idx.append(len(fig.data) - 1)
        sets.setdefault(section, []).append((label, color, idx, visible, explanation))

    def everywhere(p, q, mode, color, size=3, width=2, text=None, symbol="circle", dash=None, three_d=True, r=None):
        """One set's traces: 3D, the three position views and (if q is given) the three orientation views."""
        out = []
        kw2 = dict(mode=mode, text=text, hoverinfo="text" if text is not None else "skip")
        line2 = dict(color=color, width=width, dash=dash)
        marker2 = dict(color=color, size=size + 3, symbol=symbol)
        if three_d:
            out.append((go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], line=dict(color=color, width=width + 1, dash=dash),
                                     marker=dict(color=color, size=size, symbol=symbol.replace("diamond", "diamond")), **kw2), 1, 1))
        for c, (a, b, *_ ) in enumerate(views):
            out.append((go.Scatter(x=p[:, a], y=p[:, b], line=line2, marker=marker2, **kw2), 2, c + 1))
        if r is None and q is not None:
            r = rotvec_deg(q, qg)
        if r is not None:
            for c, (a, b, *_ ) in enumerate(rviews):
                out.append((go.Scatter(x=r[:, a], y=r[:, b], line=line2, marker=marker2, **kw2), 3, c + 1))
        return out

    def path_traces(polys, color, width):
        P = with_gaps([x[:, :3] for x in polys])
        R = with_gaps([rotvec_deg(x[:, 3:7], qg) for x in polys])
        return everywhere(P, None, "lines", color, width=width, r=R)

    # --- Scene
    R_goal = quat_matrix(goal[3:7])
    rod_at = lambda pose: cylinder(pose[:3] + quat_matrix(pose[3:7]) @ scene["rod_in_hand"],
                                   quat_matrix(pose[3:7]) @ scene["rod_rot_in_hand"], scene["rod_radius"], scene["rod_half"])
    mesh = lambda parts, color, opacity: meshes(parts, "", color, opacity)
    tc, th = scene["table_centre"], scene["table_half"]
    rect = lambda a, b: np.array([[tc[a] - th[a], tc[b] - th[b]], [tc[a] + th[a], tc[b] - th[b]], [tc[a] + th[a], tc[b] + th[b]],
                                  [tc[a] - th[a], tc[b] + th[b]], [tc[a] - th[a], tc[b] - th[b]]])
    add("Scene", "Table", "rgb(60,60,65)", [(mesh([box(tc, th)], "rgb(60,60,65)", 0.5), 1, 1)] +
        [(go.Scatter(x=rect(a, b)[:, 0], y=rect(a, b)[:, 1], mode="lines", fill="toself", fillcolor="rgba(60,60,65,0.15)",
                     line=dict(color="rgb(60,60,65)"), hoverinfo="skip"), 2, c + 1) for c, (a, b, *_ ) in enumerate(views)],
        explanation="the table of this dataset's scene (its top at z = %.2f m)" % (tc[2] + th[2]))
    add("Scene", "Robot (rough)", "rgb(170,170,180)", [(mesh([cylinder(np.array([0, 0, 0.6]), np.eye(3), 0.12, 0.6)], "rgb(170,170,180)", 0.4), 1, 1)],
        explanation="a grey column at the base frame's origin: the datasets hold no arm geometry")
    add("Scene", "Container", "rgb(40,100,210)",
        [(mesh([cylinder(container[:3], quat_matrix(container[3:7]), scene["container_radius"], scene["container_half"])], "rgb(40,100,210)", 0.7), 1, 1)] +
        everywhere(container[None, :3], None, "markers", "rgb(40,100,210)", size=6, three_d=False),
        explanation="at its recorded pose (the same in every demo): %.1f cm wide, %.0f cm long" % (200 * scene["container_radius"], 200 * scene["container_half"]))
    add("Scene", "Rod at the training demo starts", "rgb(215,50,25)", [(mesh([rod_at(p) for p in demo_starts], "rgb(215,50,25)", 0.9), 1, 1)],
        explanation="where the hand holds it (%.1f cm wide, %.0f cm long)" % (200 * scene["rod_radius"], 200 * scene["rod_half"]))
    add("Scene", "Rod at the goal", "rgb(255,140,0)", [(mesh([rod_at(goal)], "rgb(255,140,0)", 0.9), 1, 1)],
        explanation="the rod when the hand is at the goal: its tip is inside the container's opening")
    ax = np.array([[0, 0, 0], [0.3, 0, 0], [np.nan] * 3, [0, 0, 0], [0, 0.3, 0], [np.nan] * 3, [0, 0, 0], [0, 0, 0.3]])
    add("Scene", "Base frame axes", "black", [(go.Scatter3d(x=ax[:, 0], y=ax[:, 1], z=ax[:, 2], mode="lines+text", line=dict(color="black", width=5),
                                                             text=["", "x", "", "", "y", "", "", "z"], hoverinfo="skip"), 1, 1)],
        explanation="x forward (towards the table), y to the robot's left, z up")

    # --- Training data
    add("Training data", "Training demos (paths)", "rgb(90,90,90)", path_traces(train, "rgba(90,90,90,0.8)", 2),
        explanation="the %d demos the policy learned from" % len(train))
    add("Training data", "Validation demos (paths)", "rgb(30,120,200)", path_traces(val, "rgba(30,120,200,0.9)", 3),
        explanation="the %d held-out demos (%s)" % (len(val), ", ".join(map(str, split["validation"]))))
    add("Training data", "Training demo starts", "black", everywhere(demo_starts[:, :3], demo_starts[:, 3:7], "markers", "black", size=4),
        explanation="where the training demos begin")
    add("Training data", "Goal", "gold", everywhere(goal[None, :3], goal[None, 3:7], "markers", "gold", size=7, symbol="diamond"),
        explanation="the hand's goal: the mean of the training demos' last poses (not where the rod is)")
    rings = [np.column_stack([a * np.cos(np.linspace(0, 2 * np.pi, 73)), a * np.sin(np.linspace(0, 2 * np.pi, 73))]) for a in (30, 60, 90, 180)]
    ring = with_gaps(rings)
    add("Training data", "Normalised box [-1, 1] / angle circles", "rgb(200,120,0)",
        [(go.Scatter3d(x=box_edges(low, high)[:, 0], y=box_edges(low, high)[:, 1], z=box_edges(low, high)[:, 2], mode="lines",
                       line=dict(color="rgb(200,120,0)", width=3, dash="dash"), hoverinfo="skip"), 1, 1)] +
        [(go.Scatter(x=[low[a], high[a], high[a], low[a], low[a]], y=[low[b], low[b], high[b], high[b], low[b]], mode="lines",
                     line=dict(color="rgb(200,120,0)", dash="dash"), hoverinfo="skip"), 2, c + 1) for c, (a, b, *_ ) in enumerate(views)] +
        [(go.Scatter(x=ring[:, 0], y=ring[:, 1], mode="lines", line=dict(color="rgba(200,120,0,0.6)", dash="dot"), hoverinfo="skip"), 3, c + 1)
         for c in range(3)],
        explanation="positions: the training data's min-max range (what the policy calls +-1). Orientations: circles at 30, 60, 90 and 180 deg from the goal")
    add("Training data", "Noisy copies (course's corrective noise)", "rgb(120,120,120)",
        everywhere(noisy[:, :3], noisy[:, 3:7], "markers", "rgba(120,120,120,0.35)", size=1.5), visible=False,
        explanation="the course's training-only copies of the demo poses, about 1 cm and 3 deg off (PUMA's loss does not use them)")
    add("Training data", "Random samples (PUMA's triplet and boundary losses)", "rgb(160,60,200)",
        everywhere(random_p, random_q, "markers", "rgba(160,60,200,0.35)", size=1.5), visible=False,
        explanation="like PUMA's space_sample: positions uniform in the box, orientations any rotation")

    # --- Evaluation
    for f, path in enumerate(args.results):
        results = json.loads(Path(path).read_text())
        rows = starts_of(results, Path(path), episodes, split)
        for r in rows:
            p, q = r["pose"][:3], r["pose"][3:7] / np.linalg.norm(r["pose"][3:7])
            r["pos_cm"] = float(np.min(np.linalg.norm(train_poses[:, :3] - p, axis=1)) * 100)
            r["rot_deg"] = float(np.min(angle_deg(q, train_q)))
            r["goal_deg"] = float(angle_deg(q, qg[None])[0])
            r["box"] = float(np.max(np.abs((p - offset) / scale)))
        name = Path(path).stem
        section = f"Evaluation: {name}"
        print(f"\n{name}: {len(rows)} starts")
        for outcome in sorted({r["outcome"] for r in rows}):
            sel = [r for r in rows if r["outcome"] == outcome]
            P = np.array([r["pose"] for r in sel])
            text = [f"{'demo start' if 'demo start' in r['outcome'] else 'perturbed start'} of {r['kind']} demo {r['demo']} "
                    f"(copy {r['start']}): {r['outcome']}<br>{r['info']}<br>"
                    f"to the nearest training pose: {r['pos_cm']:.1f} cm, nearest orientation {r['rot_deg']:.0f} deg<br>"
                    f"rotation to the goal {r['goal_deg']:.0f} deg; {'inside' if r['box'] <= 1 else 'OUTSIDE'} the box (max |x| = {r['box']:.2f})" for r in sel]
            base = outcome.split(", ")[-1]
            if "demo start" in outcome:
                label = ("Validation" if outcome.startswith("validation") else "Training") + " demo starts" + \
                        (f" ({OUTCOMES[base][0].split(': ')[1]})" if base in OUTCOMES else "")
                color = "rgb(30,120,200)" if outcome.startswith("validation") else "black"
                explanation = "the demo's own start, unchanged" + (f": {OUTCOMES[base][2]}" if base in OUTCOMES else "")
                symbol = "square"
            else:
                label, color, explanation = OUTCOMES.get(base, (base, "steelblue", ""))
                symbol = "circle"
            add(section, f"{label} ({len(sel)})", color, everywhere(P[:, :3], P[:, 3:7], "markers", color, size=3, text=text, symbol=symbol),
                explanation=explanation)
            print(f"  {outcome:36s} {len(sel):4d}: nearest training pose median {np.median([r['pos_cm'] for r in sel]):5.1f} cm, "
                  f"nearest orientation median {np.median([r['rot_deg'] for r in sel]):4.0f} deg, outside the box {sum(r['box'] > 1 for r in sel)}")
        for a, b in [(0, 5), (5, 15), (15, np.inf)]:
            sel = [r for r in rows if a <= r["pos_cm"] < b and "demo start" not in r["outcome"]]
            if sel:
                print(f"  {a:g}-{b:g} cm from the data: { {o: sum(r['outcome'] == o for r in sel) for o in sorted({r['outcome'] for r in sel})} }")

    for c, (a, b, xl, yl, _) in enumerate(views):
        fig.update_xaxes(title_text=xl, row=2, col=c + 1)
        fig.update_yaxes(title_text=yl, row=2, col=c + 1, scaleanchor=f"x{c + 1}", scaleratio=1)
    for c, (a, b, xl, yl, _) in enumerate(rviews):
        fig.update_xaxes(title_text=xl, row=3, col=c + 1, range=[-190, 190])
        fig.update_yaxes(title_text=yl, row=3, col=c + 1, range=[-190, 190], scaleanchor=f"x{c + 4}", scaleratio=1)
    fig.update_layout(height=1900, margin=dict(l=40, r=20, t=40, b=40), showlegend=False,
                      scene=dict(aspectmode="data", xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)"))
    out = args.out or run_folder / "start_coverage.html"
    out.write_text(page(fig, sets, run_folder.name))
    print(f"\nSaved {out} (open it in a browser)")


def page(fig, sets: dict, title: str) -> str:
    """The plot with a panel of collapsible menus: one checkbox per set, one per section to switch all of it."""
    import html
    plot = fig.to_html(full_html=False, include_plotlyjs=True, div_id="plot", config={"responsive": True})
    menus = []
    for s, (section, items) in enumerate(sets.items()):
        rows = "".join(
            f'<label title="{html.escape(expl)}"><input type="checkbox" data-traces="{",".join(map(str, idx))}" data-section="{s}"'
            f'{" checked" if vis else ""}><span class="swatch" style="background:{color}"></span>{html.escape(label)}</label>'
            f'<div class="expl">{html.escape(expl)}</div>' for label, color, idx, vis, expl in items)
        menus.append(f'<details{" open" if section != "Scene" else ""}><summary><input type="checkbox" class="all" data-section="{s}">'
                     f'{html.escape(section)}</summary>{rows}</details>')
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Start coverage: {html.escape(title)}</title>
<style>
 body {{ font-family: sans-serif; margin: 0; display: flex; }}
 #panel {{ width: 330px; flex: none; height: 100vh; overflow-y: auto; position: sticky; top: 0; padding: 10px;
          box-sizing: border-box; border-right: 1px solid #ddd; font-size: 13px; background: #fafafa; }}
 #main {{ flex: 1; min-width: 0; }}
 details {{ margin-bottom: 10px; }} summary {{ font-weight: bold; cursor: pointer; padding: 4px 0; }}
 label {{ display: flex; align-items: center; gap: 6px; margin: 6px 0 0 14px; cursor: pointer; }}
 .expl {{ margin: 1px 0 0 40px; color: #666; font-size: 11px; }}
 .swatch {{ width: 12px; height: 12px; border-radius: 2px; flex: none; border: 1px solid #999; }}
 h2 {{ font-size: 15px; margin: 4px 0 10px; }}
</style></head><body>
<div id="panel"><h2>Start coverage: {html.escape(title)}</h2>
<p style="color:#555">Click a section to fold it; tick a box to show a set in every view. Hover over a start for its numbers.</p>
{''.join(menus)}</div>
<div id="main">{plot}</div>
<script>
 const boxes = [...document.querySelectorAll('input[data-traces]')];
 function apply(box) {{
   const idx = box.dataset.traces.split(',').filter(s => s).map(Number);
   if (idx.length) Plotly.restyle('plot', {{visible: box.checked}}, idx);
 }}
 function syncAll(s) {{
   const mine = boxes.filter(b => b.dataset.section === s);
   const all = document.querySelector('input.all[data-section="' + s + '"]');
   all.checked = mine.every(b => b.checked); all.indeterminate = !all.checked && mine.some(b => b.checked);
 }}
 boxes.forEach(b => b.addEventListener('change', () => {{ apply(b); syncAll(b.dataset.section); }}));
 document.querySelectorAll('input.all').forEach(a => {{
   a.addEventListener('click', e => e.stopPropagation());
   a.addEventListener('change', () => {{
     boxes.filter(b => b.dataset.section === a.dataset.section).forEach(b => {{ b.checked = a.checked; apply(b); }});
   }});
   syncAll(a.dataset.section);
 }});
</script></body></html>"""


if __name__ == "__main__":
    main()
