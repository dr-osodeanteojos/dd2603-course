"""The 1000 evaluation starts drawn on the simulator's own picture of the robot, seen from the viewer's camera: the robot
holds the rod at the goal (PUMA's sim run, just before the release), each start is a dot coloured by its distance from
its demo's start, the goal is a star, and a small table gives the grid. Light: one 640 x 480 render, no depth image.

    python student/tools/plot_eval_starts.py   -> results/starts/eval_starts_sim_{lily,viridis}.png
"""
import json

import h5py
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import eval_common as ec
from make_video import DEFAULT_MODEL, SCENE
from rbylearn.sim.launcher import make_simulation, step

OUT = ec.ROOT / "results" / "starts" / "eval_starts_sim_{}.png"
RUN = ec.ROOT / "logs" / "PolicyController" / "run_1120"  # PUMA from start 750: the robot pose just before it releases
BENT = ec.ROOT / "datasets" / "insertion_fixed_container_pose_bent"
W, H = 640, 480  # the video tool's size
CAMERA = ((0.25, 0.15, 0.95), 2.5, 150, -15)  # look-at (m), distance (m), azimuth, elevation (deg): the viewer's angles
PALETTES = {"lily": ["#ddd3fb", "#b8a3f1", "#9073e4", "#6a4ce2", "#3f2a94"],  # one hue, light (near) to dark (far)
            "viridis": ["#fde725", "#5ec962", "#21918c", "#3b528b", "#440154"]}  # bright (near) to dark (far)
TRAIN, VALID = "#257de0", "#f47230"  # as in the dataset figure
GOAL = "#ec4647"


def load(f):
    with h5py.File(RUN / f / "data.h5") as h:
        return np.asarray(h["timestamps"], float), np.asarray(h["data"], float)


def render():
    """The scene's picture with the robot at the logged pose just before the release, and the vertical field of view."""
    sim, rm, _, _, gripper = make_simulation(DEFAULT_MODEL, str(ec.ROOT / SCENE))
    tg, g = load("left.commands.gripper")
    t_release = tg[np.argmax(g[:, 0] != g[0, 0]) - 1]
    q = sim.q()
    for f, idx in (("torso", rm.torso_idx), ("right.arm", rm.right_arm_idx), ("left.arm", rm.left_arm_idx)):
        t, x = load(f"{f}.joints.position")
        q[list(idx)] = x[np.searchsorted(t, t_release).clip(0, len(t) - 1)]
    sim.data.qpos[sim.qpos_adr] = q
    sim.set_joint_targets(q)
    gripper.grasp_in_hand()  # the rod in the left hand, the container in the right
    for _ in range(20):
        sim.data.qpos[sim.qpos_adr] = q
        sim.data.qvel[sim.qpos_adr] = 0.0
        step(sim, gripper)
    r = mujoco.Renderer(sim.model, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = CAMERA
    r.update_scene(sim.data, cam)
    img = r.render().copy()
    r.close()
    return img, float(sim.model.vis.global_.fovy)


def project(P, fovy):
    """World points (N, 3) -> pixels (u, v), with MuJoCo's free camera: it sits at look-at - distance * forward."""
    lookat, dist, az, el = np.array(CAMERA[0]), CAMERA[1], np.radians(CAMERA[2]), np.radians(CAMERA[3])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = P - (lookat - dist * fwd)
    z = d @ fwd
    f = (H / 2) / np.tan(np.radians(fovy) / 2)  # focal length in pixels
    return W / 2 + f * (d @ right) / z, H / 2 - f * (d @ up) / z


starts = ec.load_starts()
edges = starts["grid"]["distance_cm"]
P = np.array([s["pose"][:3] for s in starts["starts"]])
b = np.digitize([s["distance_m"] * 100 for s in starts["starts"]], edges[1:-1])
split = json.loads((BENT / "split.json").read_text())
goal = np.mean([np.asarray(h5py.File(BENT / f"demo_{k}" / ec.FEATURE / "data.h5")["data"][-1], float)[:3]
                for k in split["training"]], axis=0)

demo_starts = {k: np.asarray(h5py.File(BENT / f"demo_{k}" / ec.FEATURE / "data.h5")["data"][0], float)[:3]
               for k in split["training"] + split["validation"]}

img, fovy = render()
u, v = project(P, fovy)
inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
gu, gv = project(goal[None], fovy)

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"], "font.size": 16})
for name, bins in PALETTES.items():
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(img, interpolation="lanczos")
    for i, c in reversed(list(enumerate(bins))):  # far first, so the near starts are on top
        m = b == i
        ax.scatter(u[m], v[m], s=16, color=c, edgecolor="#3a3a3a", lw=0.25, alpha=0.9)
    for group, color in ((split["training"], TRAIN), (split["validation"], VALID)):  # the demos' starts
        du, dv = project(np.array([demo_starts[k] for k in group]), fovy)
        ax.scatter(du, dv, s=34, marker="D", color=color, edgecolor="white", lw=0.8, zorder=4)
    ax.scatter(gu, gv, s=260, marker="*", color=GOAL, edgecolor="white", lw=1.2, zorder=5)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=9, color=c, markeredgecolor="#3a3a3a", markeredgewidth=0.4,
                          label=f"{edges[i]}$-${edges[i + 1]} cm") for i, c in enumerate(bins)]
    handles += [plt.Line2D([], [], ls="", marker="D", ms=7, color=TRAIN, markeredgecolor="white", label="training demo start"),
                plt.Line2D([], [], ls="", marker="D", ms=7, color=VALID, markeredgecolor="white", label="validation demo start"),
                plt.Line2D([], [], ls="", marker="*", ms=14, color=GOAL, markeredgecolor="white", label="goal")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.995), frameon=True, framealpha=0.85,
              edgecolor="none", fontsize=12, labelspacing=0.4, handletextpad=0.3, borderpad=0.5,
              title="starts: distance\nfrom a demo start", title_fontsize=12)
    table = ("1000 starts: 5 distance $\\times$ 4 rotation bins, 50 per cell\n"
             "distance: 0, 10, 20, 40, 60, 100 cm;  rotation: 0, 30, 60, 120, 180$^\\circ$\n"
             "simulator: 108 of them, 12 per cell of a coarse 3 $\\times$ 3 grid")
    ax.text(0.99, 0.015, table, transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color="#4a4a4a",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor="none"))
    fig.savefig(str(OUT).format(name), dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved", str(OUT).format(name))
print(f"{(~inside).sum()} of {len(P)} starts outside the picture")
