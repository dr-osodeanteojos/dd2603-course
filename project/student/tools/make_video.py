"""A 2x2 video of the four policies in the simulator: demo 2, then demo 11, each part lasting until all four runs ended.
Each clip is rendered off-screen from a run's log (logs/PolicyController/run_*): the logged joint motion and gripper
commands are replayed in the course's simulation (same robot, scene and grippers), so the rod's fall is simulated again.

    1. the runs (the simulator running), for each policy P and demo D in 2, 11:
       python scripts/run_policy.py --checkpoint P --demo D --duration 25 --no-wait --no-panel
    2. python student/tools/make_video.py   -> results/video/policies_demo2_demo11.mp4 (the latest run of each pair)
"""
import argparse
import json
import subprocess
from pathlib import Path

import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import eval_common as ec
from rbylearn.sim.launcher import STEPS_PER_CONTROL, make_simulation, step
from rbylearn.sim.models import DEFAULT_MODEL

POLICIES = {"Baseline": "policies/policy_baseline_bent/checkpoints/best.pt",
            "PUMA": "policies/policy_puma_bent/checkpoints/best.pt",
            "PUMA tuned": "policies/sweep_sph_tuned/checkpoints/best.pt",
            "sNMODE": "policies/policy_snmode_bent_a1/checkpoints/epoch_1000.pt"}
DEMOS = (2, 11)
W, H, FPS, HOLD_S = 640, 480, 20, 1.5
SCENE = "scenes/insertion_fixed_container_pose.xml"
OUT = ec.ROOT / "results" / "video" / "policies_demo2_demo11.mp4"
CAMERA = ((0.4, 0.1, 1.0), 1.2, 210, -30)  # look-at point (m), distance (m), azimuth, elevation (deg)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"


def latest_run(checkpoint: str, demo: int) -> Path | None:
    """The newest log of this policy started from this demo."""
    runs = []
    for meta in (ec.ROOT / "logs" / "PolicyController").glob("run_*/meta.json"):
        m = json.loads(meta.read_text())
        if str(m.get("policy", "")).endswith(checkpoint) and m.get("demo") == demo:
            runs.append((m["t_start"], meta.parent))
    return max(runs)[1] if runs else None


def load(run: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(run / name / "data.h5") as f:
        return np.asarray(f["timestamps"], float), np.asarray(f["data"], float)


def render_run(run: Path) -> list[np.ndarray]:
    """The run replayed: the robot's joints follow the log, the grippers its commands; one frame per logged step."""
    sim, robot_model, _, _, gripper = make_simulation(DEFAULT_MODEL, str(ec.ROOT / SCENE))
    t, q_left = load(run, "left.arm.joints.position")
    q = {"left_arm": q_left, "right_arm": load(run, "right.arm.joints.position")[1],
         "torso": load(run, "torso.joints.position")[1]}
    idx = {"torso": robot_model.torso_idx, "right_arm": robot_model.right_arm_idx, "left_arm": robot_model.left_arm_idx}
    tg, g = load(run, "left.commands.gripper")

    def put(k: int) -> None:
        q_all = sim.q()
        for chain, i in idx.items():
            q_all[list(i)] = q[chain][k]
        sim.data.qpos[sim.qpos_adr] = q_all
        sim.set_joint_targets(q_all)

    put(0)
    gripper.grasp_in_hand()  # the rod in the left hand, the container in the right, as run_policy starts
    renderer = mujoco.Renderer(sim.model, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = CAMERA
    control_dt = STEPS_PER_CONTROL * sim.model.opt.timestep
    n_control = int(round(1 / FPS / control_dt))  # one logged step = one 20 Hz control step (the timestamps are in us)
    frames, last = [], None
    for k in range(len(t)):
        command = float(g[min(np.searchsorted(tg, t[k]), len(g) - 1), 0])
        if command != last:
            gripper.set("left", command)
            last = command
        for _ in range(n_control):
            put(k)
            sim.data.qvel[sim.qpos_adr] = 0.0
            step(sim, gripper)
        renderer.update_scene(sim.data, cam)
        frames.append(renderer.render().copy())
    for _ in range(int(2.0 * FPS)):  # 2 s after the end: the released rod falls
        for _ in range(n_control):
            put(len(t) - 1)
            step(sim, gripper)
        renderer.update_scene(sim.data, cam)
        frames.append(renderer.render().copy())
    renderer.close()
    return frames


def label(frame: np.ndarray, text: str, font) -> np.ndarray:
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, W, 44), fill=(255, 255, 255))
    d.text((W // 2, 22), text, fill=(25, 25, 25), font=font, anchor="mm")
    return np.asarray(img)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--demos", type=int, nargs="+", default=DEMOS, help="the demos (or eval_starts starts) to show, in order")
    parser.add_argument("--title", default="Validation demo", help="the banner, followed by the number")
    args = parser.parse_args()
    font, big = ImageFont.truetype(FONT, 28), ImageFont.truetype(FONT, 32)
    out_frames = []
    for demo in args.demos:
        clips = {}
        for name, ckpt in POLICIES.items():
            run = latest_run(ckpt, demo)
            if run is None:
                raise SystemExit(f"no run of {name} from demo {demo}: run\n  python scripts/run_policy.py --checkpoint "
                                 f"{ckpt} --demo {demo} --duration 25 --no-wait --no-panel")
            print(f"demo {demo}, {name}: {run.name} ({json.loads((run / 'meta.json').read_text()).get('ended')})")
            clips[name] = [label(f, name, font) for f in render_run(run)]
        n = max(len(c) for c in clips.values()) + int(HOLD_S * FPS)
        banner = Image.new("RGB", (2 * W, 56), (255, 255, 255))
        ImageDraw.Draw(banner).text((W, 28), f"{args.title} {demo}", fill=(25, 25, 25), font=big, anchor="mm")
        banner = np.asarray(banner)
        for k in range(n):
            c = [clips[name][min(k, len(clips[name]) - 1)] for name in POLICIES]  # a finished run holds its last frame
            out_frames.append(np.vstack([banner, np.hstack(c[:2]), np.hstack(c[2:])]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    h, w = out_frames[0].shape[:2]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(args.out)],
                          stdin=subprocess.PIPE)
    for f in out_frames:
        ff.stdin.write(f.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"Saved {args.out} ({len(out_frames) / FPS:.0f} s)")


if __name__ == "__main__":
    main()
