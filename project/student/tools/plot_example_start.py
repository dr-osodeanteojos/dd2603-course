"""One start, the four policies side by side (2x2): each panel shows the training demos, the goal, and that policy's
offline rollout from the start (from the saved paths of eval_offline.py, no new rollouts). With --video, the same
panels animated over time.

    python student/tools/plot_example_start.py --start 21           -> results/starts/example_start_21.png
    python student/tools/plot_example_start.py --start 21 --video   -> results/starts/example_start_21.mp4
"""
import argparse
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter

import eval_common as ec

RUNS = {"Baseline (MLP)": ("results/offline", "baseline"), "PUMA": ("results/offline", "puma"),
        "PUMA tuned": ("results/offline", "puma_tuned"), "sNMODE": ("results/offline_snmode_versions", "snmode_pub")}
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
BENT = ec.ROOT / "datasets" / "insertion_fixed_container_pose_bent"
MARGIN_M = 0.15  # each panel shows the demos' box plus this; a path leaving it is cut at the edge
SAMPLE_S, FPS = 0.2, 20  # the saved paths' spacing; the video's frame rate


def rollout(folder: str, name: str, start: int) -> tuple[np.ndarray, dict]:
    res = json.loads((ec.ROOT / folder / "results.json").read_text())
    rows = res["rollouts"][name]
    i = [r["start"] for r in rows].index(start)
    p = np.load(ec.ROOT / folder / "paths.npz")[name][i]
    return p[np.all(np.isfinite(p), axis=1)], rows[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=int, default=21)
    parser.add_argument("--video", action="store_true", help="an animation instead of the still")
    args = parser.parse_args()

    split = json.loads((BENT / "split.json").read_text())
    demos = [np.asarray(h5py.File(BENT / f"demo_{k}" / ec.FEATURE / "data.h5")["data"], float)[:, :3] * 100
             for k in split["training"]]
    goal = np.mean([d[-1] for d in demos], axis=0)
    allp = np.concatenate(demos)
    start = np.asarray(next(s for s in ec.load_starts()["starts"] if s["id"] == args.start)["pose"][:3]) * 100
    lo = np.minimum(allp.min(0), start) - MARGIN_M * 100  # the demos and the start, plus a margin
    hi = np.maximum(allp.max(0), start) + MARGIN_M * 100

    runs = {}
    loaded = {name: rollout(folder, key, args.start) for name, (folder, key) in RUNS.items()}
    for p, row in loaded.values():  # the box also holds every converging path, up to where it converged
        if row["converged"]:
            q = p[:int(round(row["convergence_time_s"] / SAMPLE_S)) + 1, :3] * 100
            lo, hi = np.minimum(lo, q.min(0) - 5), np.maximum(hi, q.max(0) + 5)
    for name, (p, row) in loaded.items():
        p = p[:, :3] * 100
        out = ~np.all((p >= lo) & (p <= hi), axis=1) & (not row["converged"])  # only a non-converging path is cut
        cut = int(np.argmax(out)) if out.any() else len(p)
        status = (f"converged in {row['convergence_time_s']:.1f} s" if row["converged"] else
                  f"left at {cut * SAMPLE_S:.1f} s, {np.linalg.norm(p[-1] - goal) / 100:.0f} m away at 60 s" if out.any()
                  else "did not converge")
        runs[name] = {"p": p[:cut + 1] if out.any() else p, "cut": cut if out.any() else None, "status": status,
                      "end_s": (row["convergence_time_s"] if row["converged"] else cut * SAMPLE_S)}
        print(f"{name}: {status}")
    # The view across the baseline's exit, so the direction it leaves in is seen, not along the line of sight
    leave = runs["Baseline (MLP)"]["p"][-1] - start
    azim = float(np.degrees(np.arctan2(leave[1], leave[0]))) - 90

    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                         "axes.formatter.use_mathtext": True, "font.size": 13})
    fig = plt.figure(figsize=(10, 10.5))
    axes = [fig.add_subplot(2, 2, k + 1, projection="3d") for k in range(4)]
    title = fig.suptitle("", fontsize=18, y=0.985)

    def draw(t: float | None) -> None:
        for ax, (name, r), c in zip(axes, runs.items(), COLORS):
            ax.cla()
            for d in demos:
                ax.plot(*d.T, color="#d0d0d0", lw=0.8)
            n = len(r["p"]) if t is None else min(len(r["p"]), int(t / SAMPLE_S) + 1)
            p = r["p"][:max(n, 1)]
            ax.plot(*p.T, color=c, lw=2.8)
            ax.scatter(*p[-1], color=c, s=45, depthshade=False)
            ax.scatter(*start, color="#191919", s=50, depthshade=False)
            ax.scatter(*goal, color="#ec4647", marker="o", s=500, alpha=0.35, lw=0, depthshade=False)  # goal region
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
            ax.set_box_aspect(hi - lo)
            for a in (ax.xaxis, ax.yaxis, ax.zaxis):
                a.set_major_locator(plt.MaxNLocator(3))
            ax.zaxis.set_rotate_label(False)
            ax.set_xlabel(r"$x$ [cm]", labelpad=6); ax.set_ylabel(r"$y$ [cm]", labelpad=6)
            ax.set_zlabel(r"$z$ [cm]", labelpad=10, rotation=90)
            ax.view_init(elev=25, azim=azim)
            ax.set_title(name, fontsize=17, color="#191919")
        title.set_text("" if t is None else f"$t$ = {t:.1f} s")

    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#d0d0d0", lw=2), Line2D([], [], color="#191919", marker="o", lw=0),
                Line2D([], [], color="#ec4647", marker="o", markersize=16, alpha=0.35, lw=0)],
               ["demos", "start", "goal region"], loc="lower center", ncol=3, frameon=False, fontsize=16)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.09, wspace=0.08, hspace=0.3)
    out = ec.ROOT / "results" / "starts" / f"example_start_{args.start}"
    if not args.video:
        draw(None)
        fig.savefig(out.with_suffix(".png"), dpi=250)
        print(f"Saved {out.with_suffix('.png')}")
        return
    t_end = max(r["end_s"] for r in runs.values()) + 1.5
    writer = FFMpegWriter(fps=FPS, bitrate=4000)
    with writer.saving(fig, str(out.with_suffix(".mp4")), dpi=120):
        for t in np.arange(0, t_end, 1 / FPS):
            draw(float(t))
            writer.grab_frame()
    print(f"Saved {out.with_suffix('.mp4')} ({t_end:.0f} s)")


if __name__ == "__main__":
    main()
