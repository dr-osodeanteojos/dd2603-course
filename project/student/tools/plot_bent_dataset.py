"""The bent dataset's demos in 3D, with the goal and the region of convergence (1 cm sphere; the 5 deg part is not drawn).

    python student/tools/plot_bent_dataset.py   -> results/dataset/bent_dataset.png
"""
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np

import eval_common as ec

BENT = ec.ROOT / "datasets" / "insertion_fixed_container_pose_bent"
OUT = ec.ROOT / "results" / "dataset" / "bent_dataset.png"
TRAIN, VALID, REGION = "#257de0", "#f47230", "#ec4647"

split = json.loads((BENT / "split.json").read_text())
paths = {k: np.asarray(h5py.File(BENT / f"demo_{k}" / ec.FEATURE / "data.h5")["data"], float)[:, :3] * 100
         for k in split["training"] + split["validation"]}
goal = np.mean([paths[k][-1] for k in split["training"]], axis=0)

plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True, "font.size": 18})
fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(projection="3d")
for k, p in paths.items():
    valid = k in split["validation"]
    ax.plot(*p.T, color=VALID if valid else TRAIN, lw=2 if valid else 1.2,
            label=("validation" if k == split["validation"][0] else None) if valid else
            ("training" if k == split["training"][0] else None))
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 15))
r = ec.REGION_POS_M * 100
ax.plot_surface(goal[0] + r * np.cos(u) * np.sin(v), goal[1] + r * np.sin(u) * np.sin(v), goal[2] + r * np.cos(v),
                color=REGION, alpha=0.3, lw=0)
ax.plot([], [], "o", color=REGION, alpha=0.4, ms=10, label=r"region ($1\,$cm, $5^\circ$)")  # legend entry
ax.view_init(elev=20, azim=-35)
ax.set_xlabel(r"$x$ [cm]", labelpad=8)
ax.set_ylabel(r"$y$ [cm]", labelpad=8)
ax.set_zlabel(r"$z$ [cm]", labelpad=16)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.set_major_locator(plt.MaxNLocator(4))
ax.set_box_aspect(np.ptp(np.concatenate(list(paths.values())), axis=0), zoom=1.4)
fig.legend(loc="upper left", ncol=1, frameon=False, fontsize=18, markerscale=1.4, bbox_to_anchor=(0.0, 0.95), handlelength=1.6, columnspacing=1.0, handletextpad=0.5)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.05)
print(f"Saved {OUT}")
