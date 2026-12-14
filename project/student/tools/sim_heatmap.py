"""
Heatmaps of the simulator runs (eval_sim.py) over the 3 x 3 start cells (near / mid / far by small / medium / large
rotation): rod inside and converged (%) per cell, one column per policy, the count in each cell.

    python student/tools/sim_heatmap.py --policy puma --policy puma_tuned

Writes results/sim/heatmap_<policies>.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import eval_common as ec  # noqa: E402

ROWS = ["near\n0-20 cm", "mid\n20-40 cm", "far\n40-100 cm"]
COLS = ["small\n0-30°", "medium\n30-120°", "large\n120-180°"]
METRICS = {"rod_inside": "Rod inside", "converged": "Converged (reached the region and stayed)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", help="policy name in runs.json (repeatable; default: all)")
    parser.add_argument("--sim", type=Path, default=ec.ROOT / "results" / "sim")
    args = parser.parse_args()
    runs = json.loads((args.sim / "runs.json").read_text())
    names = args.policy or list(runs)
    starts = {s["id"]: s for s in ec.load_starts()["starts"]}

    fig, axes = plt.subplots(len(METRICS), len(names), figsize=(3.3 * len(names) + 0.6, 6.2), dpi=150, squeeze=False)
    for j, name in enumerate(names):
        for i, (key, title) in enumerate(METRICS.items()):
            hit, n = np.zeros((3, 3)), np.zeros((3, 3))
            for sid, r in runs[name].items():
                a, b = starts[int(sid)]["sim_cell"]
                n[a, b] += 1
                hit[a, b] += bool(r.get(key))
            rate = np.divide(hit, n, out=np.full((3, 3), np.nan), where=n > 0)
            ax = axes[i, j]
            ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    if n[a, b]:
                        ax.text(b, a, f"{rate[a, b]:.0%}\n{int(hit[a, b])}/{int(n[a, b])}", ha="center", va="center",
                                fontsize=8.5, color="white" if rate[a, b] > 0.55 else "#222")
            ax.set_xticks(range(3), COLS if i == len(METRICS) - 1 else [""] * 3, fontsize=7.5)
            ax.set_yticks(range(3), ROWS if j == 0 else [""] * 3, fontsize=7.5)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            total = f"{hit.sum() / n.sum():.0%} overall" if n.sum() else ""
            ax.set_title(f"{name}: {title.split(' (')[0].lower()}, {total}", fontsize=9, loc="left")
    fig.text(0.01, 0.005, "Rows: start position offset; columns: start rotation offset (from the demo's start). "
             "Converged: reached 1 cm / 5° and stayed until the run ended.", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = args.sim / f"heatmap_{'_'.join(names)}.png"
    fig.savefig(out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
