"""
2D map of the simulator runs (eval_sim.py): each start placed by how far it is from its demo's start (position, cm)
and how much it is rotated (deg), as make_starts.py made it, and marked by how its run ended.

    python student/tools/sim_map.py                      # puma
    python student/tools/sim_map.py --policy puma_tuned

Writes results/sim/map_<policy>.png.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import eval_common as ec  # noqa: E402

# outcome: (colour, marker); the colours are the reference categorical palette's, the markers make them readable without colour
OUTCOMES = {"rod inside": ("#00b894", "o"), "released, rod lost": ("#f47230", "X"),
            "timed out": ("#257de0", "s"), "safety stop": ("#ee7fac", "^")}
POS_EDGES_CM, ROT_EDGES_DEG = (20, 40), (30, 120)  # the simulator's 3 x 3 cells (make_starts.py)


def outcome(r: dict) -> str:
    e = r.get("ended", "").lower()
    return ("rod inside" if r.get("rod_inside") else "released, rod lost" if "released" in e else
            "timed out" if "timed out" in e else "safety stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default="puma")
    parser.add_argument("--sim", type=Path, default=ec.ROOT / "results" / "sim")
    args = parser.parse_args()
    runs = json.loads((args.sim / "runs.json").read_text())[args.policy]
    starts = {s["id"]: s for s in ec.load_starts()["starts"]}

    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    for x in POS_EDGES_CM:
        ax.axvline(x, color="#d0d0d0", lw=1, zorder=0)
    for y in ROT_EDGES_DEG:
        ax.axhline(y, color="#d0d0d0", lw=1, zorder=0)
    counts = {}
    for name, (color, marker) in OUTCOMES.items():
        pts = [(starts[int(sid)], sid) for sid, r in runs.items() if outcome(r) == name]
        counts[name] = len(pts)
        if not pts:
            continue
        ax.scatter([s["distance_m"] * 100 for s, _ in pts], [s["rotation_deg"] for s, _ in pts], s=70, c=color,
                   marker=marker, edgecolors="white", linewidths=1.5, label=f"{name} ({len(pts)})", zorder=3)
        for s, sid in pts:
            ax.annotate(sid, (s["distance_m"] * 100, s["rotation_deg"]), xytext=(5, 4), textcoords="offset points",
                        fontsize=6.5, color="#555")
    ax.set_xlabel("Start position offset from the demo's start (cm)")
    ax.set_ylabel("Start rotation offset (deg)")
    ax.set_title(f"Simulator runs of {args.policy} by start offset ({len(runs)} starts)", fontsize=11, loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.text(1.0, 0.02, "grey lines: the near / mid / far and\nsmall / medium / large cells", transform=ax.transAxes,
            fontsize=7, color="#777", ha="left", va="bottom")
    fig.tight_layout()
    out = args.sim / f"map_{args.policy}.png"
    fig.savefig(out)
    print(f"Saved {out}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
