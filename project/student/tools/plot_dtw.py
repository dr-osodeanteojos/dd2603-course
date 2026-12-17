"""DTW to the demos, as a raincloud plot (half violin, box and points per policy): every policy is rolled out offline
from the start of each of the 15 demos and compared with that (bent) demo, as eval_offline.py does for demos 2 and 11.

    python student/tools/plot_dtw.py   -> results/dtw/dtw_raincloud.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

import eval_common as ec
from eval_offline import Batched, dtw_end, load_dataset
from rbylearn.learning.policies import load_policy

POLICIES = {"Baseline (MLP)": "policies/policy_baseline_bent/checkpoints/best.pt",
            "PUMA": "policies/policy_puma_bent/checkpoints/best.pt",
            "PUMA tuned": "policies/sweep_sph_tuned/checkpoints/best.pt",
            "sNMODE": "policies/policy_snmode_bent_a1/checkpoints/epoch_1000.pt"}
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
DURATION_S = 60.0
OUT = ec.ROOT / "results" / "dtw" / "dtw_raincloud.png"


def dtw_per_demo(ckpt: str, episodes: list, goal: np.ndarray) -> np.ndarray:
    b = Batched(load_policy(ec.ROOT / ckpt))
    S = np.array([e[ec.FEATURE][0] for e in episodes])
    P, _ = b.run(S, int(round(DURATION_S / b.dt)))
    out = []
    for i, p in enumerate(P):
        c = ec.convergence(p, goal, b.dt)
        p = p[np.all(np.isfinite(p), axis=1)]
        p = p[:max(dtw_end(p, c, b.dt), 2)]
        out.append(ec.dtw(p, ec.bent_demo(episodes[i], goal)) * 100)
    return np.array(out)


def main():
    starts = ec.load_starts()
    episodes = load_dataset(ec.ROOT / starts.get("dataset", ec.DATASET))
    split = ec.run_split(ec.ROOT / POLICIES["PUMA"])
    goal = ec.goal_of(episodes, split["training"])
    valid = np.isin(np.arange(len(episodes)), split["validation"])
    dtw = {name: dtw_per_demo(ckpt, episodes, goal) for name, ckpt in POLICIES.items()}
    for name, d in dtw.items():
        print(f"{name:11s} DTW (cm): median {np.median(d):.2f}, mean {d.mean():.2f}, max {d.max():.2f}; "
              f"validation {np.round(d[valid], 2).tolist()}")

    plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
                         "axes.formatter.use_mathtext": True, "font.size": 16})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    rng = np.random.default_rng(0)
    top = max(d.max() for d in dtw.values()) * 1.1
    for row, (name, d) in enumerate(dtw.items()):
        y, c = len(dtw) - 1 - row, COLORS[row]
        grid = np.linspace(d.min(), d.max(), 300)  # the violin over the data's range only
        k = gaussian_kde(d)(grid)
        ax.fill_between(grid, y, y + 0.38 * k / k.max(), color=c, alpha=0.3, lw=0)  # half violin
        ax.plot(grid, y + 0.38 * k / k.max(), color=c, lw=1)
        ax.boxplot(d, positions=[y], vert=False, widths=0.12, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=c, edgecolor=c), medianprops=dict(color="white", lw=2),
                   whiskerprops=dict(color=c, lw=1.5), capprops=dict(color=c, lw=1.5))
        jitter = y - 0.2 - 0.12 * rng.random(len(d))
        ax.scatter(d[~valid], jitter[~valid], s=22, color=c, alpha=0.8, lw=0)
        ax.scatter(d[valid], jitter[valid], s=50, facecolor="white", edgecolor=c, lw=1.8, zorder=3)
    ax.set_yticks(range(len(dtw)), list(dtw)[::-1])
    ax.set_ylim(-0.5, len(dtw) - 0.45)
    ax.set_xlim(0, top)
    ax.set_xlabel("DTWD [cm]")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.scatter([], [], s=22, color="#666666", label="training demos")
    ax.scatter([], [], s=50, facecolor="white", edgecolor="#666666", lw=1.8, label="validation demos")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=15)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    (OUT.parent / "dtw.json").write_text(json.dumps({n: d.tolist() for n, d in dtw.items()}, indent=1))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
