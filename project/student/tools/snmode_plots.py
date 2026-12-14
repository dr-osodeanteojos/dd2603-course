"""
Plots that show sNMODE's stability parts at work, from files that already exist (no training, no rollouts):
  1. the training loss per stage (losses.csv): stage 1 imitation, stage 2 the Lyapunov loss, stage 3 the fine-tuning;
  2. V along the offline rollouts of eval_offline.py (paths.npz), as V(t) / V(0) on a log scale, against e^(-alpha t).

    python student/tools/snmode_plots.py --run policies/policy_snmode_bent_a1 --checkpoint epoch_1000 \
        --offline results/offline_snmode_a1_final --name snmode_a1_final
    -> <run>/stages.png and <offline>/v_decay_<name>.png
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_offline import Batched, PATH_EVERY  # noqa: E402
from rbylearn.learning.policies import load_policy  # noqa: E402

INK, GREY, ACCENT, REF = "#1f2328", "#c9ccd1", "#257de0", "#f47230"


def stages_plot(run: Path, shares):
    rows = list(csv.DictReader(open(run / "losses.csv")))
    epoch = np.array([int(r["epoch"]) + 1 for r in rows]); train = np.array([float(r["train"]) for r in rows])
    ends = np.round(np.cumsum(shares) * len(epoch)).astype(int)
    names = ["Stage 1: imitation (g)", "Stage 2: Lyapunov loss (V)", "Stage 3: fine-tuning (f)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    start = 0
    for ax, end, name in zip(axes, ends, names):
        ax.plot(epoch[start:end], train[start:end], color=ACCENT, lw=1.5)
        ax.set_yscale("log"); ax.set_title(name, fontsize=10, color=INK); ax.set_xlabel("epoch")
        ax.grid(alpha=0.3, lw=0.5); ax.spines[["top", "right"]].set_visible(False)
        start = end
    axes[0].set_ylabel("training loss (log)")
    fig.suptitle(f"{run.name}: training loss per stage", fontsize=11)
    fig.tight_layout(); fig.savefig(run / "stages.png", dpi=150); plt.close(fig)
    print(f"Saved {run / 'stages.png'}")


def decay_plot(ckpt: Path, offline: Path, name: str, n_show=200):
    b = Batched(load_policy(ckpt)); p = b.policy; dt = b.dt * PATH_EVERY
    paths = np.load(offline / "paths.npz")[name]
    rows = json.load(open(offline / "results.json"))["rollouts"][name]
    with torch.no_grad():
        Z = b.observe(paths.reshape(-1, 7))
        V = p.V(p.pose(torch.as_tensor(Z, dtype=torch.float32)), p.goal).cpu().numpy().reshape(paths.shape[:2])
    t = np.arange(V.shape[1]) * dt
    r = V / V[:, :1]
    keep = t <= 10
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for k in np.random.default_rng(0).choice(len(r), min(n_show, len(r)), replace=False):
        ax.plot(t[keep], r[k, keep], color=GREY, lw=0.6, alpha=0.6)
    ax.plot(t[keep], np.median(r[:, keep], 0), color=ACCENT, lw=2, label="median over 1000 starts")
    ax.plot(t[keep], np.exp(-p.alpha * t[keep]), color=REF, lw=1.5, ls="--", label=f"bound e^(-{p.alpha:g} t)")
    ax.plot(t[keep], np.exp(-0.5 * p.alpha * t[keep]), color=REF, lw=1, ls=":", label=f"per-step guarantee e^(-{p.alpha / 2:g} t)")
    ax.set_yscale("log"); ax.set_ylim(1e-6, 2); ax.set_xlabel("time (s)"); ax.set_ylabel("V(t) / V(0)  (log)")
    ax.grid(alpha=0.3, lw=0.5); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    rises = int(sum(rw["violation_steps"] > 0 for rw in rows))
    ax.set_title(f"{name}: V along the offline rollouts ({rises} of {len(rows)} rise at any step)", fontsize=10)
    fig.tight_layout(); out = offline / f"v_decay_{name}.png"; fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", default="epoch_1000")
    ap.add_argument("--offline", type=Path)
    ap.add_argument("--name")
    args = ap.parse_args()
    ckpt = args.run / "checkpoints" / f"{args.checkpoint}.pt"
    stages_plot(args.run, load_policy(ckpt)["policy"].stage_shares)
    if args.offline and args.name:
        decay_plot(ckpt, args.offline, args.name)


if __name__ == "__main__":
    main()
