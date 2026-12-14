"""
Offline evaluation (METRICS.md, "Metrics", offline rows): every policy rolled out from the fixed starts of make_starts.py,
the velocities integrated exactly (no robot), so it tests the learned vector field.

Per start (1000, the 5 x 4 grid of distance and rotation from a demo's start, 50 each):

    converged         ends inside the region of convergence (1 cm and 5 deg around the goal) and has stopped moving
                      (its last 1 s under 2 mm/s and 0.5 deg/s), within --duration (60 s)
    convergence time  when it entered the region for good (s)
    violation steps   PUMA only: steps outside the region that move the latent state away from the latent goal, with the
                      distance the policy's stability loss uses (great-circle angle, or squared Euclidean)

Reported (PUMA only): violation free (%), the share of starts without a violation step; mean violation rate (%), the
share of a start's steps outside the region that are violation steps, averaged over the starts.

and per validation demo 2 and 11 (the only demos with a reference to compare to): DTW (mean distance, m, of the
time-aligned positions) between the rollout from the demo's start, up to its convergence, and the demo bent to the goal.

The goal is the mean of the training demos' last poses (what puma_policy bends the demos to). The rollouts are the course's
(rbylearn.learning.evaluation.rollout) run on all starts at once; the script checks they match the course's on a few starts.

    python student/tools/eval_offline.py                                    # baseline and puma (best_bent.pt)
    python student/tools/eval_offline.py --policy puma=policies/puma_policy/checkpoints/best_bent.pt \\
                                         --policy euclid=policies/puma_euclid/checkpoints/best_bent.pt

Writes to --out (default results/offline): summary.md, results.json, rollouts.csv, paths.npz (every 4th pose),
heatmaps.png, convergence_time.png, dtw.png. Then: python student/tools/interactive_plot.py --results results/offline
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import eval_common as ec  # noqa: E402  (same folder; puts student/ on the path)
from rbylearn.learning.data import load_dataset  # noqa: E402
from rbylearn.learning.evaluation import rollout  # noqa: E402
from rbylearn.learning.policies import load_policy  # noqa: E402

DTW_DEMOS = (2, 11)
VIOLATION_TOL = 1e-5  # relative latent distance increase counted as a violation (float32 noise is ~1e-7): relative, so
#                       the great-circle angle (radians) and the squared Euclidean distance (any scale) are counted alike
PATH_EVERY = 4  # poses kept in paths.npz
CHECK_STARTS = 3  # starts compared with the course's rollout()
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]  # categorical, in order
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]  # sequential (step 250 -> 700)


# ----------------------------------------------------------------------------------------------------- batched rollout
class Batched:
    """The course's rollout (process_observation -> predict -> process_action -> frame_to_command) on N poses at once."""

    def __init__(self, saved: dict):
        self.saved, self.policy, self.pipeline, self.dt = saved, saved["policy"], saved["pipeline"], float(saved["dt"])
        self.inputs, self.outputs = list(saved["input_features"]), saved["output_features"]
        if self.inputs != [ec.FEATURE]:
            raise SystemExit(f"Offline rollouts need {ec.FEATURE} as the only input, not {self.inputs}")
        self.velocity = next(f for f in self.outputs if f.endswith("commands.arm.ee.velocity"))
        self.snmode = hasattr(self.policy, "V") and hasattr(self.policy, "lie_gradient")
        self.puma = self.snmode or (hasattr(self.policy, "encoder") and hasattr(self.policy, "decoder_dx"))  # has a V
        if self.snmode:
            self.metric_name = "sNMODE's V"
        elif self.puma:
            from puma.agent.utils.ranking_losses import TripletLoss, great_circle_distance
            if isinstance(self.policy.triplet_loss, TripletLoss):
                self.metric_name = "squared Euclidean"
                self.metric = lambda a, b: (a - b).pow(2).sum(1)
            else:
                self.metric_name = "great-circle angle"
                self.metric = great_circle_distance
            with torch.no_grad():
                self.y_goal = self.policy.update_goal_latent_space()
        self.batch_ok = None  # whether policy(x) on a batch gives predict(x) row by row (non-PUMA policies)

    def observe(self, X: np.ndarray) -> np.ndarray:
        frame = {ec.FEATURE: X}  # the batch is the steps' time axis
        for step in self.pipeline.steps:
            if "observation" in step.hooks:
                frame = step.forward(frame)
        return np.asarray(frame[ec.FEATURE], float)

    def predict(self, Z: np.ndarray):
        """Policy outputs (N, output_dim) and, for PUMA, the latent distances to the goal (N,)."""
        with torch.no_grad():
            if self.snmode:  # its projected field, and V as the distance to the goal
                x = self.policy.pose(torch.as_tensor(Z, dtype=torch.float32))
                out = self.policy.output(x).detach()
                if getattr(self.policy, "discrete_safeguard", False):
                    out = self.policy.safeguard(x, out)
                return out.cpu().numpy(), self.policy.V(x, self.policy.goal).cpu().numpy()
            if self.puma:
                from puma_policy import project_to_manifold
                x = project_to_manifold(torch.as_tensor(Z, dtype=torch.float32, device=self.policy.device))
                y = self.policy.encoder(x)
                d = self.metric(self.y_goal.expand(len(y), -1), y)
                out = self.policy.output(x) if hasattr(self.policy, "output") else self.policy.decoder_dx(y)
                return out.cpu().numpy(), d.cpu().numpy()
            if self.batch_ok is None:
                try:
                    Y = self.policy(torch.as_tensor(Z, dtype=torch.float32)).cpu().numpy()
                    ref = np.array([self.policy.predict(z) for z in Z[:4]])
                    self.batch_ok = Y.shape == (len(Z), ref.shape[1]) and np.allclose(Y[:4], ref, atol=1e-5)
                except Exception:
                    self.batch_ok = False
            if self.batch_ok:
                return self.policy(torch.as_tensor(Z, dtype=torch.float32)).cpu().numpy(), None
            return np.array([self.policy.predict(z) for z in Z]), None

    def act(self, Y: np.ndarray) -> np.ndarray:
        bounds = np.cumsum([0, *self.outputs.values()])
        frame = {f: Y[:, bounds[i]:bounds[i + 1]] for i, f in enumerate(self.outputs)}
        for step in reversed(self.pipeline.steps):
            if "action" in step.hooks:
                frame = step.inverse(frame)
        return np.asarray(frame[self.velocity], float)

    def step(self, X: np.ndarray, V: np.ndarray) -> np.ndarray:
        """frame_to_command: position + v dt, rotation exp(w dt) R; the quaternion with qw >= 0 (pose_to_vector)."""
        out = X.copy()
        out[:, :3] += V[:, :3] * self.dt
        r = V[:, 3:6] * self.dt
        angle = np.linalg.norm(r, axis=1, keepdims=True)
        dq = np.concatenate([np.cos(angle / 2), np.sinc(angle / (2 * np.pi)) * r / 2], axis=1)  # sin(a/2)/a * r
        q = X[:, 3:7]
        w1, v1, w2, v2 = dq[:, :1], dq[:, 1:], q[:, :1], q[:, 1:]
        q = np.concatenate([w1 * w2 - (v1 * v2).sum(1, keepdims=True), w1 * v2 + w2 * v1 + np.cross(v1, v2)], axis=1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        out[:, 3:7] = q * np.where(q[:, :1] < 0, -1.0, 1.0)
        return out

    def run(self, starts: np.ndarray, n_steps: int):
        """Paths (N, n_steps + 1, 7) and, for PUMA, the latent distance to the goal at every pose (N, n_steps + 1)."""
        X = np.asarray(starts, float).copy()
        X[:, 3:7] /= np.linalg.norm(X[:, 3:7], axis=1, keepdims=True)
        X[:, 3:7] *= np.where(X[:, 3:4] < 0, -1.0, 1.0)
        paths = np.empty((len(X), n_steps + 1, 7))
        latent = np.full((len(X), n_steps + 1), np.nan) if self.puma else None
        paths[:, 0] = X
        with np.errstate(all="ignore"):
            for k in range(n_steps + 1):
                Y, d = self.predict(np.nan_to_num(self.observe(X), nan=0.0, posinf=0.0, neginf=0.0))
                if latent is not None:
                    latent[:, k] = np.where(np.all(np.isfinite(X), axis=1), d, np.nan)
                if k == n_steps:
                    break
                X = self.step(X, self.act(Y))
                X[~np.all(np.isfinite(X), axis=1) | (np.abs(X[:, :3]) > 100).any(1)] = np.nan  # diverged: stays NaN
                paths[:, k + 1] = X
        return paths, latent


def check_against_course(b: Batched, starts: np.ndarray, n_steps: int = 200) -> float:
    """Largest position (m) / quaternion difference between this rollout and the course's rollout() on a few starts."""
    mine, _ = b.run(starts, n_steps)
    worst = 0.0
    for s, p in zip(starts, mine):
        ref = rollout(b.saved, s, n_steps)
        worst = max(worst, float(np.nanmax(np.abs(ref - p))))
    return worst


# ----------------------------------------------------------------------------------------------------- metrics
def violations(latent: np.ndarray, paths: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per start, the number of steps (starting outside the region) where the latent distance to the goal grows, and
    the number of steps starting outside the region."""
    pos = np.linalg.norm(paths[:, :-1, :3] - goal[:3], axis=2)
    q = paths[:, :-1, 3:7]
    rot = np.rad2deg(2 * np.arccos(np.clip(np.abs(np.nan_to_num(q) @ goal[3:7]), 0, 1)))
    outside = ~((pos <= ec.REGION_POS_M) & (rot <= ec.REGION_ROT_DEG))
    grows = np.diff(latent, axis=1) > VIOLATION_TOL * np.abs(latent[:, :-1])
    valid = outside & np.isfinite(latent[:, 1:]) & np.isfinite(latent[:, :-1])
    return np.sum(grows & valid, axis=1), np.sum(valid, axis=1)


def dtw_end(p: np.ndarray, c: dict, dt: float) -> int:
    """Where the path is cut for DTW: where it converged, or else where it stopped moving for good (the time standing
    still at the end would otherwise be aligned with the demo's end, lowering the mean distance)."""
    if c["converged"]:
        return int(round(c["convergence_time_s"] / dt)) + 1
    speed = np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1) / dt
    turn = np.array([ec.rotation_deg(p[k + 1, 3:7], p[k, 3:7]) for k in range(len(p) - 1)]) / dt
    moving = np.flatnonzero((speed >= ec.STILL_SPEED_M_S) | (turn >= ec.STILL_SPEED_DEG_S))
    return int(moving[-1]) + 2 if len(moving) else len(p)


def cell_summary(rows: list[dict], puma: bool) -> dict:
    n = len(rows)
    times = [r["convergence_time_s"] for r in rows if r["converged"]]
    out = {"n": n,
           "converged": sum(r["converged"] for r in rows) / n,
           "convergence_time_median_s": float(np.median(times)) if times else None,
           "convergence_time_max_s": float(np.max(times)) if times else None}
    if puma:
        out["violation_free"] = sum(r["violation_steps"] == 0 for r in rows) / n
        rates = [r["violation_steps"] / r["outside_steps"] for r in rows if r.get("outside_steps")]
        out["violation_rate_mean"] = float(np.mean(rates)) if rates else None
    return out


# ----------------------------------------------------------------------------------------------------- plots
def plot_heatmaps(out: Path, names, cells, grid, puma_names):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", *BLUES])
    panels = [("converged", "Converged (%)", 100, (0, 100)),
              ("convergence_time_median_s", "Median convergence time (s)", 1, None),
              ("violation_free", "Violation free (%)", 100, (0, 100))]
    d_edges, r_edges = grid["distance_cm"], grid["rotation_deg"]
    nd, nr = len(d_edges) - 1, len(r_edges) - 1
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 3.6 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        for j, (key, title, factor, lim) in enumerate(panels):
            ax = axes[i, j]
            if key == "violation_free" and name not in puma_names:
                ax.axis("off")
                ax.text(0.5, 0.5, "PUMA only", ha="center", va="center", color="#666666")
                continue
            M = np.full((nd, nr), np.nan)
            for c in cells[name]:
                v = c[key]
                M[c["cell"][0], c["cell"][1]] = np.nan if v is None else v * factor
            vmax = lim[1] if lim else max(np.nanmax(M) if np.isfinite(M).any() else 1, 1)
            im = ax.imshow(M, cmap=cmap, vmin=lim[0] if lim else 0, vmax=vmax, aspect="auto")
            for a in range(nd):
                for b in range(nr):
                    txt = "-" if np.isnan(M[a, b]) else (f"{M[a, b]:.0f}" if factor == 100 else f"{M[a, b]:.1f}")
                    dark = np.isfinite(M[a, b]) and M[a, b] > 0.55 * vmax
                    ax.text(b, a, txt, ha="center", va="center", fontsize=9, color="white" if dark else "#191919")
            ax.set_xticks(range(nr), [f"{r_edges[b]}-{r_edges[b + 1]}" for b in range(nr)])
            ax.set_yticks(range(nd), [f"{d_edges[a]}-{d_edges[a + 1]}" for a in range(nd)])
            ax.set_xlabel("rotation from the demo start (deg)", color="#666666")
            ax.set_ylabel("distance from the demo start (cm)", color="#666666")
            ax.set_title(f"{name}: {title}", fontsize=11)
            for s in ax.spines.values():
                s.set_visible(False)
            fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=130)
    plt.close(fig)


def plot_convergence_time(out: Path, names, rows, duration):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, name in enumerate(names):
        t = np.sort([r["convergence_time_s"] for r in rows[name] if r["converged"]])
        n = len(rows[name])
        x = np.concatenate([[0], t, [duration]])
        y = np.concatenate([[0], np.arange(1, len(t) + 1) / n, [len(t) / n]]) * 100
        ax.step(x, y, where="post", color=COLORS[i % len(COLORS)], lw=2, label=f"{name} ({len(t) / n:.0%} by {duration:g} s)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("starts converged (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, duration)
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Share of the starts converged by each time")
    fig.tight_layout()
    fig.savefig(out / "convergence_time.png", dpi=130)
    plt.close(fig)


def plot_dtw(out: Path, names, dtw_rows, episodes, goal):
    import matplotlib.pyplot as plt
    demos = sorted({r["demo"] for rs in dtw_rows.values() for r in rs})
    if not demos:
        return
    fig = plt.figure(figsize=(6.5 * len(demos), 5.5))
    for c, i in enumerate(demos):
        ax = fig.add_subplot(1, len(demos), c + 1, projection="3d")
        orig, bent = episodes[i][ec.FEATURE], ec.bent_demo(episodes[i], goal)
        ax.plot(*orig[:, :3].T, ":", color="#666666", lw=1.5, label="demo (recorded)")
        ax.plot(*bent[:, :3].T, "--", color="#191919", lw=2, label="demo bent to the goal (reference)")
        for k, name in enumerate(names):
            r = next(r for r in dtw_rows[name] if r["demo"] == i)
            p = np.asarray(r["path"])
            ax.plot(*p[:, :3].T, color=COLORS[k % len(COLORS)], lw=2, label=f"{name}: DTW {r['dtw_m'] * 100:.1f} cm")
        ax.scatter(*orig[0, :3], color="#191919", s=30)
        ax.scatter(*goal[:3], color="#191919", marker="D", s=40)
        ax.set_title(f"validation demo {i}")
        ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("z (m)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "dtw.png", dpi=130)
    plt.close(fig)


def replot(out: Path):
    """The plots again from a saved results.json (to change how they look without running the rollouts again)."""
    res = json.loads((out / "results.json").read_text())
    names = list(res["policies"])
    puma_names = [n for n in names if "latent_metric" in res["policies"][n]]
    goal = np.asarray(res["goal"])
    episodes = load_dataset(ec.ROOT / res["dataset"])
    plot_heatmaps(out, names, res["cells"], res["grid"], puma_names)
    plot_convergence_time(out, names, res["rollouts"], res["settings"]["duration_s"])
    if all("path" in r for rs in res["dtw"].values() for r in rs):
        plot_dtw(out, names, res["dtw"], episodes, goal)
    print(f"Redrew the plots in {out}")


# ----------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", action="append", help="name=checkpoint (repeatable; default: baseline and puma)")
    parser.add_argument("--starts", type=Path, default=ec.STARTS)
    parser.add_argument("--duration", type=float, default=60.0, help="rollout length (s)")
    parser.add_argument("--out", type=Path, default=Path("results/offline"))
    parser.add_argument("--replot", action="store_true", help="only redraw the plots from --out's results.json")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ec.ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        return replot(out)

    policies = ec.parse_policies(args.policy)
    starts_file = ec.load_starts(args.starts)
    starts = starts_file["starts"]
    S = np.array([s["pose"] for s in starts])
    dataset = ec.ROOT / starts_file.get("dataset", ec.DATASET)
    episodes = load_dataset(dataset)

    splits = {name: ec.run_split(ckpt) for name, ckpt in policies.items()}
    first = next(iter(splits.values()))
    for name, sp in splits.items():
        if sorted(sp["training"]) != sorted(first["training"]):
            print(f"warning: {name} was trained on other demos; the goal is that of {next(iter(splits))}'s training demos")
    goal = ec.goal_of(episodes, first["training"])
    dtw_demos = [i for i in DTW_DEMOS if i < len(episodes)]
    for i in dtw_demos:
        if i in first["training"]:
            print(f"warning: demo {i} is a training demo of this run, not a validation one")

    rows, cells, dtw_rows, paths_out, puma_names, notes, box = {}, {}, {}, {}, [], {}, None
    for name, ckpt in policies.items():
        t0 = time.time()
        saved = load_policy(ckpt)
        b = Batched(saved)
        if b.puma:
            puma_names.append(name)
        if box is None:
            for step in saved["pipeline"].steps:
                if getattr(step, "method", None) == "minmax" and ec.FEATURE in getattr(step, "scale", {}):
                    box = {"centre": np.asarray(step.offset[ec.FEATURE][:3], float).tolist(),
                           "half_size": np.asarray(step.scale[ec.FEATURE][:3], float).tolist()}
        diff = check_against_course(b, S[:CHECK_STARTS])
        print(f"{name}: batched rollout vs the course's rollout(): max difference {diff:.1e}")
        if not diff < 1e-4:
            raise SystemExit(f"{name}: the batched rollout differs from the course's ({diff:.1e}); not evaluating")
        n_steps = int(round(args.duration / b.dt))

        # The grid's starts and the DTW demos' starts in one batch
        demo_S = np.array([episodes[i][ec.FEATURE][0] for i in dtw_demos]).reshape(-1, 7)
        P, L = b.run(np.vstack([S, demo_S]), n_steps)
        n_viol, n_out = violations(L, P, goal) if L is not None else (None, None)

        rows[name] = []
        for k, s in enumerate(starts):
            c = ec.convergence(P[k], goal, b.dt)
            outcome = "converged" if c["converged"] else "did not converge"
            rows[name].append({"start": s["id"], "cell": s["cell"], "cell_label": s["cell_label"], "outcome": outcome,
                               "success": c["converged"], **c,
                               **({"violation_steps": int(n_viol[k]), "outside_steps": int(n_out[k])}
                                  if n_viol is not None else {})})
        dtw_rows[name] = []
        for j, i in enumerate(dtw_demos):
            p = P[len(S) + j]
            c = ec.convergence(p, goal, b.dt)
            p = p[np.all(np.isfinite(p), axis=1)]
            p = p[:max(dtw_end(p, c, b.dt), 2)]
            dtw_rows[name].append({"demo": i, "converged": c["converged"], "convergence_time_s": c["convergence_time_s"],
                                   "dtw_m": ec.dtw(p, ec.bent_demo(episodes[i], goal)) if len(p) > 1 else None,
                                   "path": p[:, :3].tolist()})
        by_cell = {}
        for r in rows[name]:
            by_cell.setdefault(tuple(r["cell"]), []).append(r)
        cells[name] = [{"cell": list(c), "cell_label": rs[0]["cell_label"], **cell_summary(rs, b.puma)}
                       for c, rs in sorted(by_cell.items())]
        paths_out[name] = P[:len(S), ::PATH_EVERY].astype(np.float32)
        notes[name] = {"checkpoint": str(ckpt.relative_to(ec.ROOT)) if ckpt.is_relative_to(ec.ROOT) else str(ckpt),
                       "dt": b.dt, "rollout_check_max_diff": diff,
                       **({"latent_metric": b.metric_name} if b.puma else {}),
                       "overall": cell_summary(rows[name], b.puma), "seconds": round(time.time() - t0, 1)}
        o = notes[name]["overall"]
        print(f"{name}: converged {o['converged']:.1%}"
              + (f", violation free {o['violation_free']:.1%}" if b.puma else "") + f" ({notes[name]['seconds']} s)")

    # Outputs -----------------------------------------------------------------------------------------------------
    names = list(policies)
    dt = notes[names[0]]["dt"]
    results = {"dataset": str(dataset.relative_to(ec.ROOT)), "split": first, "goal": goal.tolist(),
               "sampled_box": box, "grid": starts_file["grid"], "policies": notes,
               "settings": {"duration_s": args.duration, "dt": dt * PATH_EVERY, "rollout_dt": dt,
                            "region_pos_cm": ec.REGION_POS_M * 100, "region_rot_deg": ec.REGION_ROT_DEG,
                            "still_speed_m_s": ec.STILL_SPEED_M_S, "still_speed_deg_s": ec.STILL_SPEED_DEG_S,
                            "still_s": ec.STILL_S, "violation_tol": VIOLATION_TOL, "starts": str(args.starts)},
               "starts": [{"id": s["id"], "pose": s["pose"].tolist(), "anchor_demo": s["anchor_demo"],
                           "q_start": s["q_left"], "distance_m": s["distance_m"], "rotation_deg": s["rotation_deg"],
                           "cell": s["cell"], "cell_label": s["cell_label"], "sim": s["sim"]} for s in starts],
               "cells": cells, "rollouts": rows,
               "dtw": dtw_rows}  # with each rollout's path, so --replot can redraw dtw.png
    (out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(out / "paths.npz", **paths_out)
    with open(out / "rollouts.csv", "w", newline="") as f:
        keys = ["policy", "start", "cell_label", "outcome", "converged", "convergence_time_s", "final_pos_error_m",
                "final_rot_error_deg", "violation_steps", "outside_steps"]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        for n in names:
            for r in rows[n]:
                w.writerow({"policy": n, **r})
    plot_heatmaps(out, names, cells, starts_file["grid"], puma_names)
    plot_convergence_time(out, names, rows, args.duration)
    plot_dtw(out, names, dtw_rows, episodes, goal)

    # summary.md
    def pct(x):
        return "-" if x is None else f"{x:.0%}"

    def pct1(x):  # the violation columns: one decimal, so 99.6% does not show as 100%
        return "-" if x is None else f"{x:.1%}"

    def sec(x):
        return "-" if x is None else f"{x:.1f}"

    lines = [f"# Offline evaluation\n",
             f"{len(starts)} starts ({args.starts.name}), {args.duration:g} s rollouts, goal = mean of the training demos' "
             f"last poses, region {ec.REGION_POS_M * 100:g} cm / {ec.REGION_ROT_DEG:g} deg.\n",
             "## Overall\n", "| Policy | Converged | Conv. time median / max (s) | Violation free | Mean violation rate | DTW demo "
             + " / ".join(map(str, dtw_demos)) + " (cm) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for n in names:
        o = notes[n]["overall"]
        d = " / ".join("-" if r["dtw_m"] is None else f"{r['dtw_m'] * 100:.1f}" for r in dtw_rows[n])
        lines.append(f"| {n} | {pct(o['converged'])} | {sec(o['convergence_time_median_s'])} / "
                     f"{sec(o['convergence_time_max_s'])} | {pct1(o.get('violation_free'))} | "
                     f"{pct1(o.get('violation_rate_mean'))} | {d} |")
    for n in names:
        lines += [f"\n## {n} per cell\n", "| Cell | Converged | Conv. time median / max (s) | Violation free | Mean violation rate |",
                  "| --- | --- | --- | --- | --- |"]
        for c in cells[n]:
            lines.append(f"| {c['cell_label']} | {pct(c['converged'])} | "
                         f"{sec(c['convergence_time_median_s'])} / {sec(c['convergence_time_max_s'])} | {pct1(c.get('violation_free'))} | "
                         f"{pct1(c.get('violation_rate_mean'))} |")
    lines += ["\n## Notes\n",
              "- Converged: inside the region and stopped (last 1 s under 2 mm/s and 0.5 deg/s). Convergence time: when it "
              "entered the region for good.",
              "- Violation rate (PUMA): share of starts with at least one step, outside the region, where the latent distance "
              f"to the latent goal grows by more than {VIOLATION_TOL:g} (" +
              ", ".join(f"{n}: {notes[n]['latent_metric']}" for n in puma_names) + ").",
              "- DTW: rollout from the demo's start, cut where it converged (or, if it did not, where it stopped moving), against the demo bent to the goal.",
              f"- Rollouts checked against the course's rollout() on {CHECK_STARTS} starts (max difference: " +
              ", ".join(f"{n} {notes[n]['rollout_check_max_diff']:.0e}" for n in names) + ")."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:5 + len(names)]))
    print(f"\nSaved {out}: summary.md, results.json, rollouts.csv, paths.npz, heatmaps.png, convergence_time.png, dtw.png")


if __name__ == "__main__":
    main()
