"""
Sensitivity analysis (METRICS.md, "Sensitivity analysis"): two PUMA variants (spherical, euclidean latent distance), one
parameter at a time from the base setting, 3 values each. Every run is trained with the course's train.py and evaluated
with eval_offline.py at its best.pt; the results are collected in one table.

The base setting is student/project.yaml (PUMA on the bent dataset) plus the defaults at the top of puma_policy.py.
Each run gets its own config (results/sweep/configs/<run>.yaml: project.yaml with its policy_name and the changed
setting under policy:), its own policy folder (policies/sweep_<run>/) and its own evaluation (results/sweep/<run>/).
Runs already trained or evaluated are skipped, so a stopped sweep goes on where it stopped.
    python student/tools/sweep.py --list            # the runs, and which are done
    python student/tools/sweep.py                   # train and evaluate every run not done yet (about 15 min a run)
    python student/tools/sweep.py --only euc_base   # these runs
    python student/tools/sweep.py --table           # only the table, from the runs evaluated so far
    python student/tools/sweep.py --parallel 2      # two runs at a time (the training loop keeps one CPU core busy and
                                                    # the GPU half idle): each run's output goes to results/sweep/logs/
    python student/tools/sweep.py --test --only sph_margin_0.01 euc_base --parallel 2   # 2-epoch check of the pipeline
                                                    # (policies/sweeptest_*, results/sweep_test/: delete them after)
Writes results/sweep/summary.md and summary.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "student" / "project.yaml"
OUT = ROOT / "results" / "sweep"
PYTHON = sys.executable
PREFIX = "sweep_"
TEST_EPOCHS = None  # --test: train this many epochs, in policies/sweeptest_* and results/sweep_test

# The base setting (puma_policy.py's defaults) and the values tried, one parameter at a time
BASE = {"triplet_margin": 1e-8, "stabilization_loss_weight": 1, "latent_space_dim": 300, "imitation_window_size": 15}
VALUES = {"triplet_margin": [1e-8, 1e-4, 1e-2],
          "stabilization_loss_weight": [0.1, 1, 10],
          "latent_space_dim": [6, 64, 300],
          "imitation_window_size": [5, 15, 30]}
VARIANTS = {"sph": "spherical", "euc": "euclidean"}
SHORT = {"triplet_margin": "margin", "stabilization_loss_weight": "stab", "latent_space_dim": "latent",
         "imitation_window_size": "window"}


def runs() -> list[dict]:
    """Every run: its name, variant, the parameter changed (None: the base) and its value."""
    out = []
    for v, triplet in VARIANTS.items():
        out.append({"name": f"{v}_base", "variant": triplet, "parameter": None, "value": None,
                    "settings": {"triplet_type": triplet}})
        for p, values in VALUES.items():
            for x in values:
                if x != BASE[p]:
                    out.append({"name": f"{v}_{SHORT[p]}_{x:g}", "variant": triplet, "parameter": p, "value": x,
                                "settings": {"triplet_type": triplet, p: x}})
    return out + EXTRA


# Follow-ups, after the sweep: the best spherical value of each parameter together, and where a small latent breaks
TUNED = {"triplet_margin": 1e-2, "stabilization_loss_weight": 10, "latent_space_dim": 64, "imitation_window_size": 15}
EXTRA = [{"name": "sph_tuned", "variant": "spherical", "parameter": "tuned", "value": None,
          "settings": {"triplet_type": "spherical", **TUNED}}]
EXTRA += [{"name": f"sph_latent_{n}", "variant": "spherical", "parameter": "latent_space_dim", "value": n,
           "settings": {"triplet_type": "spherical", "latent_space_dim": n}} for n in (7, 8, 12, 16, 32)]
# Latent 7 again with another seed: did it fail by chance? ("training": settings merged into the config's training:)
EXTRA += [{"name": "sph_latent_7_seed1", "variant": "spherical", "parameter": "latent_space_dim (seed 1)", "value": 7,
           "settings": {"triplet_type": "spherical", "latent_space_dim": 7}, "training": {"seed": 1}}]
# State-sized latents without the decoder's LayerNorm (which removes 2 DOF): 7 numbers on the sphere, 6 in Euclidean space
EXTRA += [{"name": "sph_latent_7_nonorm", "variant": "spherical", "parameter": "latent_space_dim (no decoder norm)",
           "value": 7, "settings": {"triplet_type": "spherical", "latent_space_dim": 7, "decoder_input_norm": False}},
          {"name": "euc_latent_6_nonorm", "variant": "euclidean", "parameter": "latent_space_dim (no decoder norm)",
           "value": 6, "settings": {"triplet_type": "euclidean", "latent_space_dim": 6, "decoder_input_norm": False}}]


# The spherical base is the PUMA run trained with project.yaml as it is: reused, not trained again
REUSE = {"sph_base": "policy_puma_bent"}


def folder(run: dict) -> Path:
    if TEST_EPOCHS is None and run["name"] in REUSE:
        return ROOT / "policies" / REUSE[run["name"]]
    return ROOT / "policies" / f"{PREFIX}{run['name']}"


def trained(run: dict) -> bool:
    return (folder(run) / "evaluation.json").exists()  # train.py writes it last


def evaluated(run: dict) -> bool:
    return (OUT / run["name"] / "results.json").exists()


def write_config(run: dict) -> Path:
    """project.yaml with the run's policy_name and settings (as written, so {policy_name} stays a placeholder)."""
    config = yaml.safe_load(PROJECT.read_text())
    config["policy_name"] = folder(run).name
    config["policy"] = {**config["policy"], **run["settings"]}
    if folder(run).exists():  # a run stopped half-way: train.py would otherwise write to <name>_2
        config["overwrite"] = True
    config["training"] = {**config["training"], **run.get("training", {})}
    if TEST_EPOCHS is not None:
        config["training"] = {**config["training"], "epochs": TEST_EPOCHS}
    path = OUT / "configs" / f"{run['name']}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def check_project():
    config = yaml.safe_load(PROJECT.read_text())
    if not str(config["policy"]["type"]).startswith("student/puma_policy.py"):
        raise SystemExit(f"{PROJECT.relative_to(ROOT)} must be the PUMA setup (puma_policy.py reads its dataset from it)")
    if not str(config["dataset"]).rstrip("/").endswith("_bent"):
        print(f"warning: {PROJECT.relative_to(ROOT)} trains on {config['dataset']}, not the bent dataset")


def command(args: list[str], log: Path | None):
    """Run a command from project/: on screen, or into a log file."""
    if log is None:
        subprocess.run(args, cwd=ROOT, check=True)
        return
    with open(log, "a") as f:
        subprocess.run(args, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)


def train(run: dict, log: Path | None = None):
    print(f"=== {run['name']}: training ({run['settings']})", flush=True)
    command([PYTHON, "scripts/train.py", str(write_config(run))], log)


def evaluate(run: dict, log: Path | None = None):
    print(f"=== {run['name']}: offline evaluation", flush=True)
    command([PYTHON, "student/tools/eval_offline.py", "--policy",
             f"{run['name']}={folder(run).relative_to(ROOT)}/checkpoints/best.pt",
             "--out", str((OUT / run["name"]).relative_to(ROOT))], log)


def do(run: dict, log: Path | None = None):
    if not trained(run):
        train(run, log)
    if not evaluated(run):
        evaluate(run, log)


def epoch_of(run: dict) -> str:
    """The training's progress, from the checkpoints saved so far (every checkpoint_every epochs)."""
    epochs = [int(p.stem[6:]) for p in (folder(run) / "checkpoints").glob("epoch_*.pt")] if folder(run).exists() else []
    return f"epoch {max(epochs)}" if epochs else "starting"


def run_parallel(todo: list[dict], n: int):
    """n runs at a time, each in its own thread (train, then evaluate), its output in results/sweep/logs/<run>.log;
    a status line every minute."""
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    queue, active, failed, done = list(todo), {}, [], []

    def worker(run):
        try:
            do(run, logs / f"{run['name']}.log")
            done.append(run["name"])
        except subprocess.CalledProcessError:
            failed.append(run["name"])
            print(f"!!! {run['name']} failed: see {logs / (run['name'] + '.log')}", flush=True)

    last = 0.0
    while queue or active:
        for name in [k for k, t in active.items() if not t.is_alive()]:
            del active[name]
        while queue and len(active) < n:
            run = queue.pop(0)
            active[run["name"]] = (t := threading.Thread(target=worker, args=(run,), daemon=True))
            t.start()
        if time.time() - last > 60 and active:
            last = time.time()
            status = ", ".join(f"{k} ({epoch_of(r) if not trained(r) else 'evaluating'})"
                               for k, r in ((k, next(x for x in todo if x["name"] == k)) for k in active))
            print(f"[{time.strftime('%H:%M')}] running: {status} | done {len(done)}, failed {len(failed)}, "
                  f"waiting {len(queue)}", flush=True)
        time.sleep(2)
    if failed:
        print(f"Failed runs: {failed} (run the sweep again to retry them)")


def table(all_runs: list[dict]):
    """One row per evaluated run: the METRICS offline metrics."""
    rows = []
    for run in all_runs:
        if not evaluated(run):
            continue
        res = json.loads((OUT / run["name"] / "results.json").read_text())
        o = res["policies"][run["name"]]["overall"]
        dtw = [r["dtw_m"] for r in res["dtw"][run["name"]] if r["dtw_m"] is not None]
        rows.append({"run": run["name"], "variant": run["variant"], "parameter": run["parameter"] or "base",
                     "value": "" if run["value"] is None else f"{run['value']:g}",
                     "converged": o["converged"], "convergence_time_median_s": o["convergence_time_median_s"],
                     "convergence_time_max_s": o["convergence_time_max_s"], "violation_free": o.get("violation_free"),
                     "violation_rate_mean": o.get("violation_rate_mean"),
                     "dtw_mean_cm": sum(dtw) / len(dtw) * 100 if dtw else None})
    if not rows:
        print("No run evaluated yet")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fmt = lambda x, f: "-" if x is None else format(x, f)  # noqa: E731
    lines = ["# Sensitivity analysis (offline, 1000 starts)\n",
             "| Variant | Parameter | Value | Converged | Conv. time median / max (s) | Violation free | Mean violation rate | DTW mean (cm) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['parameter']} | {r['value']} | {fmt(r['converged'], '.0%')} | "
                     f"{fmt(r['convergence_time_median_s'], '.1f')} / {fmt(r['convergence_time_max_s'], '.1f')} | "
                     f"{fmt(r['violation_free'], '.0%')} | {fmt(r['violation_rate_mean'], '.1%')} | {fmt(r['dtw_mean_cm'], '.1f')} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {OUT / 'summary.md'}, {OUT / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="run names (see --list)")
    parser.add_argument("--list", action="store_true", help="list the runs and which are done")
    parser.add_argument("--table", action="store_true", help="only write the table")
    parser.add_argument("--parallel", type=int, default=1, help="runs at a time (output into results/sweep/logs/)")
    parser.add_argument("--test", action="store_true", help="2 epochs per run, in policies/sweeptest_* and results/sweep_test")
    args = parser.parse_args()
    if args.test:
        global PREFIX, OUT, TEST_EPOCHS
        PREFIX, OUT, TEST_EPOCHS = "sweeptest_", ROOT / "results" / "sweep_test", 2
    all_runs = runs()
    chosen = [r for r in all_runs if not args.only or r["name"] in args.only]
    if args.only and len(chosen) != len(args.only):
        raise SystemExit(f"Unknown runs: {sorted(set(args.only) - {r['name'] for r in all_runs})}")
    if args.list:
        for r in all_runs:
            print(f"{r['name']:22s} trained: {'yes' if trained(r) else 'no ':3s}  evaluated: {'yes' if evaluated(r) else 'no'}")
        return
    if not args.table:
        check_project()
        todo = [r for r in chosen if not (trained(r) and evaluated(r))]
        if args.parallel > 1:
            run_parallel(todo, args.parallel)
        else:
            for r in todo:
                do(r)
    table(all_runs)


if __name__ == "__main__":
    main()
