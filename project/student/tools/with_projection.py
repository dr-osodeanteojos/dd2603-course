"""A copy of a PUMA checkpoint with the hard-constraint projection switched on (no retraining: it only acts in predict).

    python student/tools/with_projection.py policies/sweep_sph_tuned/checkpoints/best.pt --alpha 0.5
    -> policies/sweep_sph_tuned/checkpoints/best_proj_a0.5.pt (usable by eval_offline, eval_sim, run_policy)
"""
import argparse
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--alpha", type=float, required=True, help="decay rate (1/s): dV/dt <= -alpha V")
args = parser.parse_args()

saved = torch.load(args.checkpoint, weights_only=False)
if not str(saved["policy_config"].get("type", "")).startswith("student/puma_policy.py"):
    raise SystemExit("Not a PUMA checkpoint")
saved["policy_config"]["projection_alpha"] = args.alpha
out = args.checkpoint.with_name(f"{args.checkpoint.stem}_proj_a{args.alpha:g}.pt")
torch.save(saved, out)
print(f"Saved {out}")
