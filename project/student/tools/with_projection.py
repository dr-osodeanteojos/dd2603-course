"""A copy of a checkpoint with prediction-time settings changed (no retraining). --alpha: PUMA switches its projection
on; sNMODE replaces its exp_stability_rate (V stays as trained). --published (sNMODE): its three fixes off.

    python student/tools/with_projection.py policies/sweep_sph_tuned/checkpoints/best.pt --alpha 0.5
    -> policies/sweep_sph_tuned/checkpoints/best_proj_a0.5.pt (usable by eval_offline, eval_sim, run_policy)
    python student/tools/with_projection.py policies/policy_snmode_bent_a1/checkpoints/epoch_1000.pt --published
    -> policies/policy_snmode_bent_a1/checkpoints/epoch_1000_published.pt
"""
import argparse
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--alpha", type=float, help="decay rate (1/s): dV/dt <= -alpha V")
parser.add_argument("--published", action="store_true", help="sNMODE as published: no safeguard, V not sign-invariant, floor 1e-6")
args = parser.parse_args()

saved = torch.load(args.checkpoint, weights_only=False)
kind = str(saved["policy_config"].get("type", ""))
if args.alpha is None and not args.published:
    raise SystemExit("Give --alpha and/or --published")
if args.published and not kind.startswith("student/snmode_policy.py"):
    raise SystemExit("--published is for sNMODE checkpoints")
if kind.startswith("student/puma_policy.py"):
    saved["policy_config"]["projection_alpha"] = args.alpha
elif kind.startswith("student/snmode_policy.py"):
    if args.alpha is not None:
        saved["policy_config"]["exp_stability_rate"] = args.alpha
    if args.published:
        saved["policy_config"].update(discrete_safeguard=False, sign_invariant_v=False, projection_floor=1e-6)
else:
    raise SystemExit("Not a PUMA or sNMODE checkpoint")
suffix = (f"_proj_a{args.alpha:g}" if args.alpha is not None else "") + ("_published" if args.published else "")
out = args.checkpoint.with_name(f"{args.checkpoint.stem}{suffix}.pt")
torch.save(saved, out)
print(f"Saved {out}")
