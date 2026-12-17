#!/usr/bin/env python
"""Train a HodgeMoE model.

    python train.py --variant vef_fixed                       # out: runs/train_vef_fixed/
    python train.py --config configs/my.toml --out runs/my_run
    python train.py --variant vef_fixed --resume runs/train_vef_fixed/<checkpoint>.pth

--variant selects a configuration from variants.toml (v_fixed, v_learnable, vef_fixed, vef_learnable).
--config overrides it. Checkpoints, normalisation statistics and train.log-style console output go to
--out. --resume continues a run from a checkpoint with its optimizer and scheduler state; the
normalisation statistics are read from the checkpoint's folder (or --stats).

The training loop is `source/training/loop.py`.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap as B  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--variant", default=None, help="name in variants.toml (default: the registry default)")
ap.add_argument("--config", default=None, help="TOML configuration (overrides --variant)")
ap.add_argument("--out", default=None, help="output folder (default runs/train_<variant>)")
ap.add_argument("--resume", default=None, help="checkpoint to resume from")
ap.add_argument("--stats", default=None, help="normalisation statistics to reuse (skips recomputation)")
a = ap.parse_args()

name, _, cfg, _, _ = B.resolve(a.variant, a.config)
out = os.path.abspath(a.out or os.path.join(B.ROOT, "runs", f"train_{name if not a.config else 'custom'}"))
stats = os.path.abspath(a.stats) if a.stats else None
if a.resume and not stats:
    stats = os.path.join(os.path.dirname(os.path.abspath(a.resume)), "airfrans_norm_stats.npz")
os.makedirs(out, exist_ok=True)

B.setup()
B.to_root()
B.check_imports()
B.check_data(cfg)

argv = ["train.py", "--cfg_path", cfg, "--out", out + os.sep]
if a.resume:
    argv += ["--resume_ckpt", os.path.abspath(a.resume), "--continue_schedule"]
if stats:
    argv += ["--stats_path", stats]
print(f"[train] config {cfg}\n[train] output {out}", flush=True)
sys.argv = argv

from training.loop import main  # noqa: E402

main()
