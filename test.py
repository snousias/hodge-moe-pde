#!/usr/bin/env python
"""Evaluate a HodgeMoE checkpoint on the 200 official AirFRANS test meshes.

    python test.py --variant vef_fixed                     # released checkpoint, out: runs/test_vef_fixed/
    python test.py --variant vef_fixed --ckpt runs/train_vef_fixed/<checkpoint>.pth --out runs/test_mine
    python test.py --variant v_fixed --n_qual 6            # also save field/error figures of 6 test cases

Metrics (physical units, per mesh, averaged over the 200 meshes):
    rel_l2            mean over u_x, u_y, p, nu_t of ||y_hat - y|| / ||y||           (headline)
    r2                coefficient of determination, mean over the four fields
    volume, surf      AirFRANS normalised MSE over interior / wall vertices, mean over the fields
    cl_rel_l2, rho_l  relative L2 error and Spearman rank correlation of the lift coefficient,
                      integrated from the wall pressure on each mesh

Writes <out>/fields/ (evaluation/fields.py), <out>/lift/ (evaluation/lift.py), <out>/metrics.json and,
for the released checkpoint of a variant, a comparison with the reference metrics in variants.toml.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap as B  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--variant", default=None)
ap.add_argument("--config", default=None)
ap.add_argument("--ckpt", default=None, help="checkpoint (default: the variant's released checkpoint)")
ap.add_argument("--stats", default=None, help="normalisation statistics (default: checkpoints/norm_stats.npz)")
ap.add_argument("--out", default=None, help="output folder (default runs/test_<variant>)")
ap.add_argument("--n_qual", type=int, default=0, help="number of test cases to plot")
ap.add_argument("--skip_lift", action="store_true", help="field metrics only")
ap.add_argument("--validate_lift", type=int, default=0,
                help="cross-check the true mesh C_L of the first N test cases against the airfrans library on the raw simulations in data/raw/")
a = ap.parse_args()

name, entry, cfg, ckpt, stats = B.resolve(a.variant, a.config, a.ckpt, a.stats)
out = os.path.abspath(a.out or os.path.join(B.ROOT, "runs", f"test_{name}"))
released = a.ckpt is None and a.config is None
os.makedirs(out, exist_ok=True)

B.setup()
B.to_root()
B.check_imports()
B.check_data(cfg, checkpoint=ckpt, test_geo=True)
print(f"[test] variant {name}\n[test] config {cfg}\n[test] checkpoint {ckpt}\n[test] output {out}", flush=True)

FIELDS = ["u_x", "u_y", "p", "nu_t"]
sys.argv = ["fields", "--cfg_path", cfg, "--ckpt", ckpt, "--stats", stats,
            "--out", os.path.join(out, "fields"), "--n_qual", str(a.n_qual)]
from evaluation.fields import main as fields_main  # noqa: E402
fields_main()
tm = np.load(os.path.join(out, "fields", "test_metrics.npz"))
per = tm["metrics"]                      # (cases, fields, [mse, mae, rmse, r2, l2rel, l2rel_c])
res = {"variant": name, "config": os.path.relpath(cfg, B.ROOT), "checkpoint": os.path.relpath(ckpt, B.ROOT),
       "n_cases": int(per.shape[0]),
       "rel_l2": float(per[:, :, 4].mean(axis=0).mean()),
       "rel_l2_per_field": dict(zip(FIELDS, map(float, per[:, :, 4].mean(axis=0)))),
       "r2": float(per[:, :, 3].mean()),
       "volume": float(np.mean(tm["vol_mse"])), "surf": float(np.mean(tm["surf_mse"]))}

if not a.skip_lift:
    sys.argv = ["lift", "--cfg_path", cfg, "--ckpt", ckpt, "--stats", stats, "--out", os.path.join(out, "lift"),
                "--validate", str(a.validate_lift)]
    from evaluation.lift import main as lift_main  # noqa: E402
    lift_main()
    cl = np.load(os.path.join(out, "lift", "cl_native.npz"))
    res.update(cl_rel_l2=float(cl["relL2"]), rho_l=float(cl["rho_L"]))

json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=2)
print("\n[test] metrics:", json.dumps(res, indent=2))

if released and "expect" in entry:
    ex, tol = entry["expect"], float(entry["expect"].get("tol", 0.02))
    rows, ok_all = [], True
    for k in ("rel_l2", "volume", "surf", "cl_rel_l2"):
        if k in res:
            ok = abs(res[k] - ex[k]) <= tol * ex[k] + 0.5e-4 * (k in ("rel_l2", "cl_rel_l2"))
            rows.append((k, ex[k], res[k], ok)); ok_all &= ok
    for k in ("r2", "rho_l"):            # compare deficits 1 - x; references are rounded to 4-5 digits
        if k in res:
            ok = abs((1 - res[k]) - (1 - ex[k])) <= 0.15 * (1 - ex[k]) + 5e-5
            rows.append((k, ex[k], res[k], ok)); ok_all &= ok
    for f, e in zip(FIELDS, ex["rel_l2_per_field"]):
        ok = abs(res["rel_l2_per_field"][f] - e) <= tol * e + 0.5e-4
        rows.append((f"rel_l2[{f}]", e, res["rel_l2_per_field"][f], ok)); ok_all &= ok
    lines = [f"Reference check, variant {name} ({entry['checkpoint']})", "",
             "| metric | reference | measured | within tolerance |", "|---|---:|---:|---|"]
    lines += [f"| {k} | {e:.5g} | {m:.5g} | {'yes' if ok else 'NO'} |" for k, e, m, ok in rows]
    lines += ["", "RESULT: " + ("PASS" if ok_all else "FAIL")]
    open(os.path.join(out, "reference_check.md"), "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    sys.exit(0 if ok_all else 1)
