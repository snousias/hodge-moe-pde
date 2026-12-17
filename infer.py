#!/usr/bin/env python
"""Predict the flow fields of one or more airfoil meshes with a HodgeMoE checkpoint.

    python infer.py --variant v_fixed --test_index 45 --plot          # a bundled test mesh
    python infer.py --variant v_fixed --test_split --out runs/infer_all # all 200 test meshes
    python infer.py --variant vef_learnable --input my_mesh.npz --plot  # your own mesh
    python infer.py --variant vef_learnable --input folder_of_meshes/

Input format (one .npz per mesh, the format of data/processed_augmented/):
    pos    (N, 2)  float   vertex coordinates, chord-normalised
    faces  (F, 3)  int     triangles
    x_feat (N, 5)  float   inlet velocity u_in, v_in (m/s), distance to the airfoil, wall normal n_x, n_y
                           (zero away from the wall)
    wall   (N,)    bool    vertices of the near-wall band
    y      (N, 4)  float   optional reference fields u_x, u_y, p, nu_t; if present, errors are reported

Output, per mesh, <out>/<name>.npz:
    pos, faces, wall, y_pred (N, 4) [u_x m/s, u_y m/s, p m^2/s^2, nu_t m^2/s] in physical units,
    gate (N, K) the Hodge controller's expert weights, and y_true if the input had `y`.
With --plot also <out>/<name>.png (fields, and reference and error when `y` is given).

Geometry operators (incidence matrices, neighbourhoods) are computed on first use and cached:
bundled test meshes use data/cache/test_geo, other meshes <out>/geo_cache.
"""
import argparse
import glob
import json
import os
import re
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bootstrap as B  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--variant", default=None)
ap.add_argument("--config", default=None)
ap.add_argument("--ckpt", default=None)
ap.add_argument("--stats", default=None)
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--input", nargs="+", help=".npz mesh files or folders of them")
src.add_argument("--test_index", type=int, nargs="+", help="positions in the official test split (0-199)")
src.add_argument("--test_name", nargs="+", help="AirFRANS case names from the test split")
src.add_argument("--test_split", action="store_true", help="all 200 test meshes")
ap.add_argument("--out", default=None, help="output folder (default runs/infer_<variant>)")
ap.add_argument("--plot", action="store_true", help="save a figure per mesh")
ap.add_argument("--device", default=None, help="cuda or cpu (default: the config's device)")
a = ap.parse_args()

name, entry, cfg_path, ckpt, stats = B.resolve(a.variant, a.config, a.ckpt, a.stats)
out = os.path.abspath(a.out or os.path.join(B.ROOT, "runs", f"infer_{name}"))
inputs = []
for p in (a.input or []):
    p = os.path.abspath(p)
    inputs += sorted(glob.glob(os.path.join(p, "*.npz"))) if os.path.isdir(p) else [p]
os.makedirs(out, exist_ok=True)

B.setup()
B.to_root()
B.check_imports(verbose=False)
_test_mode = bool(a.test_split or a.test_index or a.test_name)
B.check_data(cfg_path, checkpoint=ckpt, pool=_test_mode, test_geo=_test_mode)

import toml  # noqa: E402
import torch  # noqa: E402
from data.dataset import AirfransV39Dataset, redim_targets, uinf  # noqa: E402
from mesh_opformer.dataset import collate_batch_pde_fn  # noqa: E402
from arch.model import build_v57_gated_hodge_vef_model  # noqa: E402

cfg = toml.load(cfg_path)
dcfg = cfg["dataset"]
pool = dcfg["data_root"]
split = json.load(open(dcfg["official_split_json"]))
test_names = [os.path.splitext(b)[0] for b in split["test"]
              if os.path.isfile(os.path.join(pool, os.path.splitext(b)[0] + "__s0.npz"))]

# (case name, pool folder, npz path, cache folder, has reference fields)
jobs = []
if a.test_split or a.test_index or a.test_name:
    sel = test_names if a.test_split else (
        [test_names[i] for i in a.test_index] if a.test_index else list(a.test_name))
    for n in sel:
        if n not in test_names:
            raise SystemExit(f"{n} is not a test case with a bundled mesh")
        jobs.append((n, pool, os.path.join(pool, n + "__s0.npz"), dcfg["test"]["kw"]["cache_dir"], True))
else:
    tmp = tempfile.mkdtemp(prefix="hodgemoe_infer_")
    for p in inputs:
        stem = re.sub(r"__s\d+$", "", os.path.splitext(os.path.basename(p))[0])
        z = dict(np.load(p))
        for k in ("pos", "faces", "x_feat", "wall"):
            if k not in z:
                raise SystemExit(f"{p}: missing array '{k}' (see the input format in infer.py --help)")
        has_y = "y" in z
        if not has_y:                      # targets only feed training-side terms; the model never reads them
            z["y"] = np.zeros((z["pos"].shape[0], 4), dtype="float32")
        d = os.path.join(tmp, stem)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, stem + "__s0.npz"), **z)
        jobs.append((stem, d, p, os.path.join(out, "geo_cache"), has_y))

st = np.load(stats)
tm, ts = st["target_mean"], st["target_std"]
device = a.device or ("cuda" if cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available() else "cpu")
model = build_v57_gated_hodge_vef_model(**cfg["train"]["model"]).to(device)
ck = torch.load(ckpt, map_location=device, weights_only=False)
model.load_state_dict(ck["state"] if "state" in ck else ck["model_state_dict"])
model.eval()
C = int(cfg["train"]["model"]["out_channels"])
print(f"[infer] variant {name}, checkpoint {os.path.relpath(ckpt, B.ROOT)}, "
      f"{sum(p.numel() for p in model.parameters()):,} parameters, {len(jobs)} mesh(es), device {device}", flush=True)

FIELDS = ["u_x", "u_y", "p", "nu_t"]
summary = []
for case, pdir, src_path, cache, has_y in jobs:
    ds = AirfransV39Dataset(
        [case], pdir, K=dcfg.get("pool_K", 8), train_augment=False,
        feature_cols=dcfg.get("feature_cols"), target_cols=dcfg.get("target_cols"),
        feat_mean=st["feat_mean"], feat_std=st["feat_std"], target_mean=tm, target_std=ts,
        extract_kw=dcfg["test"]["kw"]["extract_kw"], cache_dir=cache, use_bc_injection=True)
    tensors, target = collate_batch_pde_fn([ds[0]])
    with torch.no_grad():
        pred = model(*[t.to(device) for t in tensors], mask=None)[0].float().cpu().numpy()
    z = np.load(os.path.join(pdir, case + "__s0.npz"))
    U = uinf(z["x_feat"])
    y_pred = redim_targets(pred * ts + tm, U)
    rec = dict(pos=z["pos"], faces=z["faces"], wall=z["wall"].astype(bool), y_pred=y_pred,
               gate=model.aux["gate"][0].float().cpu().numpy(), name=case, source=src_path)
    line = f"{case}  N={z['pos'].shape[0]}"
    if has_y:
        y_true = z["y"][:, :C].astype("float64")
        rec["y_true"] = y_true
        rel = np.linalg.norm(y_pred - y_true, axis=0) / np.linalg.norm(y_true, axis=0)
        summary.append(dict(case=case, rel_l2=float(rel.mean()), **{f"rel_l2_{f}": float(r) for f, r in zip(FIELDS, rel)}))
        line += f"  rel-L2 {rel.mean():.4f}  (" + ", ".join(f"{f} {r:.4f}" for f, r in zip(FIELDS, rel)) + ")"
    np.savez_compressed(os.path.join(out, case + ".npz"), **rec)
    print(line, flush=True)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.tri as mtri
        tri = mtri.Triangulation(z["pos"][:, 0], z["pos"][:, 1], z["faces"])
        cols = 3 if has_y else 1
        fig, axes = plt.subplots(4, cols, figsize=(5.2 * cols, 10), squeeze=False)
        for c, f in enumerate(FIELDS):
            ref = rec["y_true"][:, c] if has_y else y_pred[:, c]
            lo, hi = np.percentile(ref, [0.5, 99.5])
            panels = [(y_pred[:, c], "prediction", "RdBu_r", lo, hi)]
            if has_y:
                e = y_pred[:, c] - rec["y_true"][:, c]; m = np.percentile(np.abs(e), 99)
                panels = [(rec["y_true"][:, c], "reference", "RdBu_r", lo, hi)] + panels + \
                         [(e, "prediction - reference", "RdBu_r", -m, m)]
            for j, (val, ttl, cmap, vmin, vmax) in enumerate(panels):
                ax = axes[c, j]
                im = ax.tripcolor(tri, np.clip(val, vmin, vmax), cmap=cmap, vmin=vmin, vmax=vmax, shading="gouraud")
                ax.set_xlim(-0.3, 1.8); ax.set_ylim(-0.45, 0.45); ax.set_aspect("equal"); ax.set_axis_off()
                ax.set_title(f"{f}: {ttl}", fontsize=9)
                fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f"{case} ({name})", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, case + ".png"), dpi=110)
        plt.close(fig)

if summary:
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"[infer] mean rel-L2 over {len(summary)} mesh(es): {np.mean([s['rel_l2'] for s in summary]):.4f}")
print(f"[infer] wrote {len(jobs)} prediction(s) to {out}")
