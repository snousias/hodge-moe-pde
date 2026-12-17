#!/usr/bin/env python
"""Stage 2: build the mesh pool data/processed_augmented/ from the stage-1 .pth files.

    python scripts/generate_dataset/02_generate_pool.py --graphs data/_build/graphs --out data/_build/processed_augmented
    python scripts/generate_dataset/02_generate_pool.py ... --names <case> --k 0 1 10     # selected meshes only

For every simulation, meshes __s0 to __s7; for training simulations also __s8 to __s15. Mesh k of a
simulation is an anisotropic boundary-layer triangle mesh (gmsh, about 4,900 vertices, airfoil carved out;
v16_mesh.py) with jittered sizing parameters drawn from a generator seeded by crc32(name) ^ (k + 1):
    hfar   = 0.13 * (1 + U(-0.08, 0.08))      far-field element size
    n_poly = 220 + randint(-30, 30)           points on the resampled airfoil outline
The raw fields are interpolated onto the mesh vertices (interpolate_fields.py: linear, nearest-neighbour
where outside the hull). Output <out>/<name>__s<k>.npz with pos, faces, x_feat, y, wall, method, bl_thick.

The training code reads, per training simulation, the first 8 files in lexicographic order
(__s0, __s1, __s10 ... __s15) and, per test simulation, __s0. --used_only writes only those.

Merged from the original gen_v18_3_dataset.py (__s0-__s7, all simulations) and gen_v18_4_extra.py
(__s8-__s15, training simulations); the per-mesh code is unchanged. Existing files are skipped.
Needs: gmsh, shapely, torch_geometric (to read the .pth files) and the installed mesh_opformer package.
"""
import os, sys, time, zlib, json, argparse, traceback
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from v16_mesh import build_v16_mesh                                      # noqa: E402
from interpolate_fields import interpolate_fields                        # noqa: E402
try:
    from mesh_opformer.dataset.dataset_airfrans import load_airfrans_graph   # noqa: E402
except ImportError as e:
    raise SystemExit(f"{e}\ninstall the packages of third_party/ first (see 'Installation' in README.md):\n"
                     "  pip install -e third_party/mesh_sim -e third_party/mesh_opformer -e third_party/mesh_opformer_geodesic")


def mesh_one(name, k, pos, x, y, outp):
    rng = np.random.default_rng(zlib.crc32(name.encode()) ^ (k + 1))
    hfar = 0.13 * (1.0 + rng.uniform(-0.08, 0.08))
    n_poly = int(220 + rng.integers(-30, 31))
    V, F, wall_v, info = build_v16_mesh(pos, x[:, 2], hfar=hfar, n_poly=n_poly)
    xf = interpolate_fields(pos, x[:, :5], V)
    yv = interpolate_fields(pos, y[:, :4], V)
    np.savez_compressed(outp, pos=V.astype("float32"), faces=F.astype("int32"),
                        x_feat=xf.astype("float32"), y=yv.astype("float32"),
                        wall=wall_v.astype("bool"), method=info["method"],
                        bl_thick=(np.nan if info["bl_thick"] is None else info["bl_thick"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graphs", default="data/_build/graphs", help="stage-1 output folder (<name>.pth)")
    ap.add_argument("--split", default="data/airfrans_official_split.json")
    ap.add_argument("--out", default="data/_build/processed_augmented")
    ap.add_argument("--names", nargs="*", default=None, help="only these simulations")
    ap.add_argument("--k", type=int, nargs="*", default=None, help="only these mesh indices")
    ap.add_argument("--used_only", action="store_true", help="only the meshes the training code reads")
    ap.add_argument("--start", type=int, default=0, help="shard: first simulation (sorted by name)")
    ap.add_argument("--end", type=int, default=0, help="shard: last simulation, exclusive (0 = all)")
    args = ap.parse_args()

    split = json.load(open(args.split))
    train = {os.path.splitext(b)[0] for b in split["train"]}
    names = sorted(os.path.splitext(f)[0] for f in os.listdir(args.graphs) if f.endswith(".pth"))
    if args.names:
        names = [n for n in names if n in set(args.names)]
    names = names[args.start:(args.end or len(names))]
    os.makedirs(args.out, exist_ok=True)

    def ks(name):
        full = list(range(16)) if name in train else list(range(8))
        if args.used_only:
            full = sorted(full, key=lambda k: f"__s{k}.npz")[:8] if name in train else [0]
        return [k for k in full if args.k is None or k in args.k]

    print(f"mesh pool: {len(names)} simulations -> {args.out}", flush=True)
    t0 = time.time(); ok = skip = fail = 0
    for i, name in enumerate(names):
        pos = x = y = None
        for k in ks(name):
            outp = os.path.join(args.out, f"{name}__s{k}.npz")
            if os.path.isfile(outp):
                skip += 1; continue
            try:
                if pos is None:
                    pos, x, y = load_airfrans_graph(os.path.join(args.graphs, name + ".pth"))
                mesh_one(name, k, pos, x, y, outp)
                ok += 1
            except Exception:
                fail += 1
                print(f"  FAIL {name}__s{k}\n{traceback.format_exc()}", flush=True)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  [{i+1}/{len(names)}] ok={ok} skip={skip} fail={fail}  {(ok + fail) / max(el, 1e-9):.2f} mesh/s",
                  flush=True)
    print(f"DONE ok={ok} skip={skip} fail={fail}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
