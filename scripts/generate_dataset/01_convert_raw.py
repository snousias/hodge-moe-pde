#!/usr/bin/env python
"""Stage 1: convert the raw AirFRANS simulations into one .pth file per simulation.

    python scripts/generate_dataset/01_convert_raw.py --out data/_build/graphs      # raw data in data/raw/

The raw AirFRANS folder (--afroot, default data/raw, bundled) holds manifest.json and one folder per simulation (<name>_internal.vtu,
<name>_aerofoil.vtp, <name>_freestream.vtp), as distributed by AirFRANS (airfrans.dataset.download).
Each output <out>/<name>.pth is a torch_geometric Data object with, in physical units,
    pos (N, 2)  node positions
    x   (N, 5)  inlet velocity u_in, v_in, signed distance to the airfoil, wall normal n_x, n_y
    y   (N, 4)  velocity u, v, kinematic pressure p, turbulent viscosity nu_t
and --split receives the official split (train and test lists) of --task.

Copied from the original convert_official_to_graphs.py; the only changes are the import set-up and the
default paths. Existing output files are skipped. Needs: airfrans, torch_geometric, tqdm.
"""
import os, sys, json, argparse
import numpy as np
import torch


def build_data(sim):
    from torch_geometric.data import Data
    pos = sim.position.astype("float32")                       # (N,2)
    x = np.concatenate([sim.input_velocity, sim.sdf, sim.normals], axis=-1).astype("float32")  # (N,5)
    y = np.concatenate([sim.velocity, sim.pressure, sim.nu_t], axis=-1).astype("float32")       # (N,4)
    return Data(pos=torch.from_numpy(pos), x=torch.from_numpy(x), y=torch.from_numpy(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--afroot", default="data/raw", help="raw AirFRANS folder (contains manifest.json)")
    ap.add_argument("--out", default="data/_build/graphs", help="output folder for <name>.pth")
    ap.add_argument("--split", default="data/_build/airfrans_official_split.json", help="split JSON to write")
    ap.add_argument("--task", default="full")
    ap.add_argument("--names", nargs="*", default=None, help="convert only these simulations")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    import airfrans as af
    from tqdm import tqdm

    outdir = args.out
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(args.afroot, "manifest.json")) as f:
        manifest = json.load(f)
    train_names = manifest[f"{args.task}_train"]
    test_names = manifest[f"{args.task}_test"]
    all_names = train_names + test_names
    todo = list(args.names) if args.names else all_names
    if args.limit:
        todo = todo[:args.limit]

    bad = []
    for name in tqdm(todo, desc="Converting sims"):
        out_path = os.path.join(outdir, name + ".pth")
        if os.path.exists(out_path):
            continue
        try:
            sim = af.Simulation(root=args.afroot, name=name)
            # sanity: surface (U[:,0]==0) nodes must have ~0 sdf
            ns = int(sim.surface.sum())
            sdf_surf = float(np.abs(sim.sdf[sim.surface]).max()) if ns else 0.0
            data = build_data(sim)
            torch.save(data, out_path)
            if sdf_surf > 1e-6:
                bad.append((name, "sdf_surf", sdf_surf))
        except Exception as e:
            bad.append((name, "error", str(e)))

    # Emit the official split keyed by the converted file basenames.
    def base(n): return n + ".pth"
    split = {
        "task": args.task,
        "afroot": "",
        "train": [base(n) for n in train_names],
        "test": [base(n) for n in test_names],
        "graph_to_name": {base(n): n for n in all_names},
        "name_to_graph": {n: base(n) for n in all_names},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.split)), exist_ok=True)
    with open(args.split, "w") as f:
        json.dump(split, f, indent=2)
    print(f"\nConverted {len(todo)} sims -> {outdir}")
    print(f"Split: {len(split['train'])} train / {len(split['test'])} test  -> {args.split}")
    if bad:
        print(f"  !! {len(bad)} anomalies (e.g. {bad[:3]})")


if __name__ == "__main__":
    main()
