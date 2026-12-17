# Dataset generation

Builds the mesh pool `data/processed_augmented/` from the raw AirFRANS simulations. The pool is
downloaded with `scripts/download.py`; these scripts document how it was made and regenerate it.

## Input

The raw AirFRANS dataset (15 GB, ODbL), downloaded into `data/raw/` with
`python scripts/download.py --parts raw`: `manifest.json` and one folder per
simulation containing `<name>_internal.vtu`, `<name>_aerofoil.vtp` and `<name>_freestream.vtp`, as
downloaded with the airfrans library (`airfrans.dataset.download(root=..., unzip=True)`,
https://airfrans.readthedocs.io).

## Stages

Run from the repository root, in the environment of `environment.yml`:

```bash
# 1. raw simulations -> one .pth per simulation (pos, x, y in physical units) and the official split
python scripts/generate_dataset/01_convert_raw.py --afroot data/raw \
    --out data/_build/graphs --split data/_build/airfrans_official_split.json

# 2. .pth -> remeshed pool: __s0..__s7 for every simulation, __s8..__s15 for training simulations
python scripts/generate_dataset/02_generate_pool.py --graphs data/_build/graphs \
    --out data/_build/processed_augmented
#    only the meshes the training code reads (6,600 files):
python scripts/generate_dataset/02_generate_pool.py --graphs data/_build/graphs \
    --out data/_build/processed_augmented --used_only
```

Both stages skip existing output files, so an interrupted run can be restarted. Stage 2 took about 7 s
per mesh on the machine used here (about 13 hours for the 6,600 meshes of `--used_only`); `--start` / `--end`
split the simulations into shards that can run in parallel. To use a regenerated pool, point
`data_root` in the configuration at it (or move it to `data/processed_augmented/`) and copy
`_global_target_std.npy` into it, or delete that file so it is recomputed from the training meshes.

| file | contents |
|---|---|
| `01_convert_raw.py` | stage 1 (original: `convert_official_to_graphs.py`) |
| `02_generate_pool.py` | stage 2 (original: `gen_v18_3_dataset.py` for `__s0`–`__s7` and `gen_v18_4_extra.py` for `__s8`–`__s15`) |
| `v16_mesh.py` | the gmsh mesher: anisotropic boundary-layer triangles at the airfoil, size graded to the far field, airfoil carved out; about 4,900 vertices. Copied unchanged |
| `interpolate_fields.py` | linear interpolation of the raw fields onto the mesh vertices, nearest-neighbour outside the convex hull. Copied unchanged from the original `v13_mesh.py` |

The changes to the originals are command-line arguments and repository-relative default paths; the
per-mesh code, the jitter of the mesh parameters and their seeds, crc32(name) ^ (k + 1), are unchanged.

## Reproducibility

Checked on two training simulations (all eight meshes the training code reads for one of them) and one
test simulation (`__s0`):

- Stage 1 reproduces the original `.pth` files exactly (`pos`, `x`, `y` identical) and the split.
- Stage 2 is not bit-reproducible, because gmsh is not: repeated runs of the same mesh with the same
  parameters (also with `OMP_NUM_THREADS=1`) give different files. In 15 of the 16 regenerated meshes compared with the pool, the
  result had the same vertices, the same triangles and identical interpolated fields as the pool
  mesh, with 10–14% of the vertices numbered differently. In 1 of 3 repeated runs of test mesh 45 a few
  far-field vertices were also placed differently (47 of 10,391 triangles differ; vertices moved by up
  to 0.07 chord lengths, about 1.6 chords upstream of the airfoil).
- The effect on the model is small: `v_fixed` on two regenerated copies of test mesh 45 gives relative L2
  0.0291 and 0.0290, against 0.0290 on the released mesh. The neighbourhood sampling of the Hodge
  controller depends on the vertex numbering, which is why the value can change at all.

The released pool (Hugging Face) is the one the released checkpoints were trained and tested on.

## Licenses

gmsh is GPL-2.0-or-later and shapely BSD-3-Clause; both are separate packages installed by pip, not
bundled. AirFRANS data: ODbL.
