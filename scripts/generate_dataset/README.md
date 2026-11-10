# scripts/generate_dataset/

Builds `datasets/processed_augmented/` (model input) from `datasets/original/` (the
raw AirFRANS release). Two stages, run in order

```bash
pip install torch-geometric tqdm gmsh shapely   # optional deps, only for this pipeline — see ../../environment.yml
python 01_convert_raw_to_graphs.py
python 02_build_processed_augmented.py
```

## Processing stages

**`01_convert_raw_to_graphs.py`** reads `datasets/original/` (raw AirFRANS per-simulation
`.vtp`/`.vtu` files + a top-level `manifest.json`), and for each simulation writes one
intermediate `.pth` file — a `torch_geometric.data.Data` object holding the raw solution in
physical units (`pos`, `x` = inlet velocity + SDF + wall normals, `y` = velocity + pressure +
ν_t). Default output `datasets/_build/graph_airfrans_data_official/<name>.pth`. Also emits a
regenerated split JSON for comparison with
`../../manifest/airfrans_official_split.json`.

**`02_build_processed_augmented.py`** reads those `.pth` files and, for each one, builds `--k`
(default 8) independently-randomised anisotropic-boundary-layer meshes via `v16_mesh.py`
(gmsh's `BoundaryLayer` field + a distance-graded far-field size, ~4.9k vertices, airfoil carved
out) — each variant gets its own jittered mesh-sizing parameters (`hfar`, `n_poly`), giving different node positions for each mesh.
The raw simulation fields are then interpolated onto each new mesh (`interpolate_fields.py`
linear + nearest-neighbour fallback) and saved as `datasets/processed_augmented/<name>__s{k}.npz`
with keys `pos, faces, x_feat, y, wall, method, bl_thick` for `source/data/dataset.py`.

Both stages are resumable (existing output files are skipped) and both accept `--start`/`--end`
(stage 2) or `--limit` (stage 1) for sharding a run across machines or smoke-testing on a handful
of cases first. Run either with `--help` for the full option list.

## Provenance

The pipeline is adapted from `cases/v18_3/gen_v18_3_dataset.py` and
`cases/_shared/{v16_mesh,v13_mesh,convert_official_to_graphs}.py` in the parent repository.
The adaptation uses paths relative to the repository and command-line arguments.
`v16_mesh.py` contains the meshing implementation. `interpolate_fields.py` contains the
interpolation function from `v13_mesh.py`.

The pipeline was run on the sample cases in `../../datasets/original/`. The resulting `.npz`
files have the same keys, dtypes, and vertex-count range as the released pool.

## Third-party licenses

`gmsh` is GPL-licensed, `shapely` is BSD. Both are optional Python dependencies of the
dataset-generation pipeline.
