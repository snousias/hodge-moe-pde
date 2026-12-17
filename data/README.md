# Data

The data are downloaded from the Hugging Face dataset
https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans (revision `v2-conductances`) with
`python scripts/download.py` (or `bash data/download.sh`), see `--help` for the parts. Only the split file and
this README are part of the git repository.

| path | contents | size |
|---|---|---:|
| `raw/` | the raw AirFRANS dataset: `manifest.json` and 1,000 simulations (`<name>_internal.vtu`, `_aerofoil.vtp`, `_freestream.vtp`), unchanged | 15 GB |
| `airfrans_official_split.json` | official AirFRANS "full" split: 800 training and 200 test simulations (`train`, `test` lists, in the order the code uses) | 0.3 MB |
| `processed_augmented/` | the mesh pool: 6,600 meshes and `_global_target_std.npy` | 1.1 GB |
| `cache/test_geo/` | geometry operators of the 200 test meshes, precomputed | 7.8 GB |
| `cache/train_geo/` | empty; filled during training, each training mesh the first time it is drawn | (about 250 GB when full) |
| `download.sh` | wrapper of `scripts/download.py` | |

`scripts/generate_dataset/` rebuilds `processed_augmented/` from `raw/`
([README](../scripts/generate_dataset/README.md)). `test.py --validate_lift N` uses `raw/` to compare the
lift coefficient integrated on the coarse meshes with the airfrans library's value for the first N test cases.

## Mesh pool

Each AirFRANS simulation was remeshed into coarse triangular meshes of about 4,900 vertices, and the
reference fields were interpolated onto the vertices. The pool holds, per training simulation, the eight
meshes the training code samples from (`<case>__s0`, `__s1`, `__s10` to `__s15`; the code takes the first
eight files in lexicographic order), and per test simulation the single test mesh `<case>__s0`.
The files are byte-identical to the pool used to train the released checkpoints and to the public dataset
https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans.

One file `<case>__s<k>.npz` contains

| array | shape | meaning |
|---|---|---|
| `pos` | (N, 2) | vertex coordinates, chord length 1 |
| `faces` | (F, 3) | triangles |
| `x_feat` | (N, 5) | inlet velocity u_in, v_in (m/s); distance to the airfoil; outward wall normal n_x, n_y (zero away from the wall) |
| `wall` | (N,) | near-wall vertex flag (a band of vertices next to the airfoil, not only the contour) |
| `y` | (N, 4) | reference fields: u_x, u_y (m/s), kinematic pressure p (m²/s²), turbulent viscosity ν_t (m²/s) |
| `method`, `bl_thick` | scalars | meshing method (`"bl"`: gmsh with a boundary-layer field) and that field's thickness in chord units |

`infer.py` accepts any mesh in this format; `y` is optional there.

`_global_target_std.npy` is the per-field standard deviation of the physical targets over the training
meshes, used by the AirFRANS normalised-MSE metrics (Volume, Surf).

## Geometry cache

For each mesh the dataset computes, once, the signed incidence matrices d_0 and d_1, edge and face
features, and the vertex and edge neighbourhoods used by the Hodge controller (`<mesh>.geo.npz`), the
lift-integral weights (`<mesh>.clw.npz`) and the smoothing-band decomposition of the targets
(`<mesh>.bands2-8-32.npz`). The neighbourhoods are sampled with a random generator seeded by the mesh
name (CRC32), so a mesh gives the same cache every time it is built under the same name; the same mesh
saved under a different name gets a different neighbourhood sample and slightly different predictions.
Rebuilding `cache/test_geo/` from scratch with this code reproduces the downloaded files byte for byte.

## License

AirFRANS is distributed under the Open Data Commons Open Database License (ODbL). Cite the dataset when
using these data: Bonnet, F., Mazari, J. A., Cinnella, P., Gallinari, P., 2022. AirfRANS: High Fidelity
Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier-Stokes Solutions.
NeurIPS 2022 Datasets and Benchmarks Track.
