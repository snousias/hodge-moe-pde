# Test results of the released checkpoints

200 official AirFRANS test meshes (`__s0`, about 4,900 vertices each), physical units, fp32.
Produced by `python test.py --variant <v> --out results/test_<v>` with this repository; the logs are
`test_<v>.log`. Each folder holds `metrics.json`, `reference_check.md` (comparison with `variants.toml`),
`fields/test_metrics.npz` (per-mesh, per-field metrics) and `lift/cl_native.npz` (per-mesh C_L).

| variant | params | epoch | rel-L2 | rel-L2 u_x | rel-L2 u_y | rel-L2 p | rel-L2 nu_t | R² | Volume | Surf | C_L rel-L2 | ρ_L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v_fixed | 3.02M | 400 | 0.0273 | 0.0055 | 0.0268 | 0.0275 | 0.0494 | 0.9986 | 0.00140 | 0.00163 | 0.0237 | 0.99990 |
| v_learnable | 3.02M | 380 | 0.0300 | 0.0057 | 0.0251 | 0.0287 | 0.0606 | 0.9983 | 0.00147 | 0.00168 | 0.0226 | 0.99989 |
| vef_fixed | 3.11M | 400 | 0.0317 | 0.0061 | 0.0284 | 0.0338 | 0.0587 | 0.9982 | 0.00163 | 0.00175 | 0.0263 | 0.99988 |
| vef_learnable | 3.11M | 380 | 0.0305 | 0.0059 | 0.0254 | 0.0305 | 0.0602 | 0.9983 | 0.00158 | 0.00171 | 0.0268 | 0.99989 |

rel-L2: per-mesh relative L2 error, averaged over the meshes and the four fields. Volume, Surf:
AirFRANS normalised mean squared error over interior and wall vertices, averaged over the fields.
C_L rel-L2, ρ_L: relative L2 error and Spearman rank correlation of the lift coefficient over the 200
meshes, with C_L integrated from the wall pressure on each mesh.

Each variant is a single training run. The run-to-run spread was not measured; differences of about
0.001 in rel-L2 between variants are of the size that a different random seed can produce.
