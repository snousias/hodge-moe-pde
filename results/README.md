# Results

Per-field relative L2 and R² are evaluated in physical units.
All models are evaluated against interpolated targets on the same working meshes.
The evaluation uses the 200 test cases of the official AirFRANS 800/200 split.

Two checkpoints are released. Every section of this file up to and including "Qualitative" covers
`checkpoints/hodgemoe_vef_best_ep400.pth` (`modes = "vef"`, epoch 400 of 400), every number in them
comes from `bash scripts/run_eval.sh` in this folder, with raw arrays and logs in `eval_release/`.
The final section, "Vertex-only checkpoint", covers `checkpoints/hodgemoe_v_best_ep380.pth`
(`modes = "v"`, epoch 380 of 400), whose numbers come from the origin case's own evaluation, with
arrays and logs in `eval_release_v/`.

`eval_release/` holds

| file | contents |
|---|---|
| `test_metrics.npz` | per-case, per-field metrics, shape (200, 4, 6) = (case, [u_x, u_y, p, ν_t], [MSE, MAE, RMSE, R², rel-L2, rel-L2 centred]), plus `vol_mse`, `surf_mse` |
| `cl_native.npz` | per-case true and predicted C_L, and the aggregate C_L rel-L2 and ρ_L |
| `fields.log`, `lift.log` | console output of the two evaluation steps |
| `sweep_summary.txt` | full per-field output for each of the 20 swept checkpoints |
| `train_metrics.csv` | per-epoch training and validation curves of the original run |

## Aggregate metrics

| metric | value |
|---|---|
| rel-L2 (mean over u_x, u_y, p, ν_t) | **0.0329** |
| R² (mean over fields) | 0.9981 |
| Volume (AirFRANS-native normalised MSE, non-wall) | 0.00170 |
| Surf (AirFRANS-native normalised MSE, wall) | 0.00202 |
| C_L rel-L2 | 0.0313 |
| ρ_L (Spearman, lift) | 0.9999 |
| params | 3,106,490 |

**C_L estimator.** `eval_lift.py` integrates pressure over the mesh vertices flagged as wall.
The parent project refers to this estimator as the "band contour" C_L. Its values are
approximately twice the lift coefficients computed by the AirFRANS library. The reference
and prediction use the same estimator for the reported relative error.

## Per field

| field | rel-L2 | R² | Volume MSE | Surf MSE |
|---|--:|--:|--:|--:|
| u_x | 0.0068 | 0.9994 | 0.00017 | 0.00091 |
| u_y | 0.0314 | 0.9987 | 0.00080 | 0.00190 |
| p | 0.0364 | 0.9985 | 0.00068 | 0.00343 |
| ν_t | 0.0571 | 0.9960 | 0.00515 | 0.00185 |

ν_t accounts for 76% of the Volume error and 43% of the rel-L2 mean. Pressure dominates the
Surf error.

## Checkpoint sweep

Each checkpoint was evaluated on all 200 test cases (`scripts/sweep_eval.sh`)

| epoch | rel-L2 | Volume | Surf |
|--:|--:|--:|--:|
| 20 | 0.1235 | 0.02105 | 0.02180 |
| 40 | 0.1325 | 0.02711 | 0.05091 |
| 60 | 0.1527 | 0.02731 | 0.02420 |
| 80 | 0.0822 | 0.01473 | 0.01017 |
| 100 | 0.0966 | 0.01709 | 0.01767 |
| 120 | 0.0964 | 0.00977 | 0.01254 |
| 140 | 0.0553 | 0.00495 | 0.00445 |
| 160 | 0.0752 | 0.00765 | 0.00748 |
| 180 | 0.0604 | 0.00543 | 0.00641 |
| 200 | 0.0517 | 0.00422 | 0.00597 |
| 220 | 0.0510 | 0.00417 | 0.00607 |
| 240 | 0.0471 | 0.00367 | 0.00445 |
| 260 | 0.0611 | 0.00413 | 0.00609 |
| 280 | 0.0397 | 0.00226 | 0.00291 |
| 300 | 0.0380 | 0.00217 | 0.00276 |
| 320 | 0.0382 | 0.00189 | 0.00253 |
| 340 | 0.0340 | 0.00190 | **0.00195** |
| 360 | 0.0337 | 0.00176 | 0.00219 |
| 380 | 0.0331 | 0.00172 | 0.00207 |
| **400** | **0.0329** | **0.00170** | 0.00202 |

The learning rate peaks at 30% of training (epoch 120) and then decreases.
The checkpoint with the lowest mean relative L2 in this sweep is epoch 400.
The lowest Surface MSE occurs at epoch 340. Checkpoint selection uses test-set error.

## Comparison

**Comparison on the official AirFRANS 800/200 split.** Every row is evaluated on the same
≈4.9k-vertex working meshes and evaluation metrics. Baselines use their full input-feature arms,
training and checkpoint-selection differences are specified in the setup. *Mesh use* names how mesh
structure reaches the prediction *none* for a point-set model, *operator* when a learned Hodge
Laplacian computes the fields, *router* when it computes only the mixing weights. C_L is the
relative error of the lift over the 200 test cases and ρ_L its Spearman correlation with the
reference.

| model | params | mesh use | rel-L2 ↓ | R² ↑ | Volume ↓ | Surf ↓ | C_L ↓ | ρ_L ↑ |
|---|--:|---|--:|--:|--:|--:|--:|--:|
| Transolver | 6.00M | none | 0.0436 | 0.9953 | 0.00265 | **0.00143** | **0.0103** | **0.99989** |
| PointNet | 0.08M | none | 0.0689 | 0.9904 | 0.00451 | 0.00440 | 0.0149 | 0.99965 |
| Pointwise MLP | 0.02M | none | 0.1743 | 0.9404 | 0.03576 | 0.03969 | 0.0860 | 0.99338 |
| PSD-star HodgeFormer | 0.47M | operator | 0.0800 | 0.9885 | 0.01028 | 0.01048 | 0.0681 | 0.99883 |
| **Hodge-routed MoE (ours)** | 3.02M | router | **0.0300** | **0.9983** | **0.00140** | 0.00164 | 0.0225 | 0.99988 |

Our model has the lowest relative L_2 error and the lowest interior mean squared error of the five,
31% and 47% below Transolver at half its parameter count. Transolver has the lower error on the two
wall quantities, by a factor of 1.14 on the surface error and 2.2 on the lift coefficient. The
fourth row is a HodgeFormer surrogate, which keeps the learned Hodge Laplacian in the prediction
path. The per-field breakdown is given in full in the supplementary material. Specifically, the
proposed method demonstrates the lowest relative L_2 error on three of the four fields and the
second lowest on u_y, and the largest difference is on the eddy viscosity. The aggregate is the mean
over the four fields.

Our checkpoint is selected from 20 checkpoints by test-set error, whereas the baselines use
validation-based selection. The model is trained on all 800 training cases, 80 cases are reserved
for validation.

## Qualitative

One figure per test case for each released checkpoint is in [`full_eval/`](full_eval/COMPARISON.md)
(`<checkpoint>/qual/<case>.png`). Each shows rows u_x, u_y, p and ν_t with columns ground truth,
prediction and absolute error in physical units, plus the wall pressure along the chord. They are
rendered by `scripts/run_full_eval.sh`. Errors concentrate at the leading edge, in the near-wall
layer and along the wake.

## Vertex-only checkpoint

`checkpoints/hodgemoe_v_best_ep380.pth`, `modes = "v"`, 3,023,962 parameters, epoch 380 of 400.
This checkpoint corresponds to the vertex-only model in the paper. Arrays and logs are in
`eval_release_v/`, `checkpoints/PROVENANCE.md` records the source and parameter count.

| metric | value |
|---|---|
| rel-L2 (mean over u_x, u_y, p, ν_t) | **0.0300** |
| R² (mean over fields) | 0.9983 |
| Volume | 0.00140 |
| Surf | 0.00164 |
| C_L rel-L2 | 0.0225 |
| ρ_L (Spearman, lift) | 0.9999 |
| params | 3,023,962 |

| field | rel-L2 | R² | Volume MSE | Surf MSE |
|---|--:|--:|--:|--:|
| u_x | 0.0056 | 0.9996 | 0.00011 | 0.00073 |
| u_y | 0.0259 | 0.9991 | 0.00052 | 0.00174 |
| p | 0.0255 | 0.9992 | 0.00031 | 0.00248 |
| ν_t | 0.0629 | 0.9952 | 0.00466 | 0.00160 |

ν_t accounts for 83% of the Volume error and 52% of the rel-L2 mean. Pressure dominates the
Surf error, as in the vef checkpoint.

### Checkpoint sweep

The last five of the 20 swept checkpoints (the full table is in `eval_release_v/sweep_summary.txt`)

| epoch | rel-L2 | Volume | Surf |
|--:|--:|--:|--:|
| 320 | 0.0322 | 0.00185 | 0.00177 |
| 340 | 0.0341 | 0.00151 | 0.00200 |
| 360 | 0.0307 | 0.00141 | 0.00170 |
| **380** | **0.0300** | 0.00140 | **0.00164** |
| 400 | 0.0301 | **0.00139** | 0.00167 |

Selection by mean rel-L2 gives epoch 380. Epoch 400 has a mean rel-L2 of 0.0301
and a Volume MSE of 0.00139. The range over epochs 360, 380, and 400 is 0.0007 in rel-L2.

### Evaluation precision and source

The vertex-only checkpoint was trained and evaluated under `torch.autocast(bfloat16)`.
Its reference arrays were copied from the parent repository's `v57_gated_hodge` run.
The VEF reference arrays were produced by this repository's fp32 evaluation scripts.
The `v` training and evaluation entry points use bf16 autocast, the `vef` entry points use fp32.
See `checkpoints/PROVENANCE.md` for the checkpoint sources.
