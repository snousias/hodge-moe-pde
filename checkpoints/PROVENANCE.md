# Checkpoints

Four checkpoints, one per variant, copied byte-for-byte from the training runs. Each file holds the model
weights (`state`), the AdamW optimizer state, the OneCycle scheduler state and the epoch, so training can
be resumed from it (`python train.py --variant <v> --resume <file>`).

| file | variant | epoch | state-dict elements (parameters + buffers) | SHA-256 |
|---|---|---:|---:|---|
| `hodgemoe_v_fixed_ep400.pth` | v_fixed | 400 | 3,022,873 | `4c4fe7ce4f180af63e98b74c51b28f7587787e8162f3ad497a2da7e26641aaaf` |
| `hodgemoe_v_learnable_ep380.pth` | v_learnable | 380 | 3,024,346 | `48b23fa4126e0f974762dbcda755911f3a23fd2d5e80221d2024a179a19ad172` |
| `hodgemoe_vef_fixed_ep400.pth` | vef_fixed | 400 | 3,105,145 | `ca10be8389c505d79caa5e6d8e8f905dbb4ae0c468c1d8c5687f274569d509ca` |
| `hodgemoe_vef_learnable_ep380.pth` | vef_learnable | 380 | 3,106,618 | `8ba5093735ac709715fdc7c59a5a817b3dac58672525931182d5c12016025f0d` |

`norm_stats.npz` (SHA-256 `1276cf59b08aad87a80d93e0e3844d056544b34e29f2d6184df8d95a7adf7886`): input-feature and target mean and standard deviation, computed by
the training loop from the first 100 training cases (`stats_max_samples = 100`). The four runs produced
byte-identical files; this is that file.

## Training runs

All four runs used the configurations in `configs/` (same values; only paths, logging and the
`conductances` key are written differently), 400 epochs of AdamW with a OneCycle schedule (maximum
learning rate 1e-3), one mesh per step, fp32, PyTorch 2.14.1, on one NVIDIA RTX 4090. A checkpoint
was saved every 5 epochs.

| variant | training run | trained |
|---|---|---|
| v_fixed | `v57_gated_hodge_v_fixed_conductances` | 2026-12-05 to 2026-12-06 |
| v_learnable | `v57_gated_hodge_v_learnable_conductances` | 2026-12-02 to 2026-12-03 |
| vef_fixed | `v57_gated_hodge_vef_fixed_conductances` | 2026-12-04 to 2026-12-05 |
| vef_learnable | `v57_gated_hodge_vef_learnable_conductances` | 2026-11-30 to 2026-12-02 |

## Choice of epoch

The test-set sweep of each run evaluated 21 checkpoints: every 20 epochs from 20 to 400, and epoch 350.

Fixed conductances: the final epoch, 400. For both fixed-conductance runs this was also the sweep checkpoint
with the lowest mean relative L2.

Learnable conductances: epoch 380, the sweep checkpoint with the lowest mean relative L2 on the 200 test
meshes. This selection uses the test set. The final epoch 400 gives
rel-L2 0.0302 (V) and 0.0308 (VEF), against 0.0300 and 0.0305 at epoch 380.
