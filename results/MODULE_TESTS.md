# Module tests

Run on 2026-12-17 following the installation in README.md: a new conda environment created from
`environment.yml` (Python 3.12.16, PyTorch 2.14.1, CUDA 13, RTX 4090), the three packages of `third_party/`
installed in development mode (`pip install -e .` in each package folder). The installation added only these
three packages and changed no installed version (`pip check`: no broken requirements). Every command was
started from outside the repository with `python -I`. Training tests use 3 training and 2 test cases with the
training-geometry cache built from scratch.

Before the packages were installed, `train.py`, `test.py`, `infer.py` and `02_generate_pool.py` stopped with the
installation instructions.

| test | module | result | detail |
|---|---|---|---|
| T01 | import set-up | PASS | installed packages import from third_party/: True ['mesh_opformer', 'mesh_opformer_geodesic', 'mesh_sim'] |
| T02_v_fixed | test.py | PASS | reference check PASS; max /diff/ vs bundled results 0.00e+00 rel_l2 0.027294 |
| T02_v_learnable | test.py | PASS | reference check PASS; max /diff/ vs bundled results 0.00e+00 rel_l2 0.030022 |
| T02_vef_fixed | test.py | PASS | reference check PASS; max /diff/ vs bundled results 0.00e+00 rel_l2 0.031736 |
| T02_vef_learnable | test.py | PASS | reference check PASS; max /diff/ vs bundled results 0.00e+00 rel_l2 0.030487 |
| T03 | scripts/test.sh | PASS | scripts/test.sh v_learnable: RESULT: PASS |
| T04 | lift cross-check (raw data) | PASS | [validation] mesh-native TRUE vs library TRUE C_L Spearman = 0.9940 (n=20; ~1.0 confirms the pressure integral captures lift) |
| T05 | infer.py --test_index | PASS | 2 meshes, max /diff/ pred/gate vs original export: 0.000e+00; 2 figures |
| T06 | infer.py --test_name | PASS | airFoil2D_SST_59.266_-3.994_5.206_2.719_14.894  N=5393  rel-L2 0.0341  (u_x 0.0044, u_y 0.0313, p 0.0291, nu_t 0.0716) |
| T07 | infer.py --test_split | PASS | 200 predictions; [infer] mean rel-L2 over 200 mesh(es): 0.0273 (test.py: 0.0273, against round-tripped references) |
| T08 | infer.py --input (own mesh, no y) | PASS | own mesh: ['faces', 'gate', 'name', 'pos', 'source', 'wall', 'y_pred'] (5393, 4); figure and geometry cache written |
| T09 | infer.py --device cpu | PASS | CPU vs GPU predictions: maximum relative difference 3e-7 (u_x, u_y, p) and 9e-7 (nu_t) |
| T10 | scripts/infer.sh | PASS | scripts/infer.sh vef_fixed on test case 3: rel-L2 0.0323 |
| T11_v_fixed | train.py, 2 epochs | PASS | 2 epochs, 2 checkpoints; fixed conductances: w_e = 1.0 on all 13471 edges; Model parameters: 3,022,745 |
| T11_v_learnable | train.py, 2 epochs | PASS | 2 epochs, 2 checkpoints; gradient check passed: all 4 analyzer tensors have non-zero gradients; Model parameters: 3,024,218 |
| T11_vef_fixed | train.py, 2 epochs | PASS | 2 epochs, 2 checkpoints; fixed conductances: w_e = 1.0 on all 14285 edges; Model parameters: 3,105,017 |
| T11_vef_learnable | train.py, 2 epochs | PASS | 2 epochs, 2 checkpoints; gradient check passed: all 4 analyzer tensors have non-zero gradients; Model parameters: 3,106,490 |
| T12 | train.py --resume | PASS | vef_learnable resumed from the epoch-1 checkpoint, continued the 2-epoch schedule at epoch 2, ran one epoch and wrote ckpt_2 |
| T13 | seed + deterministic | PASS | seed=0, deterministic: 0 of 398 tensors differ |
| T14 | scripts/train.sh | PASS | scripts/train.sh: 2 checkpoints, train.log written |
| T15 | dataset generation stage 1 | PASS | stage 1 from data/raw: pth identical to original: True / split identical: True |
| T16 | dataset generation stage 2 | PASS | stage 2 --used_only: 9 files (s0, s1, s10-s15 of a training case; s0 of a test case), all identical to the pool up to vertex numbering |
| T17 | static checks | PASS | no absolute paths outside data/; param counts match variants.toml |

## Installation as wheel packages

In a second new environment from `environment.yml`, the three packages were built with `python setup.py bdist_wheel`
and installed from their `.whl` files (again only these three packages added). The packages then import from the
environment's `site-packages`, and the following tests pass:

| test | result | detail |
|---|---|---|
| test.py, v_fixed and vef_learnable | PASS | reference check PASS for both |
| infer.py --test_index 45, v_fixed | PASS | predictions and expert weights bit-identical to the original run |
| train.py, v_learnable, 1 epoch | PASS | gradient check of the learnable conductances passed; checkpoint written |
| dataset generation stages 1 and 2, one mesh | PASS | |

## Data download

`data/download.sh`, run on a copy: all 6,601 downloaded files are byte-identical to `data/processed_augmented/`.

References in T05, T15 and T16: predictions exported from the original training runs, the original stage-1
`.pth` files and the original pool, kept outside this repository.
