# HodgeMoE: Learnable Hodge-Laplacian Driven Mixture of Experts for Steady-PDE Surrogates on Coarse Unstructured Meshes

<div align="center">

[![arxiv](https://img.shields.io/badge/arXiv-2610.20585-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2610.20585)
[![Website](https://img.shields.io/badge/Website-Page-black?style=flat-square&logo=githubpages)](https://snousias.github.io/papers/hodgemoepde/)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-yellow?style=flat-square&logo=huggingface)](https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans)

</div>

<p align="middle">
  <img src="./docs/imgs/hodgemoe-architecture.png" height="300">
  <img src="./docs/imgs/hodgemoe-qualitative-case45.png" height="300">
</p>

This repository holds code, data and pretrained models for the HodgeMoE deep learning architecture operating on mesh data. Links:

- *Project page*: https://snousias.github.io/papers/hodgemoepde/
- *Paper*: https://arxiv.org/abs/2610.20585
- *Dataset*: https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans

**Problem statement**: Surrogate models approximate the solutions of partial differential equations (PDEs)
for given geometries and boundary conditions. Conventional Transformer-based approaches typically employ a
common feature-mixing mechanism across the solution domain, even though different parts of the solution are
governed by different flow regimes.

> [!IMPORTANT]
> **Core contribution**: In this paper, we propose a mixture of transformer experts that combines a routing
controller with multiscale supervision. The controller uses learnable Laplacian matrices to compute weights
for each expert at each point in the domain. These weights define a weighted sum of the experts' output
feature vectors, which a decoder maps to the predicted solution fields.
>
> We evaluate our approach on the official AirFRANS dataset using remeshed solution domains represented by
unstructured triangular meshes of $4.9$k vertices. The proposed method attains the lowest mean relative
$L_2$ error and interior mean squared error among the models considered in this study.

## Modules

The code in this repository consists of three python packages, `mesh_sim`, `mesh_opformer` and
`mesh_opformer_geodesic`, located in the [third_party](./third_party/) folder, and the HodgeMoE model code in
the [source](./source/) folder:

- The `mesh_sim` package for reading meshes along with functionalities for extracting geometric features and
  signed incidence matrices.

- The `mesh_opformer` package for the layer definitions of the HodgeFormer architecture along with dataset
  utilities and utility modules for training and evaluation. Both `mesh_sim` and `mesh_opformer` originate
  from the [HodgeFormer](https://github.com/hodgeformer/hodgeformer) repository.

- The `mesh_opformer_geodesic` package, an extension of `mesh_opformer` for the extraction of the geodesic
  ring neighbourhoods used by the Hodge controller.

- The [source](./source/) folder holds the HodgeMoE model (`arch`), the AirFRANS mesh dataset (`data`), the
  training loop and losses (`training`) and the evaluation metrics (`evaluation`). It is used directly by the
  entry points `train.py`, `test.py` and `infer.py` at the repository top-level directory.

The packages follow the `src` structure format and need to be installed as python packages in a python
environment. Create a new `conda` environment to hold the package installations and the dependencies listed
in [environment.yml](./environment.yml). Then either install the packages in *development mode* or as
*wheel files*.

**Note:** All experiments were conducted with **Python 3.12** and **PyTorch 2.14.1** on an NVIDIA RTX 4090.


### Environment

From the repository top-level directory, create and activate the `conda` environment:

```bash
conda env create -f environment.yml
conda activate hodgemoe-conductances
```

The environment includes `gmsh`, `shapely`, `airfrans` and `torch-geometric`, which are used for the
generation of the dataset from the raw AirFRANS simulations. For a CPU-only installation see the header of
[environment.yml](./environment.yml).


### Installation in development mode

For each package, navigate to the package top-level directory, where the `setup.py` file is located, and
install the package in development mode:

```bash
cd ./third_party/mesh_sim
pip install -e .
```

```bash
cd ./third_party/mesh_opformer
pip install -e .
```

```bash
cd ./third_party/mesh_opformer_geodesic
pip install -e .
```


### Installation as wheel packages

Alternatively, for each package build the corresponding `.whl` file from its top-level directory:

```bash
python setup.py bdist_wheel
```

Install the packages via their `.whl` files using `pip`:

```bash
pip install ./dist/<package>.whl
```

The entry points check at start-up that the three packages are installed and print the location each one is
imported from.


## Experiments

The experiments use the AirFRANS dataset for steady-state RANS regression on remeshed triangular domains. The
configurations differ in two settings. During training, a mesh Laplacian repeatedly smooths the reference
fields; the differences between successive smoothings are nine components, which a learned assignment combines
into one auxiliary target per expert. The edge weights (conductances) of that Laplacian are fixed ($w_e = 1$)
or learnable ($w_e = \mathrm{softplus}(\mathrm{MLP}(x_e))$, trained through the auxiliary loss). The
controller updates the vertices only (V) or the vertices, edges and faces (VEF). The architecture figure above
shows the fixed case, in which the components are detached from the computational graph. The repository
includes four model configurations in the [configs](./configs/) folder:
- HodgeMoE–V, fixed conductances: [v_fixed.toml](./configs/v_fixed.toml)
- HodgeMoE–V, learnable conductances: [v_learnable.toml](./configs/v_learnable.toml)
- HodgeMoE–VEF, fixed conductances: [vef_fixed.toml](./configs/vef_fixed.toml)
- HodgeMoE–VEF, learnable conductances: [vef_learnable.toml](./configs/vef_learnable.toml)


### Pretrained models

The [checkpoints](./checkpoints/) folder holds a pretrained checkpoint for each configuration, downloaded from
Hugging Face (see [Data](#data)), along with the normalization statistics. Results on the 200 official AirFRANS test cases:

| Model | Conductances | Parameters | Epoch | Mean relative L2 ↓ | Volume ↓ | Surface ↓ | $C_L$ relative L2 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| HodgeMoE–V | fixed | 3.02M | 400 | 0.0273 | 0.00140 | 0.00163 | 0.0237 |
| HodgeMoE–V | learnable | 3.02M | 380 | 0.0300 | 0.00147 | 0.00168 | 0.0226 |
| HodgeMoE–VEF | fixed | 3.11M | 400 | 0.0317 | 0.00163 | 0.00175 | 0.0263 |
| HodgeMoE–VEF | learnable | 3.11M | 380 | 0.0305 | 0.00158 | 0.00171 | 0.0268 |

The mean relative L2 error is averaged across the four predicted fields $u_x, u_y, p, \nu_t$. Volume and
Surface are the AirFRANS normalized MSE over interior and wall vertices. Per-field errors are in the
[results](./results/README.md) and the checkpoint details in [PROVENANCE.md](./checkpoints/PROVENANCE.md).
The epoch of the learnable-conductance models was selected on the test set; the fixed-conductance models use
the final epoch. Each model is a single training run without a fixed seed.


### Data

The data are hosted on the Hugging Face dataset
[snousias/hodge-moe-pde-airfrans](https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans) and are
downloaded into the [data](./data/) and [checkpoints](./checkpoints/) folders with
[scripts/download.py](./scripts/download.py), which pins the dataset revision `v2-conductances` and verifies
every file against its SHA-256 checksum:

```bash
python scripts/download.py                              # mesh pool, test geometry cache, checkpoints (9 GB)
python scripts/download.py --parts pool checkpoints     # minimum for testing and inference (1.3 GB)
python scripts/download.py --parts raw                  # raw AirFRANS simulations, for dataset generation (15 GB)
```

| part | folder | contents | size |
|---|---|---|---:|
| `pool` | `data/processed_augmented` | remeshed AirFRANS simulations with interpolated fields, 800 training and 200 test cases | 1.2 GB |
| `test_geo` | `data/cache/test_geo` | precomputed geometry of the 200 test meshes (otherwise computed on first use) | 7.8 GB |
| `checkpoints` | `checkpoints` | the four pretrained models | 0.15 GB |
| `raw` | `data/raw` | the raw AirFRANS simulations | 15 GB |

The official 800/200 train/test split and the normalization statistics are part of this repository. The
geometry of the training meshes is computed and cached on first use (approximately 250 GB). Documentation
about the data format can be found in the [readme file](./data/README.md) at the data folder. The AirFRANS
data are distributed under the ODbL license.


### Configuration

The configuration files are written in `toml` format and are used to control dataset paths, data preprocessing,
model architecture, training, and evaluation parameters. The variant is selected with the following entries:

```toml
[train]
seed          = 0         # fixed seed for initialization, dropout and data sampling
deterministic = false     # true: bit-identical reruns, several times slower

[train.model]
modes = "vef"             # Options: 'v', 'vef'

[train.model.hodge_gate_kw]
modes = "vef"             # same as [train.model]

[train.model.analyzer_kw]
conductances = "learnable"    # Options: 'fixed', 'learnable'
```

Results can be logged with the `wandb` library. If you have a `wandb` account, you can enable it by setting
`use_wandb = true` and configuring the following sections in your config file:

```toml
[wandb]
WANDB_MODE = "online"     # Options: 'online', 'offline', 'disabled'
name = "hodgemoe-vef_learnable"

[wandb.init]
project = "project-name"
entity = "user-wandb-account"
```


### Execution Examples

Below are examples for training, testing and performing inference with the four models. The `--variant`
argument takes one of `v_fixed`, `v_learnable`, `vef_fixed`, `vef_learnable`. Shell wrappers with the same
functionality are provided in the [scripts](./scripts/) folder.

Executed from the repository top-level directory.

- Download the data and the pretrained models from Hugging Face:
```bash
python scripts/download.py
```

- Training:
```bash
python train.py --variant vef_learnable --out ./runs/train_vef_learnable
```

- Resume training from a checkpoint:
```bash
python train.py --variant vef_learnable --resume ./runs/train_vef_learnable/<checkpoint>.pth
```

- Testing on the 200 official test cases, compared with the reference metrics of the pretrained model:
```bash
python test.py --variant vef_learnable --out ./runs/test_vef_learnable
```

- Inference on a test case of the official split, or on a mesh of your own in the format of the dataset:
```bash
python infer.py --variant vef_learnable --test_index 45 --plot --out ./runs/infer
python infer.py --variant vef_learnable --input ./path/to/mesh.npz --plot --out ./runs/infer
```

- Dataset generation from the raw AirFRANS simulations:
```bash
python scripts/generate_dataset/01_convert_raw.py --out ./data/_build/graphs
python scripts/generate_dataset/02_generate_pool.py --graphs ./data/_build/graphs \
  --out ./data/_build/processed_augmented --used_only
```

Documentation about the dataset generation can be found in the [readme file](./scripts/generate_dataset/README.md)
at the dataset generation folder. The results of a module test of the repository in a freshly created
environment are listed in [MODULE_TESTS.md](./results/MODULE_TESTS.md).


### Citation

If you find this work useful for your research, please cite:
- S. Nousias, A. Nousias and K. Gkrispanis, “Learnable Hodge-Laplacian Driven Mixture of Experts for Steady-PDE
  Surrogates on Coarse Unstructured Meshes,” 2026, arXiv. doi: 10.48550/arXiv.2610.20585.

With the following bibtex entry:

```bibtex
@article{nousias2026learnable,
      title={Learnable {Hodge-Laplacian} Driven Mixture of Experts for {Steady-PDE} Surrogates on Coarse Unstructured Meshes},
      author={Stavros Nousias and Akis Nousias and Konstantinos Gkrispanis},
      year={2026},
      eprint={2610.20585},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2610.20585},
}
```
