"""Import set-up shared by train.py, test.py, infer.py and the dataset-generation scripts.

The model code lives in `source/` (packages `arch`, `data`, `training`, `evaluation`); `setup()` puts this
directory first on `sys.path`. The three mesh packages in `third_party/` (mesh_sim, mesh_opformer,
mesh_opformer_geodesic) must be installed in the python environment, see README.md.
`check_imports()` verifies that the `source` packages resolve inside this repository and that the three
installed packages can be imported, and reports where they were imported from.

All paths in the configuration files are relative to the repository root. `to_root()` changes the working
directory to the root after the entry points have converted the user's path arguments to absolute paths.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(ROOT, "source")
SOURCE_PACKAGES = ("arch", "data", "training", "evaluation", "airfrans_native")
INSTALLED_PACKAGES = ("mesh_sim", "mesh_opformer", "mesh_opformer_geodesic")
INSTALL_HINT = ("install the packages of third_party/ into the active environment, from the repository root:\n"
                "  pip install -e third_party/mesh_sim -e third_party/mesh_opformer -e third_party/mesh_opformer_geodesic\n"
                "(see 'Installation' in README.md)")


def setup():
    while SOURCE in sys.path:
        sys.path.remove(SOURCE)
    sys.path.insert(0, SOURCE)


def check_imports(verbose=True):
    """Stop if a `source` package resolves outside the repository or an installed package is missing."""
    import importlib
    where = {}
    for name in INSTALLED_PACKAGES:            # first: the source packages import them
        try:
            mod = importlib.import_module(name)
        except ImportError as e:
            raise SystemExit(f"package '{name}' is not installed ({e});\n{INSTALL_HINT}")
        where[name] = os.path.dirname(os.path.realpath(mod.__file__))
    root = os.path.realpath(ROOT) + os.sep
    for name in SOURCE_PACKAGES:
        f = os.path.realpath(importlib.import_module(name).__file__)
        if not f.startswith(root):
            raise ImportError(f"'{name}' is imported from {f}, not from {SOURCE}")
    if verbose:
        print("[imports] source packages from " + SOURCE, flush=True)
        for name, d in where.items():
            print(f"[imports] {name} from {d}", flush=True)
    return where


def _has_files(folder):
    return os.path.isdir(folder) and any(os.scandir(folder))


def check_data(cfg_path, checkpoint=None, pool=True, test_geo=False):
    """Stop with the download command if the mesh dataset or the checkpoint is missing; note a missing
    test geometry cache (it is then computed on first use)."""
    import toml
    dcfg = toml.load(cfg_path)["dataset"]
    absol = lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p)
    missing = []
    if pool and not _has_files(absol(dcfg["data_root"])):
        missing.append(("pool", dcfg["data_root"]))
    if checkpoint and not os.path.isfile(checkpoint):
        missing.append(("checkpoints", os.path.relpath(checkpoint, ROOT)))
    if missing:
        parts = " ".join(sorted({p for p, _ in missing}))
        raise SystemExit("missing: " + ", ".join(path for _, path in missing) +
                         f"\ndownload it from Hugging Face, from the repository root:\n"
                         f"  python scripts/download.py --parts {parts}")
    if test_geo and not _has_files(absol(dcfg["test"]["kw"]["cache_dir"])):
        print("[data] test geometry cache not found: it is computed on first use (5-10 s per mesh) and cached; "
              "to download it instead: python scripts/download.py --parts test_geo", flush=True)


def load_variants():
    import toml
    reg = toml.load(os.path.join(ROOT, "variants.toml"))
    default = reg.pop("default")
    return reg, default


def resolve(variant=None, config=None, checkpoint=None, stats=None):
    """Return (name, entry, config, checkpoint, stats) with absolute paths; explicit arguments win."""
    reg, default = load_variants()
    name = variant or default
    if name not in reg:
        raise SystemExit(f"unknown variant {name!r}; available: {', '.join(reg)}")
    v = reg[name]
    absol = lambda p: p if p is None or os.path.isabs(p) else os.path.join(ROOT, p)
    return (name, v,
            os.path.abspath(config) if config else absol(v["config"]),
            os.path.abspath(checkpoint) if checkpoint else absol(v["checkpoint"]),
            os.path.abspath(stats) if stats else absol(v["stats"]))


def to_root():
    os.chdir(ROOT)
