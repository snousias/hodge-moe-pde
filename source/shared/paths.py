"""Resolve dataset paths relative to the repository root.

[data] data_root contains processed_augmented/, original/, and cached/.
Explicit cache_dir values override the derived cached/train_geo and cached/test_geo paths.
Absolute paths are retained, relative paths are resolved against deploy_root.
The official split is stored in manifest/airfrans_official_split.json."""
import os


def _resolve(path, deploy_root):
    """Expand the user directory and resolve relative paths against deploy_root."""
    p = os.path.expanduser(path)
    p = p if os.path.isabs(p) else os.path.normpath(os.path.join(deploy_root, p))
    # Forward slashes on every platform this repository targets Linux, the resolved paths
    # end up in logs and in the saved config, and Python accepts "/" on Windows too.
    return p.replace(os.sep, "/").replace("\\", "/")


def resolve_data_paths(cfg, deploy_root):
    """Mutate `cfg` in place expand cfg['data']['data_root'] into every concrete path the
    datasets/eval code reads. Call this immediately after `toml.load(cfg_path)`, before the
    config dict is handed to anything else. Returns `cfg` for convenience (`cfg = resolve_data_paths(...)`).
    """
    data_root = _resolve(cfg["data"]["data_root"], deploy_root)
    if not os.path.isdir(data_root):
        raise FileNotFoundError(
            f"data_root does not exist {data_root!r}. Edit [data] data_root in your config.toml "
            f"to point at the folder that contains processed_augmented/ and cached/ "
            f"(see README.md \"Getting the data\").")
    cfg["data"]["data_root"] = data_root   # write back the resolved absolute form

    mesh_pool_dir = os.path.join(data_root, "processed_augmented")
    cache_train_default = os.path.join(data_root, "cached", "train_geo")
    cache_test_default = os.path.join(data_root, "cached", "test_geo")
    raw_dataset_root = os.path.join(data_root, "original")

    dcfg = cfg["dataset"]
    dcfg["data_root"] = mesh_pool_dir
    dcfg["official_split_json"] = os.path.join(deploy_root, "manifest", "airfrans_official_split.json")

    train_kw = dcfg.setdefault("train", {}).setdefault("kw", {})
    test_kw = dcfg.setdefault("test", {}).setdefault("kw", {})
    # Resolve explicit and derived cache paths against deploy_root.
    train_kw["cache_dir"] = _resolve(train_kw.get("cache_dir", cache_train_default), deploy_root)
    test_kw["cache_dir"] = _resolve(test_kw.get("cache_dir", cache_test_default), deploy_root)

    # Raw simulation path used by the optional AirFRANS-library comparison.
    cfg["data"]["_raw_dataset_root"] = raw_dataset_root
    cfg["data"]["_resolved"] = True
    return cfg
