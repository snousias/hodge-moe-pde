#!/usr/bin/env python
"""Pack the large data of this repository into shards and upload them to the Hugging Face dataset.

Maintainer tool; users download with scripts/download.py.

    python scripts/maintainer/pack_and_upload.py pack   --staging <dir>     # write shards + SHA256SUMS.v2
    python scripts/maintainer/pack_and_upload.py upload --staging <dir>     # upload the staging folder
    python scripts/maintainer/pack_and_upload.py tag    --tag <name> [--revision <sha>]

Layout on the Hugging Face dataset (files of the first release, train_0..3.tar, test.tar, SHA256SUMS and
airfrans_official_split.json, are left unchanged; the mesh pool of this release is identical to them):

    test_geo/test_geo_00..03.tar    data/cache/test_geo/ (200 test meshes, 50 per shard); unpacks to cache/test_geo/
    raw/raw_00..07.tar              data/raw/ (1,000 simulations, 125 per shard; manifest.json in raw_00);
                                    unpacks to raw/
    checkpoints/<name>.pth          the four checkpoints, unchanged
    SHA256SUMS.v2                   SHA-256 of every file this release downloads, including the pool shards

Shards are uncompressed tar files with members in sorted order and fixed owner and modification time, so
packing the same data twice gives identical files. Needs huggingface_hub and a token with write access.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPO = "snousias/hodge-moe-pde-airfrans"
POOL_SHARDS = ["train_0.tar", "train_1.tar", "train_2.tar", "train_3.tar", "test.tar"]


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _norm(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mtime = 0
    return ti


def write_tar(out, base, rel_paths):
    """Tar `rel_paths` (relative to `base`, files or folders) in sorted order with fixed metadata."""
    files = []
    for r in rel_paths:
        p = os.path.join(base, r)
        if os.path.isdir(p):
            for d, _, fs in os.walk(p):
                files += [os.path.relpath(os.path.join(d, f), base) for f in fs]
        else:
            files.append(r)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".part"
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
        for dirs in sorted({os.path.dirname(f) for f in files} | set()):
            parts = dirs.split(os.sep)
            for i in range(1, len(parts) + 1):
                d = os.sep.join(parts[:i])
                if d and d not in tf.getnames():
                    tf.add(os.path.join(base, d), arcname=d, recursive=False, filter=_norm)
        for f in sorted(files):
            tf.add(os.path.join(base, f), arcname=f, recursive=False, filter=_norm)
    os.replace(tmp, out)
    return len(files)


def pack(staging, pool_sums):
    data = os.path.join(ROOT, "data")
    shards = []
    # test geometry cache: 200 meshes x 3 files, 50 meshes per shard
    cache = os.path.join(data, "cache", "test_geo")
    meshes = sorted({f.split("__s0.")[0] for f in os.listdir(cache) if "__s0." in f})
    assert len(meshes) == 200, len(meshes)
    for i in range(4):
        rel = [os.path.join("cache", "test_geo", f) for m in meshes[50 * i:50 * (i + 1)]
               for f in sorted(os.listdir(cache)) if f.startswith(m + "__s0.")]
        out = os.path.join(staging, "test_geo", f"test_geo_{i:02d}.tar")
        n = write_tar(out, data, rel); shards.append(out); print(f"{out}: {n} files", flush=True)
    # raw simulations: 125 per shard, manifest.json in the first
    raw = os.path.join(data, "raw")
    sims = sorted(d for d in os.listdir(raw) if os.path.isdir(os.path.join(raw, d)))
    assert len(sims) == 1000, len(sims)
    for i in range(8):
        rel = [os.path.join("raw", s) for s in sims[125 * i:125 * (i + 1)]]
        if i == 0:
            rel.append(os.path.join("raw", "manifest.json"))
        out = os.path.join(staging, "raw", f"raw_{i:02d}.tar")
        n = write_tar(out, data, rel); shards.append(out); print(f"{out}: {n} files", flush=True)
    # checkpoints, copied unchanged
    os.makedirs(os.path.join(staging, "checkpoints"), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(ROOT, "checkpoints"))):
        if f.endswith(".pth"):
            out = os.path.join(staging, "checkpoints", f)
            if not os.path.exists(out):
                shutil.copy2(os.path.join(ROOT, "checkpoints", f), out)
            shards.append(out)
    lines = [l for l in open(pool_sums).read().splitlines() if l.strip()]      # the existing pool shards
    for p in shards:
        lines.append(f"{sha256(p)}  {os.path.relpath(p, staging)}")
        print(lines[-1], flush=True)
    with open(os.path.join(staging, "SHA256SUMS.v2"), "w") as f:
        f.write("\n".join(lines) + "\n")


def upload(staging):
    """Upload every file of SHA256SUMS.v2 that is in the staging folder, one commit per file, SHA256SUMS.v2
    last. Files already on the dataset with the same SHA-256 are skipped, so the upload can be rerun."""
    from huggingface_hub import HfApi
    api = HfApi()
    remote = {f.path: f.lfs.sha256 for f in api.list_repo_tree(REPO, repo_type="dataset", recursive=True)
              if getattr(f, "lfs", None)}
    sums = dict(reversed(l.split()) for l in open(os.path.join(staging, "SHA256SUMS.v2")) if l.strip())
    order = sorted((n for n in sums if os.path.exists(os.path.join(staging, n))),
                   key=lambda n: (not n.startswith("checkpoints/"), not n.startswith("test_geo/"), n))
    for name in order:
        if remote.get(name) == sums[name]:
            print(f"{name}: already on the dataset", flush=True)
            continue
        print(f"{name}: uploading", flush=True)
        api.upload_file(path_or_fileobj=os.path.join(staging, name), path_in_repo=name, repo_id=REPO,
                        repo_type="dataset", commit_message=f"Add {name} (release v2-conductances)")
    api.upload_file(path_or_fileobj=os.path.join(staging, "SHA256SUMS.v2"), path_in_repo="SHA256SUMS.v2",
                    repo_id=REPO, repo_type="dataset",
                    commit_message="Add SHA256SUMS.v2: checksums of every file of release v2-conductances")
    print("upload complete", flush=True)


def tag(name, revision=None):
    from huggingface_hub import HfApi
    HfApi().create_tag(REPO, repo_type="dataset", tag=name, revision=revision,
                       tag_message=f"{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pack", "upload", "tag"])
    ap.add_argument("--staging", default=os.path.join(ROOT, "data", "_build", "hf_upload"))
    ap.add_argument("--pool_sums", help="SHA256SUMS of the first release (downloaded from the dataset)")
    ap.add_argument("--tag")
    ap.add_argument("--revision")
    a = ap.parse_args()
    if a.action == "pack":
        if not a.pool_sums:
            sys.exit("--pool_sums <path to the dataset's SHA256SUMS> is required")
        pack(os.path.abspath(a.staging), a.pool_sums)
    elif a.action == "upload":
        upload(os.path.abspath(a.staging))
    else:
        tag(a.tag, a.revision)
