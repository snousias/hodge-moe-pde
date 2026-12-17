#!/usr/bin/env python
"""Download the data and checkpoints of this repository from Hugging Face.

    python scripts/download.py                                  # pool, test_geo, checkpoints (about 9 GB)
    python scripts/download.py --parts pool checkpoints         # enough for test.py and infer.py (about 1.3 GB)
    python scripts/download.py --parts raw                      # raw AirFRANS simulations (15 GB)
    python scripts/download.py --parts all

Parts (dataset https://huggingface.co/datasets/snousias/hodge-moe-pde-airfrans, revision v2-conductances):

    pool         data/processed_augmented/   remeshed simulations with interpolated fields   1.2 GB
    test_geo     data/cache/test_geo/        precomputed geometry of the 200 test meshes      7.8 GB
                                             (optional: otherwise computed on first use)
    checkpoints  checkpoints/*.pth           the four trained models                          0.15 GB
    raw          data/raw/                   raw AirFRANS simulations (for dataset generation) 15 GB

Every file is checked against SHA256SUMS.v2 of the dataset before it is used. Interrupted downloads resume;
parts already downloaded and verified are skipped. Uses only the Python standard library.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "snousias/hodge-moe-pde-airfrans"
REVISION = "v2-conductances"
PARTS = {   # part: (prefix of the file names in SHA256SUMS.v2, extraction target, expected number of files)
    "pool":        (("train_", "test.tar"), "data", ("data/processed_augmented", 6601)),
    "test_geo":    (("test_geo/",), "data", ("data/cache/test_geo", 600)),
    "checkpoints": (("checkpoints/",), "checkpoints", None),
    "raw":         (("raw/",), "data", ("data/raw", 3001)),
}
DEFAULT = ["pool", "test_geo", "checkpoints"]


def url(path, revision):
    return f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}"


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def fetch(src, dst):
    """Download src to dst, resuming a partial dst.part."""
    part = dst + ".part"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(src, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r:
        if have and r.status != 206:               # server ignored the range: start again
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        with open(part, "ab" if have else "wb") as f:
            done = have
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if total:
                    print(f"\r  {os.path.basename(dst)}: {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    os.replace(part, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="+", default=DEFAULT, choices=list(PARTS) + ["all"])
    ap.add_argument("--revision", default=REVISION, help="dataset revision (tag, branch or commit)")
    ap.add_argument("--keep_archives", action="store_true", help="keep the downloaded tar files")
    a = ap.parse_args()
    parts = list(PARTS) if "all" in a.parts else a.parts
    work = os.path.join(ROOT, "data", "_download")
    os.makedirs(work, exist_ok=True)

    sums_path = os.path.join(work, "SHA256SUMS.v2")
    fetch(url("SHA256SUMS.v2", a.revision), sums_path)
    sums = {}
    for line in open(sums_path):
        if line.strip():
            digest, name = line.split()
            sums[name] = digest

    for part in parts:
        prefixes, target, expect = PARTS[part]
        files = sorted(n for n in sums if n.startswith(prefixes))
        if not files:
            sys.exit(f"no files for part '{part}' in SHA256SUMS.v2 of revision {a.revision}")
        print(f"[{part}] {len(files)} file(s)", flush=True)
        for name in files:
            stamp = os.path.join(work, name + ".done")
            if os.path.exists(stamp) and open(stamp).read().strip() == sums[name]:
                print(f"  {name}: already downloaded and verified")
                continue
            local = os.path.join(work, name)
            if not (os.path.exists(local) and sha256(local) == sums[name]):
                fetch(url(name, a.revision), local)
            got = sha256(local)
            if got != sums[name]:
                os.remove(local)
                sys.exit(f"  {name}: SHA-256 mismatch ({got}); file removed, run the script again")
            dest = os.path.join(ROOT, target)
            if name.endswith(".tar"):
                with tarfile.open(local) as tf:
                    tf.extractall(dest, filter="data")
                if not a.keep_archives:
                    os.remove(local)
            else:
                os.makedirs(dest, exist_ok=True)
                shutil.move(local, os.path.join(dest, os.path.basename(name)))
            with open(stamp, "w") as f:
                f.write(sums[name])
            print(f"  {name}: verified and installed in {target}/", flush=True)
        if expect:
            folder, n = expect
            have = sum(len(fs) for _, _, fs in os.walk(os.path.join(ROOT, folder)))
            status = "complete" if have >= n else "INCOMPLETE"
            print(f"[{part}] {folder}: {have} files (expected {n}): {status}", flush=True)
            if have < n:
                sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
