#!/usr/bin/env bash
# Download the data and checkpoints of this repository from Hugging Face.
#   bash data/download.sh                          # pool, test geometry cache, checkpoints
#   bash data/download.sh --parts pool checkpoints # minimum for test.py and infer.py
#   bash data/download.sh --parts all              # also the raw AirFRANS simulations (15 GB)
# See scripts/download.py for the details.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python scripts/download.py "$@"
