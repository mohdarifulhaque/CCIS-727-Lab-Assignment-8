#!/usr/bin/env bash
# Lab 8 setup: virtual environment + official V-JEPA 2 repo at a pinned commit.
# Run from the Assignment8 folder:  bash setup_env.sh
set -euo pipefail
cd "$(dirname "$0")"

REPO_URL="https://github.com/facebookresearch/vjepa2.git"
REPO_COMMIT="204698b45b3712590f06245fbfba32d3be539812"

PY="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p external
if [ ! -d external/vjepa2/.git ]; then
  git clone "$REPO_URL" external/vjepa2
fi
git -C external/vjepa2 fetch --quiet origin "$REPO_COMMIT" || true
git -C external/vjepa2 checkout --quiet "$REPO_COMMIT"
echo "vjepa2 repo at $(git -C external/vjepa2 rev-parse HEAD)"
echo "Setup done. Activate with: source .venv/bin/activate"
