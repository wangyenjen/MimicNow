#!/bin/bash
# Python environment: Isaac Lab (kit-less, Newton / MuJoCo-Warp backend) at the pinned commit + the pinned packages.
# Needs uv, git, CUDA 13 drivers, and a C compiler with the Python 3.12 headers (Triton / Inductor compile kernels).
set -euo pipefail
cd "$(dirname "$0")/.."
ISAACLAB_COMMIT=46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
[ -d IsaacLab ] || git clone https://github.com/isaac-sim/IsaacLab.git
git -C IsaacLab checkout "$ISAACLAB_COMMIT"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.lock.txt
