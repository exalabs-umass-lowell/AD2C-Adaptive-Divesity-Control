#!/usr/bin/env bash
#  Copyright (c) 2026 Svar Rajankumar Patel
#  SPDX-License-Identifier: MIT
#
# One-shot setup of ADiCo on Linux with an NVIDIA GPU.
#
#   bash scripts/setup_linux.sh                 # env "adico", forks cloned next to this repo
#   ENV_NAME=adico2 bash scripts/setup_linux.sh
#   DEPS_DIR=~/src bash scripts/setup_linux.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/setup_linux.sh
#
# Needs: conda (Miniconda/Anaconda), git, a C++ compiler (gcc/g++), and an NVIDIA driver
# new enough for the chosen CUDA wheel (cu128 needs driver >= 570).
# Safe to re-run: existing env and fork folders are reused, never deleted.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-adico}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
DEPS_DIR="${DEPS_DIR:-$(dirname "$REPO_DIR")}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"

# Forks ADiCo is tested with: name, branch, pinned commit
FORKS=(
  "tensordict adico-compatible 5b51eba0c3067054131515e0ed86e6765c391678"
  "torchRL adico-compatible 70999b3f1af178ed2418c4a4c70363875d816f34"
  "VectorizedMultiAgentSimulator adico a2d8c8f77e6895bde3b102df34defe100687bca7"
  "BenchMARL adico 65d649d80e0bdcbdbe2c5d6a3f02dbfed8f0bec1"
)

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

command -v conda >/dev/null || die "conda not found. Install Miniconda: https://docs.anaconda.com/miniconda/"
command -v git >/dev/null || die "git not found"
command -v g++ >/dev/null || die "g++ not found (sudo apt install build-essential)"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/    GPU: /'
else
  echo "    nvidia-smi not found: install will work but training will run on CPU"
fi

say "Conda env '$ENV_NAME' (Python $PYTHON_VERSION)"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "    exists, reusing"
else
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi
conda activate "$ENV_NAME"
python -m pip install --upgrade pip setuptools wheel

say "PyTorch 2.10.0 from $TORCH_INDEX"
python -m pip install --extra-index-url "$TORCH_INDEX" "torch==2.10.0" "torchvision==0.25.0"
# Keep every later pip call from upgrading torch (BenchMARL asks for an unpinned
# torchvision, and the newest torchvision pulls a newer torch, which breaks
# TorchRL's C++ extension built against 2.10).
PIP_CONSTRAINT="$(mktemp)"
printf 'torch==2.10.0\ntorchvision==0.25.0\n' > "$PIP_CONSTRAINT"
export PIP_CONSTRAINT

say "Fork sources in $DEPS_DIR"
mkdir -p "$DEPS_DIR"
for entry in "${FORKS[@]}"; do
  read -r name branch sha <<<"$entry"
  dir="$DEPS_DIR/$name"
  if [ -d "$dir/.git" ]; then
    echo "    $name: exists at $(git -C "$dir" rev-parse --short HEAD) (pinned ${sha:0:7}); not touching it"
  else
    git init -q "$dir"
    git -C "$dir" remote add origin "https://github.com/Svar7769/$name"
    git -C "$dir" fetch -q --depth 1 origin "$sha"
    git -C "$dir" checkout -q -b "$branch" FETCH_HEAD
    echo "    $name: $branch @ ${sha:0:7}"
  fi
done

# Install from inside this repo: if the current directory contains the fork folders,
# Python would import e.g. ./tensordict as an empty namespace package and the
# TorchRL build fails with "cannot import name ... from 'tensordict' (unknown location)".
cd "$REPO_DIR"

say "Patch TorchRL for PyTorch 2.10"
# The pinned TorchRL fork compiles its C++ extension with -std=c++17, but
# PyTorch 2.10 headers require C++20 ("C++20 or later compatible compiler is
# required"). Bump the flag in the local checkout until the fork is updated.
TRL_SETUP="$DEPS_DIR/torchRL/setup.py"
if grep -q -- '-std=c++17' "$TRL_SETUP"; then
  sed -i 's#"-std=c++17"#"-std=c++20"#g; s#"/std:c++17"#"/std:c++20"#g' "$TRL_SETUP"
  echo "    torchRL/setup.py: -std=c++17 -> -std=c++20"
else
  echo "    torchRL/setup.py already uses C++20"
fi

say "Build tools"
# The forks are built against the torch installed above (no build isolation),
# so their build requirements must be present first.
python -m pip install "pybind11[global]==2.13.6" setuptools_scm cmake ninja numpy packaging

say "Install forks (TorchRL compiles C++, a few minutes)"
python -m pip install --no-build-isolation -e "$DEPS_DIR/tensordict"
python -m pip install --no-build-isolation \
  -e "$DEPS_DIR/torchRL" -e "$DEPS_DIR/VectorizedMultiAgentSimulator" -e "$DEPS_DIR/BenchMARL"

say "Install ADiCo"
python -m pip install "hydra-core>=1.3,<1.4" pyyaml matplotlib plotly wandb moviepy
python -m pip install --no-deps -e "$REPO_DIR"

say "Check"
python "$REPO_DIR/scripts/check_env.py"

cat <<EOF

Done. Next:
  conda activate $ENV_NAME
  cd $REPO_DIR
  python -m adico.run_tasks.paper_exp.navigation --smoke
EOF
