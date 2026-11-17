#!/usr/bin/env bash
# Fetch the one piece of third-party code that the baselines import: the official implementation of
# Few-Shot Diffusion Models, at the commit used for the paper. It is cloned next to this repository
# (../external_baselines/few-shot-diffusion-models), or to $FSDM_REPO when that is set.
set -eu
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="${FSDM_REPO:-$here/../external_baselines/few-shot-diffusion-models}"
if [ -d "$dest/.git" ]; then
  echo "already present: $dest"
else
  mkdir -p "$(dirname "$dest")"
  git clone https://github.com/georgosgeorgos/few-shot-diffusion-models "$dest"
fi
git -C "$dest" checkout -q 8bba697
echo "few-shot-diffusion-models at $(git -C "$dest" rev-parse --short HEAD) in $dest"
