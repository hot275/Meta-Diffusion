#!/usr/bin/env bash
# Start the ImageNet-1K fetch only after the DomainNet mirror download has finished (bandwidth order).
EXP="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data"
until grep -q "ALL_DONE" "$EXP/logs/download_domainnet_hf.out" 2>/dev/null; do sleep 30; done
echo "mirror done at $(date +%T); starting ImageNet-1K fetch"
cd "$EXP"
"${META_DIFF_REPO:-$PWD}/.venv/Scripts/python.exe" -I scripts/imagenet_download.py fetch \
  manifests/imagenet1k_files.json "${META_DIFF_DATA_ROOT:-data}/imagenet_1k/hf_ILSVRC_imagenet-1k" --workers 3
