#!/usr/bin/env bash
# miniImageNet images: Hugging Face timm/mini-imagenet (not gated; licence field = ImageNet terms).
# Chosen on 2026-11-11 as a recorded deviation (see DATA_STATUS.md).
# Pinned to the commit listed below; files fetched one at a time, resumable.
D="${META_DIFF_DATA_ROOT:-data}/miniimagenet/_download/hf_timm_parquet"
LOG="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data/logs"
REV="$1"
B="https://huggingface.co/datasets/timm/mini-imagenet/resolve/$REV"
FILES="README.md data/test-00000-of-00002.parquet data/test-00001-of-00002.parquet"
for i in $(seq -w 0 12); do FILES="$FILES data/train-000$i-of-00013.parquet"; done
for i in 0 1 2; do FILES="$FILES data/validation-0000$i-of-00003.parquet"; done
mkdir -p "$D/data"
for f in $FILES; do
  curl -L --fail --limit-rate "${RATE:-100M}" --retry 20 --retry-delay 10 --retry-all-errors -C - -o "$D/$f" "$B/$f" >> "$LOG/curl_mini.log" 2>&1 \
    && echo "OK $B/$f" || echo "FAIL $B/$f"
done
echo ALL_DONE
