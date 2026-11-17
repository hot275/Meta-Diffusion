#!/usr/bin/env bash
# Candidate mirror (pending approval): Hugging Face wltjr1007/DomainNet,
# pinned commit ee20570ae7a29c51571e55a9a17983f7625295d6. Not used unless its image bytes verify
# against the official BU archives.
D="${META_DIFF_DATA_ROOT:-data}/domainnet/_download_hf_mirror/wltjr1007_DomainNet"
LOG="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data/logs"
B="https://huggingface.co/datasets/wltjr1007/DomainNet/resolve/ee20570ae7a29c51571e55a9a17983f7625295d6"
get() { curl -L --fail --retry 20 --retry-delay 10 --retry-all-errors -C - -o "$D/$1" "$B/$1" >> "$LOG/curl_domainnet_hf.log" 2>&1 && echo "OK $1" || echo "FAIL $1"; }
get README.md
get data/test-00000-of-00001.parquet &
get data/train-00000-of-00003.parquet &
get data/train-00001-of-00003.parquet &
get data/train-00002-of-00003.parquet &
wait
echo ALL_DONE
