#!/usr/bin/env bash
# Download the cleaned DomainNet release (Real, Clipart, Painting, Sketch) from the official
# BU host listed at http://ai.bu.edu/M3SDA/ ("Cleaned version, recommended").
# Each archive goes into its own directory; resumable (curl -C -).
DN="${META_DIFF_DATA_ROOT:-data}/domainnet/_download"
LOG="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data/logs"
B=https://csr.bu.edu/ftp/visda/2019/multi-source
get() { # url dir
  local f; f="$2/$(basename "$1")"
  curl -L --fail --retry 20 --retry-delay 10 --retry-all-errors -C - -o "$f" "$1" \
    > "$LOG/curl_$(basename "$1").log" 2>&1 && echo "OK $1" || echo "FAIL $1"
}
for d in clipart painting real sketch; do
  for s in train test; do get "$B/domainnet/txt/${d}_${s}.txt" "$DN/txt"; done
done
get "$B/groundtruth/clipart.zip" "$DN/clipart" &
get "$B/groundtruth/painting.zip" "$DN/painting" &
get "$B/real.zip" "$DN/real" &
get "$B/sketch.zip" "$DN/sketch" &
wait
echo ALL_DONE
