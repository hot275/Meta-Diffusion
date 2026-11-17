#!/usr/bin/env bash
# Second stage of the DomainNet download (09:47): the BU host caps each connection at ~0.8 MB/s,
# so the remaining bytes of each archive are fetched with parallel range requests.
S="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data/scripts/ranged_get.sh"
L="${META_DIFF_REPO:-$PWD}/experiments/iclr_rebuttal_2026-11_data/logs"
D="${META_DIFF_DATA_ROOT:-data}/domainnet/_download"
B=https://csr.bu.edu/ftp/visda/2019/multi-source
bash "$S" "$B/groundtruth/clipart.zip"  "$D/clipart/clipart.zip"   1270909081 2 "$L/ranged_clipart.log" &
bash "$S" "$B/groundtruth/painting.zip" "$D/painting/painting.zip" 3679366174 4 "$L/ranged_painting.log" &
bash "$S" "$B/real.zip"                 "$D/real/real.zip"         6062039589 6 "$L/ranged_real.log" &
bash "$S" "$B/sketch.zip"               "$D/sketch/sketch.zip"     2633992926 3 "$L/ranged_sketch.log" &
wait
echo ALL_DONE
