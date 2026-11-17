#!/usr/bin/env bash
# Resumable download with stall detection: url file expected_bytes
# Restarts curl (-C -) whenever it drops below 20 kB/s for 90 s, until the file has expected_bytes.
url="$1"; f="$2"; want="$3"; log="$4"
for attempt in $(seq 1 400); do
  have=$( [ -f "$f" ] && stat -c %s "$f" || echo 0 )
  [ "$have" = "$want" ] && { echo "OK $url ($have bytes, attempt $attempt)"; exit 0; }
  [ "$have" -gt "$want" ] && { echo "FAIL $url: $have > $want bytes"; exit 1; }
  curl -L --fail -s -S -C - --speed-limit 20000 --speed-time 90 --connect-timeout 30 -o "$f" "$url" >> "$log" 2>&1
  sleep 5
done
echo "FAIL $url after 400 attempts"; exit 1
