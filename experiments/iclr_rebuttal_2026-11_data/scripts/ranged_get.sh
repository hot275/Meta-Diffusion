#!/usr/bin/env bash
# Finish a partly downloaded file with N parallel HTTP range requests, then append the parts.
# Usage: ranged_get.sh url file total_bytes nparts log
# Each part is fetched into file.partK by appending curl's stdout; a broken transfer leaves a valid
# prefix, and the loop re-requests only the missing tail. Stall: < 20 kB/s for 90 s -> retry.
url="$1"; f="$2"; total="$3"; n="$4"; log="$5"
have=$(stat -c %s "$f")
rem=$((total - have)); chunk=$(( (rem + n - 1) / n ))
echo "start $url have=$have rem=$rem parts=$n" >> "$log"
part() {
  local k=$1 a=$2 b=$3 p="$f.part$1"; local want=$((b - a + 1))
  : > "$p"
  for attempt in $(seq 1 400); do
    local got; got=$(stat -c %s "$p")
    [ "$got" -eq "$want" ] && return 0
    [ "$got" -gt "$want" ] && { echo "part $k overshoot" >> "$log"; return 1; }
    curl -s -S --fail -r "$((a + got))-$b" --speed-limit 20000 --speed-time 90 --connect-timeout 30 "$url" >> "$p" 2>>"$log"
    sleep 3
  done
  return 1
}
pids=()
for k in $(seq 0 $((n - 1))); do
  a=$((have + k * chunk)); b=$((a + chunk - 1)); [ $b -ge $total ] && b=$((total - 1))
  [ $a -gt $b ] && continue
  part "$k" "$a" "$b" & pids+=($!)
done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { echo "FAIL $url (a part failed)"; exit 1; }
for k in $(seq 0 $((n - 1))); do [ -f "$f.part$k" ] && cat "$f.part$k" >> "$f"; done
size=$(stat -c %s "$f")
[ "$size" = "$total" ] || { echo "FAIL $url size $size != $total"; exit 1; }
rm -f "$f".part*
echo "OK $url ($size bytes)"
