#!/usr/bin/env bash
# compress_days.sh - gzip the finished daily CSV files of every collector under /home/ubuntu/binance_lob,
# check each archive (gzip test + uncompressed size equals the original), record its SHA-256 in the
# data folder's SHA256SUMS.txt, and - only with --delete-raw - remove the raw CSV once it is verified
# and at least 2 days old. Today's files (still being written) are never touched.
#   ./compress_days.sh                 compress + verify, keep raw files
#   ./compress_days.sh --delete-raw    compress + verify, remove verified raw files older than 2 days
set -u
ROOT=/home/ubuntu/binance_lob
TODAY=$(date -u +%Y-%m-%d)
KEEP_FROM=$(date -u -d '2 days ago' +%Y-%m-%d)
DELETE=0; [ "${1:-}" = "--delete-raw" ] && DELETE=1
echo "== $(date -u '+%F %T') UTC  compress_days (delete raw: $DELETE)"
find "$ROOT" -type f -name '*_20[0-9][0-9]-[0-9][0-9]-[0-9][0-9].csv' | sort | while read -r f; do
  d=$(basename "$f" .csv); d=${d##*_}
  [[ "$d" < "$TODAY" ]] || continue
  if [ ! -f "$f.gz" ]; then
    nice -n 10 gzip -k -6 "$f" || { echo "gzip FAILED: $f"; rm -f "$f.gz"; continue; }
  fi
  if gzip -t "$f.gz" 2>/dev/null && [ "$(gzip -cd "$f.gz" | wc -c)" = "$(stat -c %s "$f")" ]; then
    top=$(dirname "$(dirname "$f")"); rel=${f#"$top"/}
    grep -qF " $rel.gz" "$top/SHA256SUMS.txt" 2>/dev/null || (cd "$top" && sha256sum "$rel.gz" >> SHA256SUMS.txt)
    if [ $DELETE = 1 ] && [[ "$d" < "$KEEP_FROM" ]]; then rm -f "$f" && echo "verified, raw removed: $rel"; fi
  else
    echo "VERIFY FAILED (raw kept, archive removed): $f"; rm -f "$f.gz"
  fi
done
df -h / | tail -1
