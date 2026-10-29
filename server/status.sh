#!/usr/bin/env bash
# status.sh - one-look health check of all collectors, disk and memory.
echo "== services"; systemctl list-units --type=service --all --no-pager | grep -i -e binance -e collect -e lob
for d in /home/ubuntu/binance_lob/*/data /home/ubuntu/binance_lob/data; do
  [ -d "$d" ] || continue
  echo "== $d"; ls -la "$d"/depth10 "$d"/diffdepth 2>/dev/null | grep "$(date -u +%F)"
done
echo "== disk"; df -h / | tail -1
echo "== data size"; du -sh /home/ubuntu/binance_lob/* 2>/dev/null
echo "== memory"; free -m | head -2
echo "== last compression"; tail -5 /home/ubuntu/binance_lob/compress.log 2>/dev/null
