#!/usr/bin/env bash
# install_compress_cron.sh - run compress_days.sh every day at 00:30 UTC (after midnight rotation).
#   ./install_compress_cron.sh             compress + verify, keep raw files
#   ./install_compress_cron.sh --delete-raw  also remove verified raw files older than 2 days
set -e
LINE="30 0 * * * /home/ubuntu/binance_lob/compress_days.sh ${1:-} >> /home/ubuntu/binance_lob/compress.log 2>&1"
( crontab -l 2>/dev/null | grep -v compress_days.sh ; echo "$LINE" ) | crontab -
echo "installed:"; crontab -l | grep compress_days.sh
