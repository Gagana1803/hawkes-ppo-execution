#!/usr/bin/env bash
# setup_collectors.sh - start extra Binance collectors as systemd services next to the existing BTC one.
#   ./setup_collectors.sh ETHUSDT SOLUSDT
# The existing BTCUSDT collector service is not touched.
set -e
cd /home/ubuntu/binance_lob
[ $# -ge 1 ] || { echo "usage: $0 SYMBOL [SYMBOL ...]"; exit 1; }
PY=$(command -v python3)
if ! "$PY" -c "import websockets" 2>/dev/null; then
  echo "installing websockets for $PY"
  "$PY" -m pip install --user websockets 2>/dev/null || "$PY" -m pip install --user --break-system-packages websockets \
    || sudo apt-get install -y python3-websockets
fi
"$PY" -c "import websockets; print('websockets', websockets.__version__)"
sed "s#__PY__#$PY#" binance-lob@.service | sudo tee /etc/systemd/system/binance-lob@.service >/dev/null
chmod +x compress_days.sh
sudo systemctl daemon-reload
for s in "$@"; do sudo systemctl enable --now "binance-lob@${s^^}"; done
echo "waiting 20 s for the first data ..."; sleep 20
for s in "$@"; do
  S=${s^^}; L=${S,,}
  echo "---- $S"; systemctl is-active "binance-lob@$S"
  ls -la "/home/ubuntu/binance_lob/$L/data/depth10" "/home/ubuntu/binance_lob/$L/data/diffdepth" 2>/dev/null | tail -n +2
  tail -3 "/home/ubuntu/binance_lob/$L/data/log/${S}_events_$(date -u +%F).csv" 2>/dev/null
done
free -m | head -2; df -h / | tail -1
