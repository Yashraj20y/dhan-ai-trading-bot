#!/data/data/com.termux/files/usr/bin/bash
# 24/7 Termux background launcher with Android WakeLock and auto-restart
cd "$(dirname "$0")" || exit 1

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock
  echo "[Termux] WakeLock enabled (keeps scanner alive when screen is off)"
fi

export PYTHONPATH="$(pwd)/src"
PY_BIN="${PYTHON_BIN:-python}"

while true; do
  echo "[Termux] Starting Dhan AI Trading Bot on 0.0.0.0:8080..."
  "$PY_BIN" -m uvicorn dhan_bot.asgi:app --host 0.0.0.0 --port 8080
  echo "[Termux] Server exited — restarting in 2s..."
  sleep 2
done
