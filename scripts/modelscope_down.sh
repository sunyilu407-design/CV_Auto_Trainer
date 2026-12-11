#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -n "${CV_AUTO_TRAINER_WORKSPACE_ROOT:-}" ]; then
  WS_ROOT="$CV_AUTO_TRAINER_WORKSPACE_ROOT"
elif [ -d "/mnt/workspace" ]; then
  WS_ROOT="/mnt/workspace"
else
  WS_ROOT="$ROOT_DIR/workspace_data"
fi
DATA_DIR="$WS_ROOT/cv_data"

for name in backend worker; do
  pidfile="$DATA_DIR/.${name}.pid"
  if [ -f "$pidfile" ]; then
    pid="$(cat "$pidfile")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "停止 ${name} (pid=${pid})"
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$pidfile"
  fi
done
rm -f "$DATA_DIR/.pids"
echo "服务已停止。"
