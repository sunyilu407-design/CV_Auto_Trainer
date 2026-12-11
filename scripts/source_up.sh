#!/usr/bin/env bash
# =============================================================================
# 通用 Linux / macOS 源码一键启动脚本（默认 SQLite，单端口 8000）
# 适合普通个人电脑或独立 Linux 服务器；魔搭免费重置实例请使用 scripts/modelscope_up.sh
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CV_AUTO_TRAINER_WORKSPACE_ROOT="${CV_AUTO_TRAINER_WORKSPACE_ROOT:-$ROOT_DIR/workspace_data}"
exec bash "$ROOT_DIR/scripts/modelscope_up.sh" "$@"
