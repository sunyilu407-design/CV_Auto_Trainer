#!/usr/bin/env bash
# =============================================================================
# CV Auto Trainer — 魔搭（ModelScope）免费重置实例一键部署 & 持久化启动脚本
#
# 适用实例：
#   - 魔搭 CPU 实例（8核 32G，torch CPU）
#   - 魔搭 NVIDIA GPU 实例（24G CUDA）
#   - 魔搭 AMD GPU 实例（192G ROCm）
#
# 核心特性：
#   1. 所有个人数据（SQLite 数据库、上传图片、任务断点、日志）全部存放在 /mnt/workspace/cv_data
#   2. Python 业务依赖安装到持久化目录 /mnt/workspace/cv_pyuser_<cpu|cuda|rocm>，
#      严格保留容器内置的 torch（不覆盖 CUDA/ROCm PyTorch），容器重启重置后 5 秒秒启无需重装！
#   3. 单端口 8000 统一提供 Web UI + 后端 API + Worker 反代，直接在魔搭 PORTS 转发 8000 即可使用。
#
# 用法：
#   bash scripts/modelscope_up.sh              # 默认启动（自动检测 CPU / CUDA / ROCm）
#   bash scripts/modelscope_up.sh --reinstall  # 强制重装业务依赖
#   APP_PORT=8000 bash scripts/modelscope_up.sh
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_PORT="${APP_PORT:-8000}"
WORKER_PORT="${WORKER_PORT:-7860}"
REINSTALL=0
for arg in "$@"; do
  case "$arg" in
    --reinstall) REINSTALL=1 ;;
  esac
done

# 1. 确定持久化工作区（魔搭优先 /mnt/workspace）
if [ -n "${CV_AUTO_TRAINER_WORKSPACE_ROOT:-}" ]; then
  WS_ROOT="$CV_AUTO_TRAINER_WORKSPACE_ROOT"
elif [ -d "/mnt/workspace" ]; then
  WS_ROOT="/mnt/workspace"
else
  WS_ROOT="$ROOT_DIR/workspace_data"
fi

DATA_DIR="$WS_ROOT/cv_data"
LOG_DIR="$DATA_DIR/logs"
mkdir -p "$DATA_DIR" "$LOG_DIR" "$DATA_DIR/uploads"

# 2. 探测当前容器硬件架构（cpu / cuda / rocm），绝不混用不同硬件的依赖目录
HW_TAG="$(python3 - <<'PY'
try:
    import torch
    v = torch.__version__.lower()
    if getattr(torch.version, "hip", None) or "+rocm" in v:
        print("rocm")
    elif torch.cuda.is_available() or "+cu" in v:
        print("cuda")
    else:
        print("cpu")
except Exception:
    print("cpu")
PY
)"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PYTHONUSERBASE="$WS_ROOT/cv_pyuser_${HW_TAG}"
export PIP_CACHE_DIR="$WS_ROOT/cv_pip_cache"
export HF_HOME="$WS_ROOT/cv_hf_cache"
export HF_HUB_DISABLE_XET=1
export PATH="$PYTHONUSERBASE/bin:$PATH"
mkdir -p "$PYTHONUSERBASE" "$PIP_CACHE_DIR" "$HF_HOME"

# 优先使用项目里的 models/，否则使用 /mnt/workspace/models
if [ -z "${CV_AUTO_TRAINER_MODELS_DIR:-}" ]; then
  if [ -d "$ROOT_DIR/models" ]; then
    export CV_AUTO_TRAINER_MODELS_DIR="$ROOT_DIR/models"
  else
    export CV_AUTO_TRAINER_MODELS_DIR="$WS_ROOT/models"
  fi
fi

# 3. 加载或生成持久化 .env（避免容器重置后随机密钥变化导致旧 token/加密设置失效）
ENV_FILE="$DATA_DIR/.env"
if [ ! -f "$ENV_FILE" ]; then
  RAND_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
  RAND_CB="$(python3 -c 'import secrets; print(secrets.token_hex(16))')"
  cat > "$ENV_FILE" <<EOF
CV_AUTO_TRAINER_SECRET_KEY=${RAND_SECRET}
CV_AUTO_TRAINER_WORKER_CALLBACK_SECRET=${RAND_CB}
CV_AUTO_TRAINER_ADMIN_USERNAME=admin
CV_AUTO_TRAINER_ADMIN_PASSWORD=admin123456
EOF
  echo "[初始化] 已生成持久化配置文件：$ENV_FILE（默认账号 admin / admin123456，可自行修改）"
fi
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

export CV_AUTO_TRAINER_WORKSPACE_DIR="$DATA_DIR"
export CV_AUTO_TRAINER_DB_URL="sqlite:///$DATA_DIR/cv_auto_trainer.db"
export CV_AUTO_TRAINER_UPLOAD_ROOT="$DATA_DIR/uploads"
export CV_AUTO_TRAINER_BACKEND_URL="http://127.0.0.1:${APP_PORT}"
export CV_AUTO_TRAINER_WORKER_URL="http://127.0.0.1:${WORKER_PORT}"
export CV_AUTO_TRAINER_WORKER_HOST="127.0.0.1"
export CV_AUTO_TRAINER_WORKER_PORT="${WORKER_PORT}"
export CV_AUTO_TRAINER_WORKER_AUTO_PREPARE="${CV_AUTO_TRAINER_WORKER_AUTO_PREPARE:-off}"
export CV_AUTO_TRAINER_USE_SYSTEM_PYTHON=1

echo "============================================================"
echo " CV Auto Trainer 魔搭一键部署"
echo " 硬件模式  : ${HW_TAG} ($(python3 -c 'import torch; print(torch.__version__, "GPU=" + str(torch.cuda.is_available()))' 2>/dev/null || echo 'no-torch'))"
echo " 持久化目录: ${DATA_DIR} (SQLite)"
echo " 依赖缓存  : ${PYTHONUSERBASE}"
echo " 模型目录  : ${CV_AUTO_TRAINER_MODELS_DIR}"
echo "============================================================"

# 4. 安装缺失业务依赖到持久化 PYTHONUSERBASE（严格过滤 torch/torchvision/torchaudio！）
NEED_INSTALL=$REINSTALL
if [ "$NEED_INSTALL" -eq 0 ]; then
  if ! python3 -c "import fastapi, uvicorn, sqlalchemy, alembic, websockets, PIL, ultralytics, albumentations, clip, cv2, transformers" 2>/dev/null; then
    NEED_INSTALL=1
  fi
fi

if [ "$NEED_INSTALL" -eq 1 ]; then
  echo "[依赖] 正在安装业务依赖到持久化目录（自动跳过 torch 保护镜像原生 GPU 环境）..."
  TMP_REQ="/tmp/cv_worker_req_notorch.txt"
  grep -viE '^\s*torch(vision|audio)?(\s|[=<>!~]|$)' "$ROOT_DIR/worker/requirements.txt" > "$TMP_REQ"
  PIP_EXTRA=""
  if [ -n "${PIP_INDEX_URL:-}" ]; then
    PIP_EXTRA="-i $PIP_INDEX_URL"
  fi
  python3 -m pip install --user $PIP_EXTRA -r "$ROOT_DIR/backend/requirements.txt"
  python3 -m pip install --user $PIP_EXTRA -r "$TMP_REQ"
else
  echo "[依赖] 持久化目录已有完整依赖，跳过安装（秒启）。"
fi

# 5. 检查前端构建产物（建议在本地或 CPU 实例构好 frontend/dist，GPU 实例免装 Node 直接用）
if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[前端] 未检测到 frontend/dist，正在构建前端..."
    (cd "$ROOT_DIR/frontend" && npm ci && npm run build)
  else
    echo "[提示] 未找到 frontend/dist 且当前环境无 npm，仅提供后端 API；请在本地或 CPU 机运行 'cd frontend && npm ci && npm run build' 后拷贝 dist/。"
  fi
fi
export CV_AUTO_TRAINER_FRONTEND_DIST="$ROOT_DIR/frontend/dist"

# 6. 数据库迁移（SQLite）
echo "[数据库] 执行 Alembic 迁移..."
(cd "$ROOT_DIR/backend" && python3 -m alembic upgrade head)

# 7. 若已有旧进程，先停止
if [ -f "$DATA_DIR/.pids" ]; then
  bash "$ROOT_DIR/scripts/modelscope_down.sh" >/dev/null 2>&1 || true
fi

# 8. 后台启动 Worker 与 Backend
echo "[启动] 启动 Worker (127.0.0.1:${WORKER_PORT})..."
(cd "$ROOT_DIR/worker" && nohup python3 -X utf8 main.py > "$LOG_DIR/worker.log" 2>&1 & echo $! > "$DATA_DIR/.worker.pid")

echo "[启动] 启动 Backend + Web UI (0.0.0.0:${APP_PORT})..."
(cd "$ROOT_DIR/backend" && nohup python3 -X utf8 -m uvicorn main:app --host 0.0.0.0 --port "$APP_PORT" > "$LOG_DIR/backend.log" 2>&1 & echo $! > "$DATA_DIR/.backend.pid")

cat > "$DATA_DIR/.pids" <<EOF
worker=$(cat "$DATA_DIR/.worker.pid")
backend=$(cat "$DATA_DIR/.backend.pid")
EOF

# 9. 等待健康检查
echo -n "[检查] 等待服务就绪"
for _ in $(seq 1 30); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${APP_PORT}/api/health', timeout=2)" 2>/dev/null; then
    echo " OK!"
    break
  fi
  echo -n "."
  sleep 1
done

echo ""
echo "============================================================"
echo " 启动完成！"
echo " 访问地址  : http://127.0.0.1:${APP_PORT}"
echo " 魔搭访问  : 点击控制台底部「PORTS」转发端口 ${APP_PORT}（单端口含前端+后端+Worker）"
echo " 默认登录  : ${CV_AUTO_TRAINER_ADMIN_USERNAME} / ${CV_AUTO_TRAINER_ADMIN_PASSWORD}（详见 $ENV_FILE）"
echo " 查看日志  : tail -f $LOG_DIR/backend.log $LOG_DIR/worker.log"
echo " 停止服务  : bash scripts/modelscope_down.sh"
echo " 环境体检  : python3 cli.py doctor"
echo "============================================================"
