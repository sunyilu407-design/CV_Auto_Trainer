# CV Auto Trainer

面向「一人公司」的零代码 CV 模型训练平台：上传样板图和口语描述，自动完成意图解析、打标、增强、训练与交付。

完整设计见 [docs/CV_Auto_Trainer_ARCHITECTURE.md](docs/CV_Auto_Trainer_ARCHITECTURE.md)，部署指南（含魔搭 CPU/CUDA/ROCm 持久化部署与 Docker PostgreSQL 部署）见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)，优化计划与进度见 [docs/IMPROVEMENT_PLAN.md](docs/IMPROVEMENT_PLAN.md)。

## 目录

| 目录 | 说明 |
|------|------|
| `backend/` | FastAPI 后端（路由、服务、数据库、Alembic 迁移 `migrations/`） |
| `worker/` | 本地 Worker：打标、增强、本地训练，GPU 显存安全管理 |
| `frontend/` | React + TypeScript + Vite 前端 |
| `cloud_scripts/` | 云端训练脚本 |
| `scripts/` | 各平台启动脚本 |
| `tests/`、`worker/tests/` | 测试 |

## 快速开始

```bash
python cli.py setup            # 创建 .venv、安装后端依赖、迁移数据库
python cli.py setup --worker   # 同时安装 Worker 依赖（自动保护已有 CUDA PyTorch）
python cli.py setup --worker --system-python --keep-torch  # 魔搭/AutoDL GPU 容器推荐
python cli.py doctor           # 体检 Python、CUDA/GPU、依赖和 models/ 状态
python cli.py download-models --moondream --hf-mirror      # 预下载模型到 models/ 供离线部署
python cli.py start --worker   # 启动后端（:8000）与 Worker
python cli.py status
python cli.py stop
```

### 跨机器两阶段工作流（CPU 准备 → GPU 续跑）

- **共享盘模式**（如魔搭 CPU ↔ 24G GPU 实例）：设置 `CV_AUTO_TRAINER_WORKSPACE_DIR=/mnt/workspace/cv_data`，代码、数据库、`uploads/` 与 `models/` 全放共享盘；切到 GPU 实例后用 `--system-python --keep-torch` 装业务包，启动后在前端「我的任务」直接续跑。
- **跨电脑打包迁移**：在前端「我的任务」或 CLI 执行 `python cli.py export-task <task_id> -o demo.cvproj.zip`（自动排除 API Key），拷到有显卡机器后执行 `python cli.py import-task demo.cvproj.zip` 或在前端导入。
- **无头 GPU 批跑**（免开网页省租赁时长）：
  ```bash
  python cli.py run-gpu <task_id> --require-gpu --model yolo11s.pt --epochs 80 --batch 16 --imgsz 640 --export onnx
  ```

启动前请设置 `CV_AUTO_TRAINER_SECRET_KEY`、`CV_AUTO_TRAINER_ADMIN_PASSWORD`，不要使用默认值。

前端：`cd frontend && npm ci && npm run dev`。

## Docker（默认 PostgreSQL 16 + 后端 + 内置前端 + Worker 全栈部署，单端口 8000）

```bash
cp .env.example .env                    # 修改密码与密钥（国内构建可加 PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple）
docker compose up -d --build            # 默认一键启动 PostgreSQL + Backend + Frontend + CPU Worker
# 若为 Linux/WSL2 + NVIDIA GPU 全容器部署（自动切换 CUDA Worker 并挂载 GPU）：
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

## 魔搭（ModelScope）免费重置实例一键部署（默认 SQLite + `/mnt/workspace` 持久化）

```bash
bash scripts/modelscope_up.sh           # 自动识别 CPU / NVIDIA CUDA / AMD ROCm，保留镜像自带 torch
bash scripts/modelscope_down.sh         # 停止服务
```

容器重启重置后再次执行 `bash scripts/modelscope_up.sh` 即可秒启（业务依赖与 SQLite 数据全保存在 `/mnt/workspace`）。详细步骤见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。

## 数据库迁移

```bash
cd backend
alembic upgrade head                          # 新库建表
alembic stamp head                            # 旧库纳入版本管理（只需一次）
alembic revision --autogenerate -m "说明"     # 修改 models/db.py 后生成迁移
```

## 测试

```bash
python cli.py test        # 等价于 python -m pytest
```

测试依赖：`pip install pytest alembic numpy pillow`。`tests/test_integration.py` 是需要完整环境的端到端脚本，不在默认 pytest 范围内。

## 数据集格式工具

`worker/utils/dataset_formats.py` 支持 YOLO 与 COCO / Pascal VOC 互转，`box_filter.py` 提供置信度/面积过滤与 NMS，`frame_dedup.py` 提供视频抽帧 SSIM 去重。
