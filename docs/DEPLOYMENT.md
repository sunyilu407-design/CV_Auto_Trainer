# CV Auto Trainer 部署指南

本项目同时支持 **源码部署（默认 SQLite）** 与 **Docker 部署（默认 PostgreSQL 16）**，两种方式均为 **单端口 `8000` 统一入口**（内置前端 Web UI + 后端 API + Worker HTTP/WebSocket 反代 `/worker-api/*` 与 `/ws`）。

---

## 一、部署方式对比

| 场景 | 推荐方式 | 数据库 | 端口 | 特点 |
|---|---|---|---|---|
| **魔搭免费重置实例**（CPU 32G / NVIDIA 24G / AMD 192G） | `bash scripts/modelscope_up.sh` | SQLite（`/mnt/workspace/cv_data/`） | 单端口 `8000` | 依赖与数据全落 `/mnt/workspace`，容器重置后 **5 秒秒启免重装**；自动保护内置 CUDA/ROCm PyTorch |
| **个人电脑 / 独立服务器（带 Docker）** | `docker compose up -d --build` | PostgreSQL 16 | 单端口 `8000` | 一键起库 + 后端 + 前端；加 `-f docker-compose.gpu.yml` 可全容器跑 NVIDIA GPU Worker |
| **普通 Linux / macOS 源码部署** | `bash scripts/source_up.sh` | SQLite（`workspace_data/cv_data/`） | 单端口 `8000` | 无需 Docker，单脚本一键跑起 |
| **Windows 本地源码部署** | `python cli.py setup --worker` + `python cli.py start --worker` | SQLite | `8000`（或开发态前端 `5173`） | 跨平台 CLI，支持 `cli.py doctor` 体检 |

---

## 二、魔搭免费实例两阶段实战（强烈推荐）

你的魔搭账号有 3 个互补免费实例，全部共享 `/mnt/workspace`：
1. **CPU 实例**（8核 32G，长期有效，torch CPU）→ 做上传、VLM 意图协商、手动种子框、小样本验证、下载模型。
2. **NVIDIA GPU 实例**（24G 显存，36 小时，CUDA 13 + torch 2.13）→ 跑正式 YOLO/RT-DETR 训练、Grounding DINO、Moondream2 质检。
3. **AMD GPU 实例**（192G 显存，100 小时，ROCm 7.2 + torch 2.12）→ 100 小时超长额度，大显存可轻松跑 **Eagle2.5-8B**、**LocateAnything-3B**、大 batch 训练！

### 阶段一：准备代码与离线包（在自己电脑做好一次）
1. 在自己电脑提前构好前端（这样魔搭 GPU 实例完全不用装 Node.js）：
   ```bash
   cd frontend && npm ci && npm run build
   ```
2. 把项目目录（含 `frontend/dist/` 与 `models/`）上传或同步到魔搭共享盘 `/mnt/workspace/CV_Auto_Trainer/`。

### 阶段二：在免费 CPU 实例启动（开发与准备需求）
```bash
cd /mnt/workspace/CV_Auto_Trainer
bash scripts/modelscope_up.sh
```
- 首次运行会把非 `torch` 业务包安装到持久化目录 `/mnt/workspace/cv_pyuser_cpu`（约 1~2 分钟）；以后每次容器重置再跑该命令，**5 秒直接启动**。
- 打开魔搭底部 **「PORTS」** 转发端口 `8000`，浏览器访问（默认账号 `admin` / `admin123456`，密码保存在 `/mnt/workspace/cv_data/.env`）。
- 在网页里上传图片、完成 VLM 需求协商、能力草案、种子标注，点顶部 **「保存进度」** 后即可关闭 CPU 实例。

### 阶段三：切到 24G NVIDIA GPU 或 192G AMD GPU 实例接续训练
```bash
cd /mnt/workspace/CV_Auto_Trainer
bash scripts/modelscope_up.sh
```
- 脚本会自动识别为 `cuda` 或 `rocm`，自动隔离到独立的 `/mnt/workspace/cv_pyuser_cuda` / `cv_pyuser_rocm`，**绝对不覆盖镜像自带的 CUDA/ROCm PyTorch**！
- 跑一次体检确认 GPU 生效：
  ```bash
  python3 cli.py doctor
  ```
- 打开 **PORTS → 8000**，点击右上角 **「我的任务」→「继续任务」**：
  - 顶部状态栏会显示 🟢 `GPU: ... (24GB / 192GB)`
  - 训练配置页会弹出绿色提示条，点击 **「一键应用 GPU 推荐配置」** 即可跑正式训练（或用 `python3 cli.py run-gpu <task_id> --require-gpu --model yolo11s.pt --epochs 50 --batch 16 --export onnx` 免开网页直跑，极致省 GPU 额度！）。
- 训练完在「我的任务」点「导出迁移包（勾选包含权重）」或在「算法交付」下载 `best.pt` / `best.onnx`，然后关闭 GPU 实例。

---

## 三、Docker 一键部署（默认 PostgreSQL 16）

适合安装了 Docker Desktop（Windows / macOS）或 Linux Docker 的机器：

```bash
cp .env.example .env
# 编辑 .env 修改管理员密码、SECRET_KEY 与 PostgreSQL 密码
```

### 模式 A：默认一键全容器部署（PostgreSQL + 后端 + 前端 + CPU Worker）
```bash
docker compose up -d --build
# 浏览器直接打开 http://localhost:8000（Backend 自动连接容器内 http://worker:7860，开箱即用）
```
> 国内网络加速：可在 `.env` 中加入 `PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple` 与 `HF_ENDPOINT=https://hf-mirror.com`。

### 模式 B：全容器 NVIDIA GPU 部署（Linux / WSL2 + NVIDIA Container Toolkit）
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
# 自动把 Worker 切换为 CUDA 12.4 镜像并挂载全部 GPU（8GB shm 避免 PyTorch DataLoader 报错）
```

### 模式 C（可选）：仅容器跑库与后端，宿主机跑 Worker（如 Mac Apple Silicon MPS）
```bash
CV_AUTO_TRAINER_WORKER_URL=http://host.docker.internal:7860 docker compose up -d --build db backend
python cli.py start --worker
```

> 数据持久化：PostgreSQL 数据在 `pgdata` 卷中；上传图片与训练结果挂载在宿主机 `./backend/uploads`；预下载模型挂载在 `./models`。

---

## 四、通用本地源码部署（默认 SQLite）

- **Linux / macOS**：
  ```bash
  bash scripts/source_up.sh
  # 访问 http://127.0.0.1:8000
  ```
- **Windows**：
  ```powershell
  python cli.py setup --worker
  cd frontend; npm ci; npm run build; cd ..
  python cli.py start --worker
  # 访问 http://127.0.0.1:8000
  ```
