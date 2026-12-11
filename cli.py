#!/usr/bin/env python3
"""CV Auto Trainer 统一命令行。

    python cli.py setup            # 创建 .venv、安装后端依赖、执行数据库迁移
    python cli.py start [--worker] # 启动后端（可选同时启动 Worker）
    python cli.py stop             # 停止由本 CLI 启动的进程
    python cli.py status           # 查看运行状态
    python cli.py migrate          # 仅执行数据库迁移
    python cli.py test             # 运行 pytest
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
WORKER = ROOT / "worker"
VENV = ROOT / ".venv"
PID_FILE = ROOT / ".cli_pids"
IS_WIN = os.name == "nt"


def _has_cuda_torch(py: str) -> bool:
    """检测目标 Python 是否已安装 GPU 版 PyTorch（支持 NVIDIA CUDA 与 AMD ROCm）。"""
    try:
        code = (
            "import torch; "
            "v = torch.__version__.lower(); "
            "ok = torch.cuda.is_available() or ('+cu' in v) or ('+rocm' in v) or bool(getattr(torch.version, 'hip', None)); "
            "print('1' if ok else '0')"
        )
        out = subprocess.check_output([py, "-c", code], stderr=subprocess.DEVNULL, text=True, timeout=15).strip()
        return out == "1"
    except Exception:
        return False


def venv_python(force_system: bool = False) -> str:
    """解析运行所用的 Python。若当前系统 Python 带 CUDA 而 .venv 不带，优先使用系统 Python 防退化为 CPU。"""
    if force_system or os.getenv("CV_AUTO_TRAINER_USE_SYSTEM_PYTHON", "").strip().lower() in ("1", "true", "yes"):
        return sys.executable
    exe = VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")
    if exe.exists():
        if _has_cuda_torch(sys.executable) and not _has_cuda_torch(str(exe)):
            print("[警告] 检测到系统 Python 具备 CUDA 支持，但项目 .venv 为 CPU 版 PyTorch；自动改用系统 Python。")
            return sys.executable
        return str(exe)
    return sys.executable


def _filter_torch_requirements(req_path: Path) -> Path:
    """过滤 requirements.txt 中的 torch/torchvision/torchaudio，避免覆盖云端 GPU 镜像自带的 CUDA PyTorch。"""
    torch_pkg = re.compile(r"^\s*torch(vision|audio)?(\s|[=<>!~]|$)", re.IGNORECASE)
    lines = [
        line for line in req_path.read_text(encoding="utf-8").splitlines()
        if not torch_pkg.match(line)
    ]
    tmp = Path(tempfile.gettempdir()) / "cv_auto_trainer_worker_req_notorch.txt"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp


def run(cmd: list[str], cwd: Path = ROOT, env: dict | None = None) -> int:
    print("$", " ".join(cmd))
    return subprocess.call(cmd, cwd=cwd, env={**os.environ, **(env or {})})


def cmd_setup(args) -> int:
    use_system = args.system_python or _has_cuda_torch(sys.executable)
    if use_system:
        py = sys.executable
        if not args.system_python:
            print(f"[CUDA 保护] 检测到当前系统 Python ({py}) 已内置 CUDA PyTorch，跳过创建 .venv 以避免丢失 GPU 支持。")
    else:
        if not VENV.exists():
            print(f"创建虚拟环境 {VENV}")
            venv.create(VENV, with_pip=True)
        py = venv_python()

    if run([py, "-m", "pip", "install", "-r", str(BACKEND / "requirements.txt")]) != 0:
        return 1
    if args.worker:
        keep_torch = args.keep_torch or _has_cuda_torch(py)
        req = WORKER / "requirements.txt"
        if keep_torch:
            print("[CUDA 保护] 保留已有 PyTorch（自动跳过 requirements.txt 中的 torch/torchvision/torchaudio）。")
            req = _filter_torch_requirements(req)
        if run([py, "-m", "pip", "install", "-r", str(req)]) != 0:
            return 1
    return cmd_migrate(args)


def cmd_doctor(_args) -> int:
    """检查当前机器的 Python、CUDA/GPU、依赖包、模型仓库状态。"""
    py = venv_python()
    script = (
        "import importlib, json, sys\n"
        "sys.path[:0] = ['worker', 'backend']\n"
        "from pipeline.gpu_manager import get_hardware_report\n"
        "from pipeline.stage2_labeler import get_model_cache_status\n"
        "hw = get_hardware_report()\n"
        "print('=== CV Auto Trainer 环境体检 ===')\n"
        "print('Python      :', sys.executable)\n"
        "print('PyTorch     :', hw.get('torchVersion'))\n"
        "print('计算设备    :', hw.get('device'), '-', hw.get('name'), f\"({hw.get('totalMemoryGB')} GB)\")\n"
        "if hw.get('cudaMismatch'):\n"
        "    print('!! [严重警告] ' + str(hw.get('warning')))\n"
        "deps = {}\n"
        "for m in ('ultralytics', 'clip', 'albumentations', 'cv2', 'transformers', 'fastapi', 'alembic'):\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        deps[m] = getattr(mod, '__version__', 'OK')\n"
        "    except Exception:\n"
        "        deps[m] = 'MISSING'\n"
        "print('关键依赖    :', json.dumps(deps, ensure_ascii=False))\n"
        "st = get_model_cache_status()\n"
        "print('模型目录    :', st.get('models_dir'))\n"
        "for k in ('yolo_world', 'clip', 'moondream', 'locate_anything', 'eagle_vqa'):\n"
        "    print(f\"  - {k:15s}: {'就绪' if st[k]['installed'] else '未安装'}\")\n"
        "sys.exit(2 if hw.get('cudaMismatch') else 0)\n"
    )
    return run([py, "-X", "utf8", "-c", script], env={"PYTHONUTF8": "1"})


def cmd_migrate(_args) -> int:
    return run([venv_python(), "-m", "alembic", "upgrade", "head"], cwd=BACKEND)


def _read_pids() -> dict[str, int]:
    pids: dict[str, int] = {}
    if PID_FILE.exists():
        for line in PID_FILE.read_text().splitlines():
            name, _, pid = line.partition("=")
            if pid.isdigit():
                pids[name] = int(pid)
    return pids


def _alive(pid: int) -> bool:
    try:
        if IS_WIN:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
            return str(pid) in out
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def cmd_start(args) -> int:
    pids = _read_pids()
    env = {**os.environ, "PYTHONUTF8": "1"}
    py = venv_python()
    if "backend" not in pids or not _alive(pids["backend"]):
        if cmd_migrate(args) != 0:
            return 1
        p = subprocess.Popen(
            [py, "-X", "utf8", "-m", "uvicorn", "main:app", "--host", args.host, "--port", str(args.port)],
            cwd=BACKEND, env=env,
        )
        pids["backend"] = p.pid
        print(f"后端已启动 pid={p.pid} http://{args.host}:{args.port}")
    if args.worker and ("worker" not in pids or not _alive(pids["worker"])):
        p = subprocess.Popen([py, "-X", "utf8", "main.py"], cwd=WORKER, env=env)
        pids["worker"] = p.pid
        print(f"Worker 已启动 pid={p.pid}")
    PID_FILE.write_text("\n".join(f"{k}={v}" for k, v in pids.items()))
    return 0


def cmd_stop(_args) -> int:
    for name, pid in _read_pids().items():
        if not _alive(pid):
            continue
        print(f"停止 {name} pid={pid}")
        if IS_WIN:
            subprocess.call(["taskkill", "/PID", str(pid), "/T", "/F"])
        else:
            os.kill(pid, signal.SIGTERM)
    PID_FILE.unlink(missing_ok=True)
    return 0


def cmd_status(_args) -> int:
    pids = _read_pids()
    if not pids:
        print("未运行")
    for name, pid in pids.items():
        print(f"{name}: {'运行中' if _alive(pid) else '已退出'} (pid={pid})")
    return 0


def cmd_test(args) -> int:
    return run([venv_python(), "-m", "pytest", *args.pytest_args])


def cmd_download_models(args) -> int:
    """将必需模型提前下载/归集到项目根目录 models/，便于拷贝到离线环境直接使用。"""
    env = {"PYTHONUTF8": "1"}
    if args.hf_mirror:
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
    script = (
        "import json, sys\n"
        "sys.path.insert(0, 'worker')\n"
        "from pipeline.stage2_labeler import prepare_yolo_world_cache, prepare_moondream_cache, get_model_cache_status\n"
        "from utils.model_store import sync_ultralytics_weight_to_store, resolve_ultralytics_weight, get_models_dir\n"
        "from ultralytics import YOLO\n"
        "cfg = json.loads(sys.argv[1])\n"
        "print('[1/3] 准备 YOLO-World + CLIP ...', flush=True)\n"
        "prepare_yolo_world_cache(lambda n, s, m: print(f'  [{n}] {s}: {m}', flush=True))\n"
        "if cfg['include_moondream']:\n"
        "    print('[2/3] 准备 Moondream2 ...', flush=True)\n"
        "    prepare_moondream_cache(lambda n, s, m: print(f'  [{n}] {s}: {m}', flush=True))\n"
        "for w in cfg['train_models']:\n"
        "    print(f'[3/3] 准备训练基座模型 {w} ...', flush=True)\n"
        "    YOLO(resolve_ultralytics_weight(w))\n"
        "    sync_ultralytics_weight_to_store(w)\n"
        "st = get_model_cache_status()\n"
        "print('完成！本地模型目录：', get_models_dir())\n"
        "print('yolo_world:', st['yolo_world']['installed'], st['yolo_world']['selected_path'])\n"
        "print('clip:', st['clip']['installed'], st['clip']['cache']['path'])\n"
        "print('moondream:', st['moondream']['installed'], st['moondream']['cache']['path'])\n"
    )
    train_models = [w.strip() for w in args.train_models.split(",") if w.strip()]
    payload = json.dumps({"include_moondream": args.moondream, "train_models": train_models})
    return run([venv_python(), "-c", script, payload], env=env)


def cmd_export_task(args) -> int:
    """将单个任务打包为 .cvproj.zip（不含 API Key），方便拷贝到 GPU 机器续跑。"""
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, 'backend')\n"
        "from models.database import SessionLocal\n"
        "from models.db import Task\n"
        "from services.task_bundle import export_task_bundle\n"
        "cfg = json.loads(sys.argv[1])\n"
        "db = SessionLocal()\n"
        "try:\n"
        "    task = db.query(Task).filter(Task.id == cfg['task_id']).first()\n"
        "    if not task:\n"
        "        print('找不到任务:', cfg['task_id'], file=sys.stderr); sys.exit(1)\n"
        "    out = Path(cfg['output'] or f\"{task.id[:8]}.cvproj.zip\")\n"
        "    res = export_task_bundle(db, task, out, include_weights=cfg['include_weights'])\n"
        "    print('导出完成:', json.dumps(res, ensure_ascii=False))\n"
        "finally:\n"
        "    db.close()\n"
    )
    payload = json.dumps({"task_id": args.task_id, "output": args.output, "include_weights": args.include_weights})
    return run([venv_python(), "-X", "utf8", "-c", script, payload], env={"PYTHONUTF8": "1"})


def cmd_import_task(args) -> int:
    """导入 .cvproj.zip 单任务迁移包到本机数据库与 uploads 目录。"""
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, 'backend')\n"
        "from models.database import SessionLocal\n"
        "from models.db import User\n"
        "from services.task_bundle import import_task_bundle\n"
        "cfg = json.loads(sys.argv[1])\n"
        "db = SessionLocal()\n"
        "try:\n"
        "    user = db.query(User).order_by(User.id.asc()).first()\n"
        "    owner_id = user.id if user else 1\n"
        "    task, summary = import_task_bundle(db, owner_id, Path(cfg['bundle']), name_override=cfg['name'])\n"
        "    print('导入完成:', json.dumps(summary, ensure_ascii=False))\n"
        "finally:\n"
        "    db.close()\n"
    )
    payload = json.dumps({"bundle": str(Path(args.bundle).resolve()), "name": args.name})
    return run([venv_python(), "-X", "utf8", "-c", script, payload], env={"PYTHONUTF8": "1"})


def cmd_run_gpu(args) -> int:
    """无头批跑：在 GPU 机器直接执行剩余打标/增强/划分/训练阶段并写回数据库。"""
    script = (
        "import json, sys\n"
        "sys.path[:0] = ['backend', 'worker']\n"
        "from pipeline.headless_runner import run_task_headless\n"
        "cfg = json.loads(sys.argv[1])\n"
        "res = run_task_headless(**cfg)\n"
        "print('=== 批跑完成 ===')\n"
        "print(json.dumps(res, ensure_ascii=False, default=str))\n"
    )
    exports = [x.strip() for x in args.export.split(",") if x.strip()] if args.export else None
    payload = json.dumps({
        "task_id": args.task_id,
        "steps": args.steps,
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "engine": args.engine,
        "enable_vqa": args.vqa,
        "vqa_engine": args.vqa_engine,
        "enable_sam2_seg": args.sam2_seg,
        "export_formats": exports,
        "require_gpu": args.require_gpu,
        "output_bundle": args.output_bundle,
    })
    return run([venv_python(), "-X", "utf8", "-c", script, payload], env={"PYTHONUTF8": "1"})


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cli.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("setup", help="安装依赖并迁移数据库（自动保护已有 CUDA PyTorch）")
    s.add_argument("--worker", action="store_true", help="同时安装 Worker 依赖")
    s.add_argument("--system-python", action="store_true", help="直接使用当前系统 Python（推荐在魔搭/AutoDL GPU 镜像中使用，不建 .venv）")
    s.add_argument("--keep-torch", action="store_true", help="跳过 requirements.txt 中的 torch/torchvision/torchaudio，避免覆盖 CUDA 版")
    s.set_defaults(func=cmd_setup)

    sub.add_parser("doctor", help="检查 Python、CUDA/GPU、依赖和模型状态").set_defaults(func=cmd_doctor)

    s = sub.add_parser("migrate", help="执行数据库迁移")
    s.set_defaults(func=cmd_migrate)

    s = sub.add_parser("start", help="启动服务")
    s.add_argument("--worker", action="store_true")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_start)

    sub.add_parser("stop", help="停止服务").set_defaults(func=cmd_stop)
    sub.add_parser("status", help="查看状态").set_defaults(func=cmd_status)

    s = sub.add_parser("test", help="运行测试")
    s.add_argument("pytest_args", nargs="*")
    s.set_defaults(func=cmd_test)

    s = sub.add_parser("download-models", help="预下载模型到项目 models/ 目录（供离线部署）")
    s.add_argument("--moondream", action="store_true", help="同时下载 Moondream2 VQA 质检模型")
    s.add_argument("--train-models", default="yolov8n.pt,yolov8s.pt", help="预下载的训练基座模型，逗号分隔")
    s.add_argument("--hf-mirror", action="store_true", help="强制使用国内镜像 https://hf-mirror.com")
    s.set_defaults(func=cmd_download_models)

    s = sub.add_parser("export-task", help="导出单任务迁移包 .cvproj.zip（不含 API Key）")
    s.add_argument("task_id", help="要导出的任务 ID")
    s.add_argument("-o", "--output", default=None, help="输出压缩包路径")
    s.add_argument("--include-weights", action="store_true", help="同时打包已训练权重")
    s.set_defaults(func=cmd_export_task)

    s = sub.add_parser("import-task", help="导入单任务迁移包 .cvproj.zip 到本机")
    s.add_argument("bundle", help=".cvproj.zip 文件路径")
    s.add_argument("--name", default=None, help="自定义导入后的任务名称")
    s.set_defaults(func=cmd_import_task)

    s = sub.add_parser("run-gpu", help="无头 GPU 批跑：在租赁显卡机免开前端跑完剩余阶段")
    s.add_argument("task_id", help="任务 ID")
    s.add_argument("--steps", default="auto", help="要执行的步骤：auto 或逗号分隔 label,augment,prepare,train")
    s.add_argument("--model", default=None, help="覆盖训练底座模型，如 yolo11s.pt")
    s.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    s.add_argument("--imgsz", type=int, default=None, help="覆盖分辨率")
    s.add_argument("--batch", type=int, default=None, help="覆盖 Batch Size")
    s.add_argument("--engine", default="auto", help="打标引擎：auto / yolo_world / grounding_dino / locate_anything")
    s.add_argument("--vqa", action="store_true", help="开启 VQA 质检")
    s.add_argument("--vqa-engine", default="auto", help="VQA 引擎：auto / moondream / eagle_vqa")
    s.add_argument("--sam2-seg", action="store_true", help="启用 SAM 2.1 细化为 YOLO-Seg 多边形标注")
    s.add_argument("--export", default="", help="训练完自动导出的格式，逗号分隔如 onnx")
    s.add_argument("--require-gpu", action="store_true", help="无 GPU 时直接中止，防在显卡机误跑 CPU")
    s.add_argument("--output-bundle", default=None, help="完成后自动导出含权重的 .cvproj.zip 路径")
    s.set_defaults(func=cmd_run_gpu)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
