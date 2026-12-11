"""统一本地模型目录管理：支持“联网机预下载 → 拷贝 models/ 到离线机直接使用”。

默认目录：<project_root>/models/（可用环境变量 CV_AUTO_TRAINER_MODELS_DIR 覆盖）
目录结构：
  models/
    ultralytics/   # yolov8s-world.pt, yolov8n.pt, yolov8s.pt, yolo11s.pt ...
    clip/          # ViT-B-32.pt
    huggingface/   # HuggingFace hub 缓存（models--<org>--<repo>/snapshots/...）

查找时优先读项目 models/，同时兼容历史路径（worker/、~/.cache/clip、~/.cache/huggingface/hub）。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKER_ROOT = Path(__file__).resolve().parents[1]


def get_models_dir() -> Path:
    env = os.getenv("CV_AUTO_TRAINER_MODELS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return PROJECT_ROOT / "models"


def get_ultralytics_dir() -> Path:
    return get_models_dir() / "ultralytics"


def get_clip_dir() -> Path:
    return get_models_dir() / "clip"


def get_local_hf_hub_dir() -> Path:
    return get_models_dir() / "huggingface"


def get_system_hf_hub_dir() -> Path:
    if os.getenv("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    hf_home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    return hf_home / "hub"


def resolve_ultralytics_weight(weight_name: str) -> str:
    """按优先级查找本地 YOLO 权重文件；均不存在时返回原名（由 Ultralytics 自行下载）。"""
    p = Path(weight_name)
    if p.is_absolute() and p.is_file():
        return str(p)
    name = p.name
    candidates = [
        get_ultralytics_dir() / name,
        WORKER_ROOT / name,
        PROJECT_ROOT / name,
        Path.cwd() / name,
    ]
    for cand in candidates:
        if cand.is_file() and cand.stat().st_size > 0:
            return str(cand.resolve())
    return weight_name


def sync_ultralytics_weight_to_store(weight_name: str) -> Optional[Path]:
    """如果权重在 worker/ 或 cwd 下载完成，同步一份到 models/ultralytics/ 便于离线迁移。"""
    target = get_ultralytics_dir() / Path(weight_name).name
    if target.is_file() and target.stat().st_size > 0:
        return target
    found = resolve_ultralytics_weight(weight_name)
    src = Path(found)
    if src.is_file() and src.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        return target
    return None


def resolve_clip_weight(filename: str = "ViT-B-32.pt") -> Optional[Path]:
    """查找本地 CLIP 权重（优先 models/clip/，兼容 ~/.cache/clip/）。"""
    for cand in (get_clip_dir() / filename, Path("~/.cache/clip").expanduser() / filename):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand.resolve()
    return None


def ensure_clip_cache_synced(filename: str = "ViT-B-32.pt") -> Optional[Path]:
    """双向同步 models/clip/<filename> 与 ~/.cache/clip/<filename>，保证离线时 clip.load 命中缓存。"""
    store_file = get_clip_dir() / filename
    sys_file = Path("~/.cache/clip").expanduser() / filename
    if store_file.is_file() and store_file.stat().st_size > 0:
        if not sys_file.is_file() or sys_file.stat().st_size != store_file.stat().st_size:
            sys_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(store_file, sys_file)
        return store_file
    if sys_file.is_file() and sys_file.stat().st_size > 0:
        store_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sys_file, store_file)
        return store_file
    return None


def check_hf_repo_cache(
    repo_dir: Path,
    required_files: Iterable[str] = ("config.json",),
) -> dict:
    """校验 HuggingFace 仓库缓存是否真正完整（有完整 snapshot 且无 .incomplete/.lock 残留）。"""
    incomplete_files: list[str] = []
    complete_snapshots: list[str] = []
    snapshot_count = 0

    if repo_dir.is_dir():
        incomplete_files = [
            str(item.relative_to(repo_dir))
            for item in repo_dir.rglob("*")
            if item.is_file() and (item.name.endswith(".incomplete") or item.name.endswith(".lock"))
        ]
        # 既支持 HF 标准 hub 结构（snapshots/<rev>/），也支持用户直接把模型文件放进目录
        candidate_dirs: list[Path] = []
        snapshots_dir = repo_dir / "snapshots"
        if snapshots_dir.is_dir():
            candidate_dirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
        else:
            candidate_dirs = [repo_dir]

        for snap in candidate_dirs:
            snapshot_count += 1
            has_required = all((snap / req).is_file() for req in required_files)
            has_weights = any(
                item.is_file() and item.suffix in {".bin", ".safetensors", ".pt"}
                for item in snap.rglob("*")
            )
            if has_required and has_weights:
                complete_snapshots.append(str(snap))

    return {
        "installed": bool(complete_snapshots) and not incomplete_files,
        "incomplete_files": incomplete_files,
        "complete_snapshots": complete_snapshots,
        "snapshot_count": snapshot_count,
    }


def resolve_hf_repo_dir(repo_id: str, required_files: Iterable[str] = ("config.json",)) -> tuple[Path, dict]:
    """按优先级检查 models/huggingface/ 与系统 HF 缓存，返回 (命中的目录, 校验详情)。"""
    folder = f"models--{repo_id.replace('/', '--')}"
    local_dir = get_local_hf_hub_dir() / folder
    sys_dir = get_system_hf_hub_dir() / folder

    local_details = check_hf_repo_cache(local_dir, required_files)
    if local_details["installed"]:
        return local_dir, local_details
    sys_details = check_hf_repo_cache(sys_dir, required_files)
    if sys_details["installed"]:
        return sys_dir, sys_details
    # 都没完整安装时，优先返回已存在（可能有 incomplete）的目录，方便前端展示真实状态
    if local_dir.exists():
        return local_dir, local_details
    return sys_dir, sys_details
