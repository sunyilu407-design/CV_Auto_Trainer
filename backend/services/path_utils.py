"""跨机器路径可移植工具。

支持：
1. 统一工作区环境变量 CV_AUTO_TRAINER_WORKSPACE_DIR（如魔搭共享盘 /mnt/workspace/cv_data）：
   若设置，默认 uploads 位于 <workspace>/uploads，数据库可通过 CV_AUTO_TRAINER_DB_URL 或
   <workspace>/cv_auto_trainer.db 共享。
2. 数据库中优先保存相对 uploads 根目录的 POSIX 路径（如 "<task_id>/images"），
   同时完全兼容历史数据库中存的绝对路径（包括旧 Windows / Linux 路径）。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent


def get_upload_root() -> Path:
    env_uploads = os.getenv("CV_AUTO_TRAINER_UPLOAD_ROOT", "").strip()
    if env_uploads:
        p = Path(env_uploads).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    ws = os.getenv("CV_AUTO_TRAINER_WORKSPACE_DIR", "").strip()
    if ws:
        p = (Path(ws).expanduser().resolve() / "uploads")
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = BACKEND_ROOT / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_portable_upload_path(path: str | Path, upload_root: Optional[Path] = None) -> str:
    """尽量把位于 upload_root 下的路径转为跨平台 POSIX 相对路径；不在其下则原样返回。"""
    root = (upload_root or get_upload_root()).resolve()
    try:
        rel = Path(path).resolve().relative_to(root)
        return rel.as_posix()
    except ValueError:
        return str(path)


def resolve_portable_upload_path(
    raw_path: Optional[str],
    upload_root: Optional[Path] = None,
    task_id: Optional[str] = None,
) -> Optional[Path]:
    """
    将数据库里保存的路径解析为当前机器上的真实路径：
    1. 若已是当前机器存在的文件/目录 → 直接返回
    2. 若是相对路径（POSIX） → 拼到 upload_root 下
    3. 若是旧机器的绝对路径（含 '/uploads/' 或 '\\uploads\\'） → 截取 uploads/ 之后的相对段拼到当前 upload_root
    4. 若提供了 task_id 且旧路径含 '/<task_id>/' → 截取 <task_id>/ 之后的相对段拼到当前 upload_root
    """
    if not raw_path or not isinstance(raw_path, str):
        return None
    root = (upload_root or get_upload_root()).resolve()

    # 1. 相对路径直接拼 upload_root（优先处理标准便携格式）
    normalized = raw_path.replace("\\", "/")
    is_win_abs = len(normalized) >= 3 and normalized[1] == ":" and normalized[2] == "/"
    is_posix_abs = normalized.startswith("/")
    if not is_win_abs and not is_posix_abs:
        return (root / normalized).resolve()

    # 2. 原绝对路径在当前机器直接存在
    direct = Path(raw_path)
    if direct.exists():
        return direct.resolve()

    # 3. 截取 uploads/ 之后的部分（跨 OS 迁移兜底）
    marker = "/uploads/"
    idx = normalized.lower().rfind(marker)
    if idx != -1:
        suffix = normalized[idx + len(marker) :].lstrip("/")
        if suffix:
            return (root / suffix).resolve()

    # 4. 兜底按 task_id 截取
    if task_id:
        t_marker = f"/{task_id}/"
        t_idx = normalized.rfind(t_marker)
        if t_idx != -1:
            suffix = normalized[t_idx + 1 :]
            return (root / suffix).resolve()

    return direct


def to_portable_artifacts(artifacts: dict, upload_root: Optional[Path] = None) -> dict:
    """将 artifact_paths 中指向 upload_root 的文件路径转为可移植相对路径，保留数值/元数据键。"""
    if not isinstance(artifacts, dict):
        return {}
    root = (upload_root or get_upload_root()).resolve()
    out: dict = {}
    for k, v in artifacts.items():
        if isinstance(v, str) and v and not k.startswith("__"):
            out[k] = to_portable_upload_path(v, root)
        else:
            out[k] = v
    return out
