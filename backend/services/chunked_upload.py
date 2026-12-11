"""分块上传服务（纯文件系统，不依赖 FastAPI），支持断点续传。

目录：<root>/.chunks/<upload_id>/{meta.json, 000000.part, ...}
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path

MAX_CHUNK_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 10 * 1024 * 1024 * 1024
_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class UploadError(ValueError):
    pass


def _session_dir(root: Path, upload_id: str) -> Path:
    if not _ID_RE.match(upload_id):
        raise UploadError("invalid upload id")
    return root / ".chunks" / upload_id


def _load_meta(root: Path, upload_id: str) -> dict:
    meta_path = _session_dir(root, upload_id) / "meta.json"
    if not meta_path.exists():
        raise UploadError("upload session not found")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def init_session(root: Path, owner: str, task_id: str, filename: str, total_size: int,
                 chunk_size: int, subdir: str = "") -> dict:
    name = Path(filename).name
    if not name or name in {".", ".."}:
        raise UploadError("invalid filename")
    if not (0 < chunk_size <= MAX_CHUNK_BYTES):
        raise UploadError("invalid chunk_size")
    if not (0 < total_size <= MAX_TOTAL_BYTES):
        raise UploadError("invalid total_size")
    sub = Path(subdir) if subdir else Path()
    if sub.is_absolute() or ".." in sub.parts:
        raise UploadError("invalid subdir")
    upload_id = uuid.uuid4().hex
    total_chunks = -(-total_size // chunk_size)
    d = _session_dir(root, upload_id)
    d.mkdir(parents=True)
    meta = {
        "upload_id": upload_id, "owner": owner, "task_id": task_id, "filename": name,
        "total_size": total_size, "chunk_size": chunk_size, "total_chunks": total_chunks,
        "subdir": sub.as_posix() if subdir else "",
    }
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def get_meta(root: Path, upload_id: str) -> dict:
    return _load_meta(root, upload_id)


def received_chunks(root: Path, upload_id: str) -> list[int]:
    d = _session_dir(root, upload_id)
    _load_meta(root, upload_id)
    return sorted(int(p.stem) for p in d.glob("*.part"))


def save_chunk(root: Path, upload_id: str, index: int, data: bytes) -> None:
    meta = _load_meta(root, upload_id)
    if not (0 <= index < meta["total_chunks"]):
        raise UploadError("chunk index out of range")
    last = index == meta["total_chunks"] - 1
    expected = meta["total_size"] - meta["chunk_size"] * index if last else meta["chunk_size"]
    if len(data) != expected:
        raise UploadError(f"chunk size mismatch: expected {expected}, got {len(data)}")
    d = _session_dir(root, upload_id)
    tmp = d / f"{index:06d}.tmp"
    tmp.write_bytes(data)
    tmp.replace(d / f"{index:06d}.part")  # 原子落盘，重复上传幂等


def assemble(root: Path, upload_id: str, dest_dir: Path) -> Path:
    """合并所有块到 dest_dir/<filename>，成功后清理临时目录。"""
    meta = _load_meta(root, upload_id)
    have = received_chunks(root, upload_id)
    missing = sorted(set(range(meta["total_chunks"])) - set(have))
    if missing:
        raise UploadError(f"missing chunks: {missing[:10]}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / meta["filename"]
    d = _session_dir(root, upload_id)
    with open(target, "wb") as out:
        for i in range(meta["total_chunks"]):
            with open(d / f"{i:06d}.part", "rb") as part:
                shutil.copyfileobj(part, out)
    if target.stat().st_size != meta["total_size"]:
        target.unlink()
        raise UploadError("assembled size mismatch")
    shutil.rmtree(d, ignore_errors=True)
    return target
