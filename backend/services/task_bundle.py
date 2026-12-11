"""单任务跨机器迁移包（.cvproj.zip）导出与导入服务。

设计原则：
1. 安全：绝不导出任何 API Key / Token / 密码（所有字段递归清洗），用户在新机器手动填写密钥。
2. 可移植：打包时将 data.yaml 的 path 规范化为 '.'；导入时自动生成新 task_id，重写路径为相对路径。
3. 不锁定旧设备：剥离 train_config 中的 device='cpu'，导入到 GPU 机器后自动按本机 GPU 跑。
"""
from __future__ import annotations

import copy
import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml
from sqlalchemy.orm import Session

from models.db import NegotiationConversation, Task
from services.path_utils import get_upload_root, to_portable_upload_path

BUNDLE_SCHEMA_VERSION = "1.0"
_SECRET_SUBSTRINGS = ("api_key", "apikey", "secret", "password", "autodl_token", "hf_token", "access_token")
_SKIP_DIR_NAMES = {".chunks", "__pycache__", "_tmp"}
_WEIGHT_DIR_NAMES = {"local_training_output", "seed_training_output"}


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _sanitize(v)
            for k, v in obj.items()
            if not any(s in str(k).lower() for s in _SECRET_SUBSTRINGS)
        }
    if isinstance(obj, list):
        return [_sanitize(i) for i in obj]
    return obj


def _strip_cpu_device(cfg: Optional[dict]) -> Optional[dict]:
    if not isinstance(cfg, dict):
        return cfg
    out = copy.deepcopy(cfg)
    if str(out.get("device", "")).lower() == "cpu":
        out.pop("device", None)
    return out


def _normalize_data_yaml_bytes(raw: bytes) -> bytes:
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
        if isinstance(data, dict) and "train" in data:
            data["path"] = "."
            return yaml.dump(data, allow_unicode=True, default_flow_style=False).encode("utf-8")
    except Exception:
        pass
    return raw


def _rewrite_task_id_refs(obj: Any, old_id: str, new_id: str) -> Any:
    if not old_id or old_id == new_id:
        return obj
    if isinstance(obj, str):
        return obj.replace(old_id, new_id)
    if isinstance(obj, dict):
        return {k: _rewrite_task_id_refs(v, old_id, new_id) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rewrite_task_id_refs(i, old_id, new_id) for i in obj]
    return obj


def export_task_bundle(
    db: Session,
    task: Task,
    output_zip: Path,
    upload_root: Optional[Path] = None,
    include_weights: bool = False,
) -> dict:
    """将单个任务的数据库记录、协商历史与磁盘文件打包成 .cvproj.zip。"""
    root = (upload_root or get_upload_root()).resolve()
    task_dir = root / task.id

    convs = (
        db.query(NegotiationConversation)
        .filter(NegotiationConversation.task_id == task.id)
        .order_by(NegotiationConversation.created_at.asc())
        .all()
    )

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_task_id": task.id,
        "include_weights": include_weights,
        "note": "API Key 与云端凭证已自动排除，请在新机器的「设置」中单独填写。",
        "task": _sanitize({
            "name": task.name,
            "status": task.status or "created",
            "current_stage": task.current_stage or "upload",
            "completed_stages": list(task.completed_stages or []),
            "workflow_state": dict(task.workflow_state or {}),
            "created_on_device": task.created_on_device,
            "vlm_result": task.vlm_result,
            "algorithm_plan": task.algorithm_plan,
            "algorithm_plan_status": task.algorithm_plan_status,
            "pipeline_config": task.pipeline_config,
            "negotiation_summary": task.negotiation_summary,
            "offline_evaluation": task.offline_evaluation,
            "training_plan": task.training_plan,
            "delivery_package": task.delivery_package,
            "raw_image_count": task.raw_image_count or 0,
            "labeled_image_count": task.labeled_image_count or 0,
            "augment_config": task.augment_config,
            "total_image_count": task.total_image_count or 0,
            "train_split_count": task.train_split_count or 0,
            "val_split_count": task.val_split_count or 0,
            "test_split_count": task.test_split_count or 0,
            "split_stats": task.split_stats,
            "quality_report": task.quality_report,
            "train_config": _strip_cpu_device(task.train_config),
            "delete_original_images": bool(task.delete_original_images),
            "best_map50": task.best_map50 if include_weights else None,
            "best_map50_95": task.best_map50_95 if include_weights else None,
        }),
        "negotiations": [
            _sanitize({
                "messages": c.messages or [],
                "current_config": c.current_config,
                "algorithm_hints": c.algorithm_hints,
                "confirmed": bool(c.confirmed),
                "preview_count": c.preview_count or 0,
            })
            for c in convs
        ],
    }

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        if task_dir.is_dir():
            for item in sorted(task_dir.rglob("*")):
                if not item.is_file():
                    continue
                rel = item.relative_to(task_dir)
                parts = set(rel.parts)
                if parts & _SKIP_DIR_NAMES:
                    continue
                if not include_weights and (parts & _WEIGHT_DIR_NAMES):
                    continue
                arcname = f"files/{rel.as_posix()}"
                if item.name == "data.yaml":
                    zf.writestr(arcname, _normalize_data_yaml_bytes(item.read_bytes()))
                else:
                    zf.write(item, arcname)
                file_count += 1

    return {
        "bundle_path": str(output_zip),
        "file_count": file_count,
        "size_bytes": output_zip.stat().st_size,
        "include_weights": include_weights,
    }


def _safe_extract_member(dest_root: Path, rel_posix: str) -> Path:
    rel = Path(rel_posix)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"不安全的压缩包路径: {rel_posix}")
    target = (dest_root / rel).resolve()
    if not target.is_relative_to(dest_root.resolve()):
        raise ValueError(f"压缩包路径越界: {rel_posix}")
    return target


def import_task_bundle(
    db: Session,
    owner_user_id: int,
    zip_path: Path,
    upload_root: Optional[Path] = None,
    name_override: Optional[str] = None,
) -> tuple[Task, dict]:
    """从 .cvproj.zip 恢复任务到当前机器的数据库与 uploads 目录，返回 (new_task, summary)。"""
    root = (upload_root or get_upload_root()).resolve()
    if not zip_path.is_file():
        raise ValueError("迁移包文件不存在")

    with zipfile.ZipFile(zip_path, "r") as zf:
        if "manifest.json" not in zf.namelist():
            raise ValueError("无效的任务迁移包：缺少 manifest.json")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        task_data = _sanitize(manifest.get("task") or {})
        source_task_id = str(manifest.get("source_task_id") or "")

        new_task_id = str(uuid.uuid4())
        task_dir = root / new_task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        extracted_files = 0
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith("files/"):
                continue
            rel_inside = info.filename[len("files/"):]
            if not rel_inside:
                continue
            target = _safe_extract_member(task_dir, rel_inside)
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = zf.read(info.filename)
            if target.name == "data.yaml":
                raw = _normalize_data_yaml_bytes(raw)
            target.write_bytes(raw)
            extracted_files += 1

    # 根据解压出的实际目录重建可移植相对路径
    image_dir = None
    if (task_dir / "images").is_dir():
        image_dir = to_portable_upload_path(task_dir / "images", root)
    elif (task_dir / "video_frames").is_dir():
        image_dir = to_portable_upload_path(task_dir / "video_frames", root)

    dataset_dir = (
        to_portable_upload_path(task_dir / "dataset", root)
        if (task_dir / "dataset" / "data.yaml").is_file()
        else None
    )
    label_dir = (
        to_portable_upload_path(task_dir / "dataset" / "labels", root)
        if (task_dir / "dataset" / "labels").is_dir()
        else (to_portable_upload_path(task_dir / "labels", root) if (task_dir / "labels").is_dir() else None)
    )

    artifact_paths: dict[str, str] = {}
    exp_dir = task_dir / "local_training_output" / "exp"
    for fname in ("best.pt", "last.pt", "best.onnx"):
        p = exp_dir / "weights" / fname
        if p.is_file():
            artifact_paths[fname] = to_portable_upload_path(p, root)
    for fname in ("results.csv", "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
                  "F1_curve.png", "P_curve.png", "R_curve.png", "PR_curve.png"):
        p = exp_dir / fname
        if p.is_file():
            artifact_paths[fname] = to_portable_upload_path(p, root)

    workflow_state = _rewrite_task_id_refs(task_data.get("workflow_state") or {}, source_task_id, new_task_id)
    algorithm_plan = _rewrite_task_id_refs(task_data.get("algorithm_plan"), source_task_id, new_task_id)
    train_config = _strip_cpu_device(task_data.get("train_config"))

    raw_name = (name_override or task_data.get("name") or "imported-task").strip()
    if not name_override and not raw_name.endswith("（导入）"):
        raw_name = f"{raw_name}（导入）"

    new_task = Task(
        id=new_task_id,
        name=raw_name,
        owner_user_id=owner_user_id,
        status=task_data.get("status") or "created",
        current_stage=task_data.get("current_stage") or "upload",
        completed_stages=list(task_data.get("completed_stages") or []),
        workflow_state=workflow_state,
        created_on_device=task_data.get("created_on_device"),
        vlm_result=task_data.get("vlm_result"),
        algorithm_plan=algorithm_plan,
        algorithm_plan_status=task_data.get("algorithm_plan_status") or "draft",
        pipeline_config=task_data.get("pipeline_config"),
        negotiation_summary=task_data.get("negotiation_summary"),
        offline_evaluation=task_data.get("offline_evaluation"),
        training_plan=task_data.get("training_plan"),
        delivery_package=task_data.get("delivery_package"),
        raw_image_count=int(task_data.get("raw_image_count") or 0),
        labeled_image_count=int(task_data.get("labeled_image_count") or 0),
        augment_config=task_data.get("augment_config"),
        total_image_count=int(task_data.get("total_image_count") or 0),
        train_split_count=int(task_data.get("train_split_count") or 0),
        val_split_count=int(task_data.get("val_split_count") or 0),
        test_split_count=int(task_data.get("test_split_count") or 0),
        split_stats=task_data.get("split_stats"),
        quality_report=task_data.get("quality_report"),
        train_config=train_config,
        delete_original_images=bool(task_data.get("delete_original_images", False)),
        best_map50=task_data.get("best_map50"),
        best_map50_95=task_data.get("best_map50_95"),
        artifact_paths=artifact_paths or None,
        training_state="done" if "best.pt" in artifact_paths else "idle",
        image_dir=image_dir,
        label_dir=label_dir,
        dataset_dir=dataset_dir,
    )
    db.add(new_task)

    for conv_data in manifest.get("negotiations") or []:
        c = _sanitize(conv_data)
        db.add(NegotiationConversation(
            task_id=new_task_id,
            messages=c.get("messages") or [],
            current_config=c.get("current_config"),
            algorithm_hints=c.get("algorithm_hints"),
            confirmed=bool(c.get("confirmed", False)),
            preview_count=int(c.get("preview_count") or 0),
        ))

    db.commit()
    db.refresh(new_task)
    return new_task, {
        "task_id": new_task.id,
        "name": new_task.name,
        "current_stage": new_task.current_stage,
        "extracted_files": extracted_files,
        "has_dataset": bool(dataset_dir),
        "has_weights": "best.pt" in artifact_paths,
    }
