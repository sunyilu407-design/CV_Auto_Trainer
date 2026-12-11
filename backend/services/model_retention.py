"""
训练模型永久留存归档服务（Model Retention Archive）。

解决“用户导出模型后本地弄丢、系统里也找不到留存权重或版本记录”的问题：
- 每次训练完成（本地回调 / 云端完成 / 版本归档）自动将 `best.pt` 与 `pipeline.json`
  复制归档到 `<workspace>/model_archive/<task_id>/v<N>/`；
- 同步登记到 `Task.delivery_package` 与 `ModelRegistry.TrainedModelCache`；
- 增量训练（`hard_samples/` 难例回流微调）与整包 ZIP 导出均可优先命中留存权重。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.path_utils import BACKEND_ROOT, get_upload_root, resolve_portable_upload_path

logger = logging.getLogger(__name__)


def get_model_archive_root() -> Path:
    ws = os.getenv("CV_AUTO_TRAINER_WORKSPACE_DIR")
    if ws:
        root = Path(ws) / "model_archive"
    else:
        root = BACKEND_ROOT / "model_archive"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _existing_versions(task_archive_dir: Path) -> List[int]:
    if not task_archive_dir.is_dir():
        return []
    versions: List[int] = []
    for child in task_archive_dir.iterdir():
        if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
            versions.append(int(child.name[1:]))
    return sorted(versions)


def list_retained_versions(task_id: str) -> List[Dict[str, Any]]:
    task_dir = get_model_archive_root() / task_id
    records: List[Dict[str, Any]] = []
    for ver in _existing_versions(task_dir):
        vdir = task_dir / f"v{ver}"
        meta_path = vdir / "metadata.json"
        best_pt = vdir / "best.pt"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["exists"] = best_pt.is_file()
                meta["weight_path"] = str(best_pt) if best_pt.is_file() else meta.get("weight_path")
                records.append(meta)
                continue
            except Exception:
                pass
        if best_pt.is_file():
            records.append({
                "task_id": task_id,
                "version": ver,
                "weight_path": str(best_pt),
                "exists": True,
            })
    return records


def resolve_retained_weight(task: Any) -> Optional[Path]:
    """按优先级解析任务留存的最佳模型权重路径（留存档案 > artifact_paths > uploads 输出）。"""
    task_id = getattr(task, "id", "")
    # 1. 留存归档最新版本
    versions = list_retained_versions(task_id)
    for rec in reversed(versions):
        wp = rec.get("weight_path")
        if wp and Path(wp).is_file():
            return Path(wp)

    # 2. delivery_package 中记录的路径
    dp = getattr(task, "delivery_package", None) or {}
    if isinstance(dp, dict) and dp.get("latest_retained_weight"):
        p = Path(str(dp["latest_retained_weight"]))
        if p.is_file():
            return p

    # 3. artifact_paths["best.pt"]
    artifacts = getattr(task, "artifact_paths", None) or {}
    if isinstance(artifacts, dict) and artifacts.get("best.pt"):
        resolved = resolve_portable_upload_path(str(artifacts["best.pt"]), task_id=task_id)
        if resolved and resolved.is_file():
            return resolved

    # 4. uploads/<task_id>/local_training_output/exp/weights/best.pt
    upload_best = get_upload_root() / task_id / "local_training_output" / "exp" / "weights" / "best.pt"
    if upload_best.is_file():
        return upload_best
    seed_best = get_upload_root() / task_id / "seed_training_output" / "exp" / "weights" / "best.pt"
    if seed_best.is_file():
        return seed_best
    return None


def retain_trained_model(
    task: Any,
    best_pt_path: str | Path,
    *,
    metrics: Optional[Dict[str, Any]] = None,
    data_yaml_path: Optional[str | Path] = None,
    note: str = "",
) -> Optional[Dict[str, Any]]:
    """
    将训练产出的 best.pt 永久归档至 model_archive/<task_id>/v<N>/，
    更新 task.delivery_package，并尝试注册进 TrainedModelCache。
    """
    src = Path(best_pt_path)
    if not src.is_file():
        resolved = resolve_portable_upload_path(str(best_pt_path), task_id=getattr(task, "id", None))
        if resolved and resolved.is_file():
            src = resolved
        else:
            logger.warning("retain_trained_model skipped: weight not found (%s)", best_pt_path)
            return None

    task_id = getattr(task, "id", "unknown")
    task_archive_dir = get_model_archive_root() / task_id
    existing = _existing_versions(task_archive_dir)

    # 防重复归档：若最新版本文件大小和 mtime 均相同，直接返回已有记录
    if existing:
        latest_dir = task_archive_dir / f"v{existing[-1]}"
        latest_pt = latest_dir / "best.pt"
        latest_meta = latest_dir / "metadata.json"
        if latest_pt.is_file() and latest_meta.is_file():
            try:
                old_meta = json.loads(latest_meta.read_text(encoding="utf-8"))
                if old_meta.get("source_size") == src.stat().st_size and old_meta.get("source_mtime") == int(src.stat().st_mtime):
                    return old_meta
            except Exception:
                pass

    next_ver = (existing[-1] + 1) if existing else 1
    ver_dir = task_archive_dir / f"v{next_ver}"
    ver_dir.mkdir(parents=True, exist_ok=True)

    dst_pt = ver_dir / "best.pt"
    shutil.copy2(src, dst_pt)

    if data_yaml_path and Path(data_yaml_path).is_file():
        try:
            shutil.copy2(Path(data_yaml_path), ver_dir / "data.yaml")
        except OSError:
            pass

    pipeline_cfg = getattr(task, "pipeline_config", None)
    if isinstance(pipeline_cfg, dict):
        try:
            (ver_dir / "pipeline.json").write_text(
                json.dumps(pipeline_cfg, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    plan = getattr(task, "algorithm_plan", None) or {}
    targets = plan.get("targets", []) if isinstance(plan, dict) else []
    classes = [t.get("class_name") for t in targets if isinstance(t, dict) and t.get("class_name")]
    scenario_type = plan.get("scenario_type", "custom_event_monitoring") if isinstance(plan, dict) else "custom_event_monitoring"
    map50 = None
    if metrics and metrics.get("current_map") is not None:
        map50 = float(metrics["current_map"])
    elif getattr(task, "best_map50", None) is not None:
        map50 = float(task.best_map50)

    train_cfg = getattr(task, "train_config", None) or {}
    source_model_id = str(train_cfg.get("model") or "yolo11s.pt") if isinstance(train_cfg, dict) else "yolo11s.pt"

    record: Dict[str, Any] = {
        "task_id": task_id,
        "task_name": getattr(task, "name", task_id),
        "version": next_ver,
        "weight_path": str(dst_pt),
        "size_bytes": dst_pt.stat().st_size,
        "source_size": src.stat().st_size,
        "source_mtime": int(src.stat().st_mtime),
        "map50": map50,
        "classes": classes,
        "scenario_type": scenario_type,
        "source_model_id": source_model_id,
        "note": note,
        "archived_at": datetime.now(timezone.utc).isoformat(),
    }
    (ver_dir / "metadata.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    # 写回 Task.delivery_package，便于任务列表与交付页随时展示与找回
    dp = dict(getattr(task, "delivery_package", None) or {})
    retained_list = [r for r in (dp.get("retained_models") or []) if isinstance(r, dict) and r.get("version") != next_ver]
    retained_list.append(record)
    dp["retained_models"] = retained_list
    dp["latest_retained_weight"] = str(dst_pt)
    dp["retained_version_count"] = len(retained_list)
    dp["last_retained_at"] = record["archived_at"]
    task.delivery_package = dp

    # 同步登记到模型复用缓存（供后续任务复用，不阻断主流程）
    try:
        from services.model_registry import get_model_registry

        registry = get_model_registry()
        registry.register_trained_model(
            task_id=task_id,
            source_model_id=source_model_id,
            classes=classes or ["target"],
            scenario_type=scenario_type,
            weight_path=str(dst_pt),
            map50=map50,
            dataset_size=int(getattr(task, "labeled_image_count", 0) or 0),
        )
    except Exception as exc:
        logger.debug("register_trained_model non-fatal skip: %s", exc)

    logger.info("Retained trained model for task %s -> v%d (%s)", task_id, next_ver, dst_pt)
    return record
