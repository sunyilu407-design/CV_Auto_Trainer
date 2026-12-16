from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel
from sqlalchemy.orm import Session

from models.database import get_db
from models.db import NegotiationConversation, Task
from routers.auth import require_auth
from services.path_utils import get_upload_root, resolve_portable_upload_path
from services.task_access import build_task_query, get_task_for_user

router = APIRouter(prefix="/api/tasks", tags=["tasks"])

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_SECRET_KEY_SUBSTRINGS = ("api_key", "apikey", "secret", "password", "autodl_token", "hf_token", "access_token")


def strip_sensitive_fields(obj: Any) -> Any:
    """递归剥离任何可能的 API Key / Token / 密码字段，避免进入任务快照或导出包。"""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if any(s in kl for s in _SECRET_KEY_SUBSTRINGS):
                continue
            cleaned[k] = strip_sensitive_fields(v)
        return cleaned
    if isinstance(obj, list):
        return [strip_sensitive_fields(item) for item in obj]
    return obj


def _strip_hardcoded_cpu_device(train_config: Optional[dict]) -> Optional[dict]:
    """训练配置不固化 device='cpu'，换到 GPU 机器时永远自动启用 CUDA。"""
    if not isinstance(train_config, dict):
        return train_config
    cfg = copy.deepcopy(train_config)
    if str(cfg.get("device", "")).lower() == "cpu":
        cfg.pop("device", None)
    return cfg


def scan_task_disk_state(task_id: str, upload_root: Optional[Path] = None) -> dict:
    """扫描当前机器磁盘上该任务已生成的各阶段文件，供断点续跑与跨机恢复使用。"""
    root = (upload_root or get_upload_root()).resolve()
    tdir = root / task_id

    def _count_images(d: Path) -> int:
        if not d.is_dir():
            return 0
        return sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)

    def _count_txt(d: Path) -> int:
        if not d.is_dir():
            return 0
        return sum(1 for p in d.glob("*.txt") if p.name.lower() != "classes.txt")

    image_count = _count_images(tdir / "images")
    video_frame_count = _count_images(tdir / "video_frames")
    seed_label_count = _count_txt(tdir / "seed_labels")
    label_count = _count_txt(tdir / "labels")
    labeled_image_count = _count_images(tdir / "labeled_images")
    aug_image_count = _count_images(tdir / "labeled_images_aug")
    has_dataset = (tdir / "dataset" / "data.yaml").is_file()
    best_pt = tdir / "local_training_output" / "exp" / "weights" / "best.pt"
    has_best_pt = best_pt.is_file()

    labeling_image_dir = None
    if image_count > 0:
        labeling_image_dir = f"../backend/uploads/{task_id}/images"
    elif video_frame_count > 0:
        labeling_image_dir = f"../backend/uploads/{task_id}/video_frames"

    return {
        "exists": tdir.is_dir(),
        "image_count": image_count,
        "video_frame_count": video_frame_count,
        "seed_label_count": seed_label_count,
        "label_count": label_count,
        "labeled_image_count": labeled_image_count,
        "aug_image_count": aug_image_count,
        "has_dataset": has_dataset,
        "has_best_pt": has_best_pt,
        "labeling_image_dir": labeling_image_dir,
    }


class TaskCreate(BaseModel):
    name: str
    created_on_device: Optional[str] = None
    user_description: Optional[str] = None


class TaskSummaryResponse(BaseModel):
    id: str
    name: str
    status: str
    current_stage: str = "upload"
    completed_stages: list[str] = []
    raw_image_count: int = 0
    labeled_image_count: int = 0
    best_map50: Optional[float] = None
    training_state: Optional[str] = None
    created_on_device: Optional[str] = None
    has_retained_model: bool = False
    retained_version_count: int = 0
    scenario_summary: Optional[str] = None
    created_at: str
    updated_at: str


class TaskDetailResponse(TaskSummaryResponse):
    negotiation_summary: dict | None = None
    offline_evaluation: dict | None = None
    training_plan: dict | None = None
    delivery_package: dict | None = None


class TaskCheckpointUpdate(BaseModel):
    name: Optional[str] = None
    current_stage: Optional[str] = None
    completed_stages: Optional[list[str]] = None
    workflow_state: Optional[dict] = None
    vlm_result: Optional[Any] = None
    augment_config: Optional[dict] = None
    train_config: Optional[dict] = None
    created_on_device: Optional[str] = None
    raw_image_count: Optional[int] = None
    labeled_image_count: Optional[int] = None


def _task_summary_response(task: Task) -> TaskSummaryResponse:
    from services.model_retention import list_retained_versions, resolve_retained_weight

    retained_versions = list_retained_versions(task.id)
    has_retained = bool(retained_versions) or (resolve_retained_weight(task) is not None)
    dp = task.delivery_package if isinstance(task.delivery_package, dict) else {}
    ver_count = max(len(retained_versions), int(dp.get("retained_version_count") or 0))
    plan = task.algorithm_plan if isinstance(task.algorithm_plan, dict) else {}
    summary = plan.get("summary_zh") or plan.get("summary") or None

    return TaskSummaryResponse(
        id=task.id,
        name=task.name,
        status=task.status or "created",
        current_stage=task.current_stage or "upload",
        completed_stages=list(task.completed_stages or []),
        raw_image_count=int(task.raw_image_count or 0),
        labeled_image_count=int(task.labeled_image_count or 0),
        best_map50=task.best_map50,
        training_state=task.training_state,
        created_on_device=task.created_on_device,
        has_retained_model=has_retained,
        retained_version_count=ver_count,
        scenario_summary=str(summary)[:120] if summary else None,
        created_at=task.created_at.isoformat() if task.created_at else "",
        updated_at=task.updated_at.isoformat() if task.updated_at else "",
    )


def _task_detail_response(task: Task) -> TaskDetailResponse:
    return TaskDetailResponse(
        **_task_summary_response(task).model_dump(),
        negotiation_summary=task.negotiation_summary,
        offline_evaluation=task.offline_evaluation,
        training_plan=task.training_plan,
        delivery_package=task.delivery_package,
    )


@router.get("", response_model=list[TaskSummaryResponse])
def list_tasks(
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    tasks = build_task_query(db, current_user).order_by(Task.updated_at.desc(), Task.created_at.desc()).all()
    return [_task_summary_response(task) for task in tasks]


@router.post("/import-bundle")
def import_bundle_endpoint(
    file: UploadFile = File(...),
    name_override: Optional[str] = None,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """上传 .cvproj.zip 单任务迁移包并恢复为当前账号下的新任务（可无缝续跑）。"""
    import os
    import shutil
    import tempfile
    from services.task_bundle import import_task_bundle

    fd, tmp_name = tempfile.mkstemp(prefix="cvproj_import_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "wb") as out:
            shutil.copyfileobj(file.file, out)
        new_task, summary = import_task_bundle(
            db=db,
            owner_user_id=current_user["user_id"],
            zip_path=tmp_path,
            upload_root=get_upload_root(),
            name_override=name_override,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"解析迁移包失败：{e}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "code": 0,
        "msg": "ok",
        "data": {
            "task": _task_summary_response(new_task).model_dump(),
            "summary": summary,
        },
    }


@router.get("/{task_id}/export-bundle")
def export_bundle_endpoint(
    task_id: str,
    include_weights: bool = False,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """将单个任务打包为 .cvproj.zip 供拷贝到带 GPU 的电脑/服务器继续执行（自动排除 API Key）。"""
    import os
    import re
    import tempfile
    from services.task_bundle import export_task_bundle

    task = get_task_for_user(db, task_id, current_user)
    safe_name = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", task.name or task.id)[:40].strip("_") or task.id[:8]
    fd, tmp_name = tempfile.mkstemp(prefix="cvproj_export_", suffix=".zip")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        export_task_bundle(
            db=db,
            task=task,
            output_zip=tmp_path,
            upload_root=get_upload_root(),
            include_weights=include_weights,
        )
    except Exception as e:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise HTTPException(status_code=500, detail=f"导出迁移包失败：{e}")

    def _cleanup_tmp(p: Path):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass

    return FileResponse(
        path=tmp_path,
        filename=f"{safe_name}.cvproj.zip",
        media_type="application/zip",
        background=BackgroundTask(_cleanup_tmp, tmp_path),
    )


@router.get("/{task_id}", response_model=TaskDetailResponse)
def get_task(task_id: str, current_user: dict = Depends(require_auth), db: Session = Depends(get_db)):
    task = get_task_for_user(db, task_id, current_user)
    return _task_detail_response(task)


@router.post("", response_model=TaskSummaryResponse)
def create_task(
    payload: TaskCreate,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    initial_wf = {}
    if payload.user_description and payload.user_description.strip():
        initial_wf["userDescription"] = payload.user_description.strip()
    task = Task(
        name=payload.name,
        owner_user_id=current_user["user_id"],
        current_stage="upload",
        completed_stages=[],
        workflow_state=initial_wf or None,
        created_on_device=payload.created_on_device,
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return _task_summary_response(task)


@router.get("/{task_id}/checkpoint")
def get_task_checkpoint(
    task_id: str,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """获取该任务的完整断点快照 + 协商历史 + 当前磁盘文件状态，供换机/刷新后无缝续跑。"""
    task = get_task_for_user(db, task_id, current_user)
    conv = (
        db.query(NegotiationConversation)
        .filter(NegotiationConversation.task_id == task.id)
        .order_by(NegotiationConversation.updated_at.desc())
        .first()
    )
    upload_root = get_upload_root()
    disk = scan_task_disk_state(task.id, upload_root)

    # 把 artifact_paths 解析成当前机器的真实路径（只暴露存在的文件，过滤元数据）
    resolved_artifacts: dict[str, str] = {}
    for name, raw_p in (task.artifact_paths or {}).items():
        if isinstance(raw_p, str) and raw_p and not name.startswith("__"):
            rp = resolve_portable_upload_path(raw_p, upload_root, task_id=task.id)
            if rp and rp.is_file():
                resolved_artifacts[name] = str(rp)

    algorithm_plan_payload = None
    if task.algorithm_plan:
        algorithm_plan_payload = {
            "task_id": task.id,
            "status": task.algorithm_plan_status or "draft",
            "algorithm_plan": task.algorithm_plan,
            "offline_evaluation": task.offline_evaluation,
            "pipeline_config": task.pipeline_config,
        }

    return {
        "code": 0,
        "msg": "ok",
        "data": {
            "task": _task_summary_response(task).model_dump(),
            "current_stage": task.current_stage or "upload",
            "completed_stages": list(task.completed_stages or []),
            "workflow_state": dict(task.workflow_state or {}),
            "vlm_result": task.vlm_result,
            "algorithm_plan": algorithm_plan_payload,
            "augment_config": task.augment_config,
            "train_config": _strip_hardcoded_cpu_device(task.train_config),
            "split_stats": getattr(task, "split_stats", None) or {
                "train": int(task.train_split_count or 0),
                "val": int(task.val_split_count or 0),
                "test": int(task.test_split_count or 0),
            },
            "quality_report": getattr(task, "quality_report", None),
            "training_state": task.training_state,
            "training_progress": task.training_progress,
            "artifacts": resolved_artifacts,
            "best_map50": task.best_map50,
            "created_on_device": task.created_on_device,
            "negotiation": (
                {
                    "conversation_id": conv.id,
                    "messages": conv.messages or [],
                    "current_config": conv.current_config,
                    "confirmed": bool(conv.confirmed),
                }
                if conv
                else None
            ),
            "disk_state": disk,
        },
    }


@router.patch("/{task_id}/checkpoint")
def save_task_checkpoint(
    task_id: str,
    payload: TaskCheckpointUpdate,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """保存当前流程节点与前端工作流状态到后端数据库（自动剥离 API Key 与 CPU 硬编码设备）。"""
    task = get_task_for_user(db, task_id, current_user)

    if payload.name is not None and payload.name.strip():
        task.name = payload.name.strip()
    if payload.current_stage is not None:
        task.current_stage = payload.current_stage
    if payload.completed_stages is not None:
        # 保留已有已完成阶段并去重追加
        existing = list(task.completed_stages or [])
        for st in payload.completed_stages:
            if st not in existing:
                existing.append(st)
        task.completed_stages = existing
    if payload.workflow_state is not None:
        merged = dict(task.workflow_state or {})
        merged.update(strip_sensitive_fields(payload.workflow_state))
        task.workflow_state = merged
    if payload.vlm_result is not None:
        task.vlm_result = strip_sensitive_fields(payload.vlm_result)
    if payload.augment_config is not None:
        task.augment_config = strip_sensitive_fields(payload.augment_config)
    if payload.train_config is not None:
        task.train_config = _strip_hardcoded_cpu_device(strip_sensitive_fields(payload.train_config))
    if payload.created_on_device is not None and not task.created_on_device:
        task.created_on_device = payload.created_on_device
    if payload.raw_image_count is not None:
        task.raw_image_count = payload.raw_image_count
    if payload.labeled_image_count is not None:
        task.labeled_image_count = payload.labeled_image_count

    db.commit()
    db.refresh(task)
    return {"code": 0, "msg": "ok", "data": _task_summary_response(task).model_dump()}


class TaskCloneRequest(BaseModel):
    new_name: str | None = None
    include_plan: bool = True
    include_train_config: bool = True
    include_augment_config: bool = True
    as_template: bool = False


@router.post("/{task_id}/clone", response_model=TaskSummaryResponse)
def clone_task(
    task_id: str,
    payload: TaskCloneRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    克隆一个任务。复制算法方案、训练配置、增强配置等到新任务。
    数据目录和训练产物不会被复制。
    """
    source = get_task_for_user(db, task_id, current_user)

    suffix = "（模板）" if payload.as_template else "（克隆）"
    new_name = payload.new_name or f"{source.name} {suffix}"

    new_task = Task(name=new_name, owner_user_id=current_user["user_id"])

    if payload.include_plan and source.algorithm_plan:
        cloned_plan = copy.deepcopy(source.algorithm_plan)
        cloned_plan.pop("revision_snapshots", None)
        cloned_plan.pop("revision_history", None)
        new_task.algorithm_plan = cloned_plan
        new_task.algorithm_plan_status = "draft"
        new_task.pipeline_config = copy.deepcopy(source.pipeline_config) if source.pipeline_config else None
        new_task.negotiation_summary = copy.deepcopy(source.negotiation_summary) if source.negotiation_summary else None

    if payload.include_train_config and source.train_config:
        new_task.train_config = _strip_hardcoded_cpu_device(copy.deepcopy(source.train_config))

    if payload.include_augment_config and source.augment_config:
        new_task.augment_config = copy.deepcopy(source.augment_config)

    if payload.as_template:
        new_task.status = "template"

    db.add(new_task)
    db.commit()
    db.refresh(new_task)
    return _task_summary_response(new_task)


@router.delete("/{task_id}")
def delete_task(task_id: str, current_user: dict = Depends(require_auth), db: Session = Depends(get_db)):
    task = get_task_for_user(db, task_id, current_user)
    # 先清理关联的需求协商对话，兼容 PostgreSQL 严格外键约束与已有表结构
    db.query(NegotiationConversation).filter(
        NegotiationConversation.task_id == task.id
    ).delete(synchronize_session=False)
    db.delete(task)
    db.commit()
    return {"code": 0, "msg": "ok", "data": None}
