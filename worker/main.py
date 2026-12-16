import asyncio
import base64
import os
import tempfile
import uvicorn
import torch
import gc
import httpx
from pathlib import Path
from threading import Lock
from typing import Optional

# 关闭 ultralytics 内部的 auto-install：
# ultralytics 8.4+ 在 set_classes() 时如果检测到缺 clip 包，会自动 `uv pip install`，
# 但该行为可能撞 Windows/macOS 写权限问题。我们的启动脚本已经主动 `pip install --user`
# 预装好 clip 包；如果此处漏装，宁可 worker 报 ModuleNotFoundError 让用户明确感知，
# 也不要让 ultralytics 静默修改用户系统。
os.environ.setdefault("ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS", "1")
os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "0")

# 相对路径基准：项目根目录
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def _resolve_path(p: str) -> Path:
    """将前端传来的相对路径解析为绝对路径，支持 CV_AUTO_TRAINER_WORKSPACE_DIR 共享目录。"""
    path = Path(p)
    if path.is_absolute():
        return path
    parts = path.parts
    if len(parts) >= 4 and parts[0] == ".." and parts[1] == "backend" and parts[2] == "uploads":
        return (_resolve_upload_root().joinpath(*parts[3:])).resolve()
    if len(parts) >= 3 and parts[0] == ".." and parts[1] == "backend":
        resolved = _PROJECT_ROOT.joinpath(*parts[1:])
    else:
        resolved = _PROJECT_ROOT / path
    return resolved.resolve()
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pipeline.gpu_manager import cancel_current_stage, get_device, get_free_memory_gb, CancelError


def _resolve_upload_root() -> Path:
    """
    解析后端上传目录的根路径。

    优先级：
    1. 环境变量 CV_AUTO_TRAINER_UPLOAD_ROOT（绝对路径）
    2. 检测 Worker 启动位置，自动推导相对路径

    例如：Worker 从项目根目录启动 -> UPLOAD_ROOT = backend/uploads
          Worker 从 worker/ 目录启动 -> UPLOAD_ROOT = ../backend/uploads
    """
    env_root = os.getenv("CV_AUTO_TRAINER_UPLOAD_ROOT", "").strip()
    if env_root:
        p = Path(env_root)
        return p if p.is_absolute() else (Path.cwd() / p)

    ws_root = os.getenv("CV_AUTO_TRAINER_WORKSPACE_DIR", "").strip()
    if ws_root:
        return (Path(ws_root).expanduser().resolve() / "uploads")

    # 自动检测：Worker 的 __file__ 是 worker/main.py
    # project_root = worker/../ = 项目根目录
    worker_file = Path(__file__).resolve()
    project_root = worker_file.parent.parent
    backend_dir = project_root / "backend"
    uploads = backend_dir / "uploads"

    # 检查 uploads 是否在预期位置，以确认项目结构
    if uploads.exists():
        return uploads
    # 回退：假设 Worker 从 worker/ 启动，backend 是同级的兄弟目录
    return Path("../backend/uploads")


# 后端回调配置
_WORKER_CALLBACK_SECRET = os.getenv("CV_AUTO_TRAINER_WORKER_CALLBACK_SECRET", "worker-secret-change-me")
_BACKEND_BASE_URL = os.getenv("CV_AUTO_TRAINER_BACKEND_URL", "http://localhost:8000")

# 上传文件根目录（绝对路径）
UPLOAD_ROOT = _resolve_upload_root()


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv(
        "CV_AUTO_TRAINER_WORKER_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    return [item.strip() for item in raw.split(",") if item.strip()]


WORKER_ALLOWED_ORIGINS = _parse_allowed_origins()
WORKER_HOST = os.getenv("CV_AUTO_TRAINER_WORKER_HOST", "127.0.0.1")
WORKER_PORT = int(os.getenv("CV_AUTO_TRAINER_WORKER_PORT", "7860"))

app = FastAPI(title="CV Auto Trainer Worker")
app.add_middleware(
    CORSMiddleware,
    allow_origins=WORKER_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_ACTIVE_LOCAL_TRAINER_LOCK = Lock()
_ACTIVE_LOCAL_TRAINER = None

import copy

_MODEL_PREP_LOCK = Lock()
_MODEL_PREP_STATE = {
    "running": False,
    "include_moondream": False,
    "include_locate_anything": False,
    "include_eagle_vqa": False,
    "steps": {
        "yoloe": {"status": "pending", "message": "等待检查 YOLOE-26"},
        "locate_anything": {"status": "optional", "message": "可选（24G GPU）：LocateAnything-3B 工业难例定位"},
        "grounding_dino": {"status": "optional", "message": "可选：本地高精度开放词引擎"},
        "eagle_vqa": {"status": "optional", "message": "可选（24G GPU）：Eagle2.5-8B 高分辨率质检"},
        "moondream": {"status": "optional", "message": "可选：离线本地轻量 VQA 质检"},
    },
    "error": None,
    "status": None,
}

# 是否在 Worker 启动时自动安装所需模型（YOLO-World + CLIP）
_AUTO_PREPARE_ON_STARTUP = os.getenv("CV_AUTO_TRAINER_WORKER_AUTO_PREPARE", "on").strip().lower() in ("1", "true", "on", "yes")
# 是否在启动时同时预装 Moondream2（第二段质检模型，会增加下载时间和显存占用）
_PREPARE_MOONDREAM_ON_STARTUP = os.getenv("CV_AUTO_TRAINER_WORKER_PREPARE_MOONDREAM", "off").strip().lower() in ("1", "true", "on", "yes")


def _set_model_prep_step(name: str, status: str, message: str):
    with _MODEL_PREP_LOCK:
        _MODEL_PREP_STATE["steps"][name] = {"status": status, "message": message}


def _set_model_prep_status(status: dict):
    labels = {
        "yoloe": ("YOLOE-26 已就绪", "尚未安装 YOLOE-26 权重", "pending"),
        "locate_anything": ("LocateAnything-3B 已就绪", "可选（24G GPU）：工业难例语义定位（未安装）", "optional"),
        "grounding_dino": ("Grounding DINO 已就绪", "可选：本地高精度开放词引擎（未安装）", "optional"),
        "eagle_vqa": ("Eagle2.5-8B 已就绪", "可选（24G GPU）：高分辨率工业质检（未安装）", "optional"),
        "moondream": ("Moondream2 已就绪", "可选：离线本地轻量 VQA 质检（未安装）", "optional"),
    }
    with _MODEL_PREP_LOCK:
        _MODEL_PREP_STATE["status"] = status
        is_running = _MODEL_PREP_STATE["running"]
        for key, (ok_msg, miss_msg, default_status) in labels.items():
            info = status.get(key) or {}
            step = _MODEL_PREP_STATE["steps"].setdefault(key, {"status": default_status, "message": miss_msg})
            if info.get("installed"):
                step["status"] = "complete"
                step["message"] = ok_msg
            elif not is_running and step.get("status") != "error":
                if info.get("incomplete_files"):
                    step["status"] = "error"
                    step["message"] = f"缓存不完整（残留 {len(info['incomplete_files'])} 个未完成文件），请重新准备"
                else:
                    step["status"] = default_status
                    step["message"] = miss_msg


def _model_prep_progress(name: str, status: str, message: str):
    _set_model_prep_step(name, status, message)


def _run_model_prepare(
    include_moondream: bool = False,
    include_locate_anything: bool = False,
    include_eagle_vqa: bool = False,
):
    import logging
    logger = logging.getLogger("worker.startup")

    def _log_progress(name: str, status: str, message: str):
        logger.info(f"[模型准备] {name} -> {status}: {message}")
        _model_prep_progress(name, status, message)

    try:
        from pipeline.stage2_labeler import prepare_labeling_model_cache

        status = prepare_labeling_model_cache(
            include_moondream=include_moondream,
            include_locate_anything=include_locate_anything,
            include_eagle_vqa=include_eagle_vqa,
            progress_callback=_log_progress,
        )
        _set_model_prep_status(status)
        logger.info(f"[模型准备] 完成: {status}")
        with _MODEL_PREP_LOCK:
            _MODEL_PREP_STATE["error"] = None
    except Exception as exc:
        logger.error(f"[模型准备] 失败: {exc}")
        with _MODEL_PREP_LOCK:
            _MODEL_PREP_STATE["error"] = str(exc)
            # 把卡在 running 的步骤标为 error，避免前端一直显示“准备中”
            for step in _MODEL_PREP_STATE["steps"].values():
                if step.get("status") == "running":
                    step["status"] = "error"
                    step["message"] = f"下载/准备失败：{str(exc)[:120]}"
    finally:
        with _MODEL_PREP_LOCK:
            _MODEL_PREP_STATE["running"] = False


def _refresh_model_status_only():
    from pipeline.stage2_labeler import get_model_cache_status

    status = get_model_cache_status()
    _set_model_prep_status(status)
    return status


@app.on_event("startup")
async def startup_model_status_check():
    import logging
    logger = logging.getLogger("worker.startup")

    # 首次启动时检查模型缓存状态（快速，非阻塞）
    await asyncio.to_thread(_refresh_model_status_only)

    if not _AUTO_PREPARE_ON_STARTUP:
        logger.info("[启动] 模型自动预装已禁用 (CV_AUTO_TRAINER_WORKER_AUTO_PREPARE=off)，跳过启动时安装。")
        return

    status = _refresh_model_status_only()
    yoloe_ok = status.get("yoloe", {}).get("installed", False)
    moon_ok = status.get("moondream", {}).get("installed", False)

    need_yoloe = not yoloe_ok
    need_moon = _PREPARE_MOONDREAM_ON_STARTUP and not moon_ok

    if not (need_yoloe or need_moon):
        logger.info("[启动] 主力模型 YOLOE-26 已就绪，跳过预装。")
        return

    logger.info(
        f"[启动] 检测到未安装的模型，正在后台预装... "
        f"需要 YOLOE-26={need_yoloe}, Moondream2={need_moon}"
    )

    include_moondream = _PREPARE_MOONDREAM_ON_STARTUP

    with _MODEL_PREP_LOCK:
        if _MODEL_PREP_STATE["running"]:
            logger.info("[启动] 模型预装任务已在运行中，跳过重复启动。")
            return
        _MODEL_PREP_STATE["running"] = True
        _MODEL_PREP_STATE["include_moondream"] = include_moondream
        _MODEL_PREP_STATE["error"] = None
        if need_yoloe:
            _MODEL_PREP_STATE["steps"]["yoloe"] = {"status": "running", "message": "启动中准备 YOLOE-26"}
        if include_moondream and need_moon:
            _MODEL_PREP_STATE["steps"]["moondream"] = {"status": "pending", "message": "等待下载 Moondream2"}
        elif not include_moondream:
            _MODEL_PREP_STATE["steps"]["moondream"] = {"status": "optional", "message": "已选择跳过 Moondream2 离线质检"}

    # 在后台线程执行，不阻塞 uvicorn 启动
    asyncio.create_task(
        asyncio.to_thread(_run_model_prepare, include_moondream, include_locate, include_eagle)
    )


async def _safe_ws_send(ws: WebSocket, data: dict) -> bool:
    """Send JSON on WebSocket, return False if connection is already closed."""
    try:
        await ws.send_json(data)
        return True
    except (RuntimeError, WebSocketDisconnect):
        return False


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()
            try:
                await _handle_command(ws, data)
            except (RuntimeError, WebSocketDisconnect):
                break
            except Exception as e:
                if not await _safe_ws_send(ws, {"type": "error", "message": str(e)}):
                    break
    except WebSocketDisconnect:
        pass


async def _handle_command(ws: WebSocket, data: dict):
    cmd = data.get("type")
    payload = data.get("payload", {})
    loop = asyncio.get_running_loop()

    if cmd == "start_detection":
        from pipeline.stage2_labeler import run_detection, run_quality_check
        from utils.yolo_io import save_yolo_labels
        from utils.image_files import list_image_files

        # 解析前端传来的相对路径
        resolved_image_dir = str(_resolve_path(payload["image_dir"]))
        resolved_output_raw_dir = str(_resolve_path(payload["output_raw_dir"]))
        resolved_output_label_dir = str(_resolve_path(payload["output_label_dir"]))
        resolved_output_image_dir = str(_resolve_path(payload["output_image_dir"]))

        def _send(msg: dict):
            asyncio.run_coroutine_threadsafe(_safe_ws_send(ws, msg), loop)

        def make_progress(current, total, phase):
            _send(_build_gpu_info_msg())
            _send({
                "type": "progress",
                "stage": phase,
                "current": current,
                "total": total,
            })

        def count_boxes(box_map: dict) -> int:
            return sum(len(boxes) for boxes in box_map.values())

        def count_images_with_boxes(box_map: dict) -> int:
            return sum(1 for boxes in box_map.values() if boxes)

        def compute_class_balance(passed: dict, classes: list) -> dict:
            """
            统计每类标注框数量，给出训练前类别平衡预警。
            errors（阻断）：单类样本框 < 50
            warnings（提示）：单类比例 < 30% / < 10%
            """
            class_names = [c.get("class_name") or f"class_{i}" for i, c in enumerate(classes)]
            counts = {name: 0 for name in class_names}
            for boxes in passed.values():
                for box in boxes:
                    idx = box.get("class_idx")
                    if idx is not None and 0 <= idx < len(class_names):
                        counts[class_names[idx]] += 1
            warnings: list = []
            errors: list = []
            if counts:
                max_count = max(counts.values()) if counts else 0
                for name, cnt in counts.items():
                    ratio = (cnt / max_count) if max_count > 0 else 0.0
                    if cnt == 0:
                        errors.append({
                            "class": name, "count": cnt, "level": "error",
                            "message": f"[{name}] 没有任何有效标注框，无法训练该类别",
                        })
                    elif cnt < 50:
                        errors.append({
                            "class": name, "count": cnt, "level": "error",
                            "message": f"[{name}] 样本严重不足: {cnt} 个框（建议 ≥ 100）",
                        })
                    elif ratio < 0.1:
                        warnings.append({
                            "class": name, "count": cnt, "level": "warning",
                            "message": f"[{name}] 严重不平衡: 只占最大类的 {int(ratio*100)}%",
                        })
                    elif ratio < 0.3:
                        warnings.append({
                            "class": name, "count": cnt, "level": "warning",
                            "message": f"[{name}] 偏少: 只占最大类的 {int(ratio*100)}%",
                        })
            return {
                "counts": counts,
                "warnings": warnings,
                "errors": errors,
                "blocked": bool(errors),
            }

        def build_labeling_result(
            raw_boxes: dict,
            passed: dict,
            use_existing: bool,
            skip_quality_check: bool,
            qc_stats: Optional[dict] = None,
            class_balance: Optional[dict] = None,
        ) -> dict:
            raw_box_count = count_boxes(raw_boxes)
            passed_box_count = count_boxes(passed)
            labeled_count = count_images_with_boxes(passed)
            detected_image_count = count_images_with_boxes(raw_boxes)
            quality_filtered_box_count = 0 if use_existing or skip_quality_check else max(0, raw_box_count - passed_box_count)

            if image_total <= 0:
                message = "上传目录中没有可处理的图片。"
                suggestions = ["重新上传 jpg、jpeg 或 png 图片。", "确认任务上传目录没有被清空或移动。"]
            elif use_existing and passed_box_count <= 0:
                message = "未读取到有效的 YOLO 预标注文件。"
                suggestions = ["确认每张图片旁边有同名 .txt 标注文件。", "确认 .txt 每行格式为 class cx cy w h。", "取消“我已用 LabelImg 标注好数据”后让系统自动打标。"]
            elif raw_box_count <= 0:
                message = "YOLO-World 没有检测到任何候选框。"
                suggestions = ["检查需求确认页里的监测对象是否是图片中真实可见的物体。", "把提示词写得更具体，例如 person、helmet、forklift、car，而不是抽象事件。", "降低检测置信度后重试，或上传更清晰、目标更大的样本。"]
            elif passed_box_count <= 0 and not skip_quality_check:
                # 根据五维度拒绝原因 Top-1 给出针对性建议
                top_reason = None
                if qc_stats and qc_stats.get("reject_reasons"):
                    reasons = qc_stats["reject_reasons"]
                    top_reason = max(reasons, key=lambda k: reasons.get(k, 0)) if any(reasons.values()) else None
                if top_reason == "category_mismatch":
                    message = "YOLO-World 检出了候选框，但 Moondream 判定大部分框内容与类别不匹配（category_match 过低）。"
                    suggestions = ["返回需求确认页修改提示词，使其更接近图片中真实可见的物体。", "在意图确认页提供 5-10 张人工种子框示例，再训练专用模型。", "如确信类别正确，可临时降低 VQA 阈值或跳过 Moondream 质检。"]
                elif top_reason == "box_too_loose":
                    message = "候选框普遍过松，包含大量背景（tightness 过低）。"
                    suggestions = ["提高检测置信度阈值，过滤低置信度的大框。", "上传目标更大、构图更紧凑的样本。", "考虑后续用 SAM2 点提示精修边界。"]
                elif top_reason == "object_cut_off":
                    message = "候选框中目标普遍被截断（completeness 过低）。"
                    suggestions = ["上传目标完整出现在画面中的样本。", "调整图像尺寸 imgsz 让目标更易被完整识别。"]
                elif top_reason == "too_blurry":
                    message = "候选框普遍模糊（clarity 过低）。"
                    suggestions = ["上传更清晰、对焦良好的样本。", "避免运动模糊场景；改为静止帧。"]
                elif top_reason == "occluded":
                    message = "候选框中目标普遍被严重遮挡（no_occlusion_error 过低）。"
                    suggestions = ["上传目标可见度更高、未被遮挡的样本。"]
                else:
                    message = "YOLO-World 检出了候选框，但全部被 Moondream 五维度质检过滤。"
                    suggestions = ["先在环境准备页选择跳过 Moondream 质检，仅使用 YOLO-World 初筛。", "降低 VQA 质检阈值后重试。", "检查目标框是否过小、模糊、遮挡严重，或提示词与目标外观不匹配。"]
            elif labeled_count <= 0:
                message = "检测结果没有形成可训练的标注图片。"
                suggestions = ["调整监测对象提示词或上传已有 YOLO 标注后重试。"]
            else:
                message = "打标完成。"
                suggestions = []

            return {
                "image_count": image_total,
                "raw_box_count": raw_box_count,
                "detected_image_count": detected_image_count,
                "passed_box_count": passed_box_count,
                "quality_filtered_box_count": quality_filtered_box_count,
                "labeled_count": labeled_count,
                "mode": "existing_labels" if use_existing else "yolo_only" if skip_quality_check else "yolo_vqa",
                "message": message,
                "suggestions": suggestions,
                "qc_stats": qc_stats or None,
                "class_balance": class_balance or None,
            }

        image_total = len(list_image_files(resolved_image_dir))
        await _safe_ws_send(ws, _build_gpu_info_msg())
        await _safe_ws_send(ws, {
            "type": "progress",
            "stage": "detection",
            "current": 0,
            "total": image_total,
        })

        try:
            use_existing = payload.get("use_existing_labels", False)
            skip_quality_check = payload.get("skip_quality_check", False)
            full_classes = payload["classes"]

            # ── v9.0 P1：三路由引擎选择（在 run_detection 之前决定） ──
            from pipeline.engine_router import (
                select_engine,
                select_detection_engine,
                remap_raw_boxes,
                merge_raw_boxes,
            )

            # 引擎选择（支持 yoloe / vlm_api / grounding_dino / yolo_world / locate_anything / auto）
            engine_preference = str(payload.get("engine_preference", "auto") or "auto").strip().lower()
            visual_prompts = payload.get("visual_prompts") or []
            task_id = payload.get("task_id")

            # 若用户提供了视觉参考框且处于 auto 模式，优先走 YOLOE-26 视觉提示（专治工业冷门部件）
            effective_pref = "yoloe" if (visual_prompts and engine_preference == "auto") else engine_preference
            eagle_engine_decision = select_detection_engine(
                full_classes,
                user_preference=effective_pref,
            )

            if eagle_engine_decision["engine"] in ("yoloe", "vlm_api", "locate_anything") and eagle_engine_decision.get("available", True):
                chosen_engine = eagle_engine_decision["engine"]
                engine_reason = eagle_engine_decision.get("reason", f"{chosen_engine} 自动选择")
                engine_decision = eagle_engine_decision
            else:
                # 回退到原有三路由逻辑
                engine_decision = select_engine(
                    full_classes,
                    task_type=payload.get("task_type", ""),
                    user_preference=effective_pref,
                )
                chosen_engine = engine_decision["engine"] if not use_existing else "existing_labels"
                engine_reason = engine_decision.get("reason", "")

            if not use_existing:
                await _safe_ws_send(ws, {
                    "type": "progress",
                    "stage": "detection",
                    "current": 0,
                    "total": image_total,
                    "engine": chosen_engine,
                    "message": f"打标引擎：{chosen_engine}（{engine_reason}）",
                })

            def _run_yolo_world(classes_subset):
                return run_detection(
                    image_dir=str(resolved_image_dir),
                    classes=classes_subset,
                    output_raw_dir=str(resolved_output_raw_dir),
                    conf_threshold=payload.get("conf_threshold", 0.25),
                    iou_threshold=payload.get("iou_threshold", 0.45),
                    batch_size=payload.get("batch_size", 4),
                    imgsz=payload.get("imgsz", 1280),
                    progress_callback=make_progress,
                    use_existing_labels=use_existing,
                )

            def _run_yoloe(classes_subset):
                from pipeline.yoloe_detector import run_yoloe_detection
                return run_yoloe_detection(
                    image_dir=str(resolved_image_dir),
                    classes=classes_subset,
                    output_raw_dir=str(resolved_output_raw_dir),
                    conf_threshold=payload.get("conf_threshold", 0.25),
                    iou_threshold=payload.get("iou_threshold", 0.45),
                    batch_size=payload.get("batch_size", 4),
                    imgsz=payload.get("imgsz", 1280),
                    visual_prompts=visual_prompts or None,
                    progress_callback=make_progress,
                )

            def _run_vlm_api(classes_subset):
                from pipeline.vlm_api_engine import run_vlm_api_detection
                return run_vlm_api_detection(
                    image_dir=str(resolved_image_dir),
                    classes=classes_subset,
                    output_raw_dir=str(resolved_output_raw_dir),
                    task_id=task_id,
                    conf_threshold=payload.get("conf_threshold", 0.25),
                    progress_callback=make_progress,
                )

            def _run_locate_anything(classes_subset):
                from pipeline.stage2_labeler import run_locate_anything_detection
                return run_locate_anything_detection(
                    image_dir=str(resolved_image_dir),
                    classes=classes_subset,
                    output_raw_dir=str(resolved_output_raw_dir),
                    conf_threshold=payload.get("conf_threshold", 0.25),
                    batch_size=payload.get("batch_size", 4),
                    progress_callback=make_progress,
                )

            def _run_gdino(classes_subset):
                from pipeline.grounding_dino_detector import run_grounding_dino_detection
                return run_grounding_dino_detection(
                    image_dir=str(resolved_image_dir),
                    classes=classes_subset,
                    output_raw_dir=str(resolved_output_raw_dir),
                    box_threshold=payload.get("conf_threshold", 0.25),
                    text_threshold=0.25,
                    progress_callback=make_progress,
                )

            # 根据选择的引擎执行检测（已彻底下线 YOLO-World，统一以 YOLOE-26 作为主力与兜底）
            if use_existing:
                raw_boxes = await asyncio.to_thread(_run_yolo_world, full_classes)
                engine_used = "existing_labels"
            elif chosen_engine == "yoloe":
                raw_boxes = await asyncio.to_thread(_run_yoloe, full_classes)
                engine_used = "yoloe_vp" if visual_prompts else "yoloe"
            elif chosen_engine == "vlm_api":
                raw_boxes = await asyncio.to_thread(_run_vlm_api, full_classes)
                engine_used = "vlm_api"
            elif chosen_engine == "locate_anything":
                raw_boxes = await asyncio.to_thread(_run_locate_anything, full_classes)
                engine_used = "locate_anything"
            elif chosen_engine == "grounding_dino":
                from pipeline.grounding_dino_detector import is_grounding_dino_available
                if is_grounding_dino_available():
                    raw_boxes = await asyncio.to_thread(_run_gdino, full_classes)
                    engine_used = "grounding_dino"
                else:
                    await _safe_ws_send(ws, {
                        "type": "progress",
                        "stage": "detection",
                        "current": 0,
                        "total": image_total,
                        "engine": "grounding_dino_unavailable",
                        "message": "Grounding DINO 不可用，已自动回退 YOLOE-26",
                    })
                    raw_boxes = await asyncio.to_thread(_run_yoloe, full_classes)
                    engine_used = "yoloe_vp" if visual_prompts else "yoloe"
            else:
                raw_boxes = await asyncio.to_thread(_run_yoloe, full_classes)
                engine_used = "yoloe_vp" if visual_prompts else "yoloe"

            # 安全网：任何情况下召回为 0 且 GDINO 可用 → 再尝试一次 GDINO
            fallback_engine = payload.get("fallback_engine", True)
            if (
                fallback_engine
                and not use_existing
                and engine_used in ("yoloe", "yoloe_vp")
                and sum(len(b) for b in raw_boxes.values()) == 0
            ):
                from pipeline.grounding_dino_detector import is_grounding_dino_available
                if is_grounding_dino_available():
                    await _safe_ws_send(ws, {
                        "type": "progress",
                        "stage": "detection",
                        "current": 0,
                        "total": image_total,
                        "engine": "grounding_dino",
                        "message": "YOLOE-26 召回 0，自动尝试 Grounding DINO 补检",
                    })
                    try:
                        raw_boxes = await asyncio.to_thread(_run_gdino, full_classes)
                        engine_used = "grounding_dino"
                    except Exception as gd_exc:
                        await _safe_ws_send(ws, {
                            "type": "progress",
                            "stage": "detection",
                            "current": image_total,
                            "total": image_total,
                            "engine": "grounding_dino_failed",
                            "message": f"Grounding DINO 调用失败：{gd_exc}",
                        })

            qc_stats: Optional[dict] = None
            if use_existing or skip_quality_check:
                # 预标注数据：跳过 Moondream VQA 质检，直接使用已有标注
                import json as _json

                await _safe_ws_send(ws, _build_gpu_info_msg())

                with open(f"{resolved_output_raw_dir}/raw_boxes.json", encoding="utf-8") as _f:
                    passed = _json.load(_f)

                # 发送质检跳过消息
                await _safe_ws_send(ws, {
                    "type": "progress",
                    "stage": "quality_check_skipped",
                    "current": image_total,
                    "total": image_total,
                })
            else:
                # 第二段：VQA 质检
                # 选择 VQA 引擎
                vqa_engine_pref = payload.get("vqa_engine_preference", "auto")
                from pipeline.engine_router import select_vqa_engine
                vqa_engine_decision = select_vqa_engine(user_preference=vqa_engine_pref)
                
                if vqa_engine_decision["engine"] == "eagle_vqa" and vqa_engine_decision.get("available"):
                    from pipeline.stage2_labeler import run_eagle_vqa_quality_check
                    await _safe_ws_send(ws, {
                        "type": "progress",
                        "stage": "quality_check",
                        "current": 0,
                        "total": 1,
                        "engine": "eagle_vqa",
                        "message": f"VQA 引擎：Eagle2.5-8B（{vqa_engine_decision['reason']}）",
                    })
                    passed, qc_stats = await asyncio.to_thread(
                        run_eagle_vqa_quality_check,
                        raw_boxes_path=f"{resolved_output_raw_dir}/raw_boxes.json",
                        min_confidence=payload.get("qa_threshold", 0.5),
                        progress_callback=make_progress,
                    )
                elif vqa_engine_decision["engine"] == "vlm_api":
                    from pipeline.vlm_api_engine import run_vlm_api_quality_check
                    await _safe_ws_send(ws, {
                        "type": "progress",
                        "stage": "quality_check",
                        "current": 0,
                        "total": 1,
                        "engine": "vlm_api",
                        "message": f"VQA 引擎：统一 VLM（{vqa_engine_decision['reason']}）",
                    })
                    try:
                        passed, qc_stats = await asyncio.to_thread(
                            run_vlm_api_quality_check,
                            raw_boxes_path=f"{resolved_output_raw_dir}/raw_boxes.json",
                            task_id=task_id,
                            min_confidence=payload.get("qa_threshold", 0.5),
                            progress_callback=make_progress,
                            dim_thresholds=payload.get("qa_dim_thresholds"),
                        )
                    except Exception as vlm_qc_exc:
                        await _safe_ws_send(ws, {
                            "type": "progress",
                            "stage": "quality_check",
                            "current": 0,
                            "total": 1,
                            "engine": "moondream",
                            "message": f"统一 VLM 质检不可用（{vlm_qc_exc}），自动回退本地 Moondream2",
                        })
                        passed, qc_stats = await asyncio.to_thread(
                            run_quality_check,
                            raw_boxes_path=f"{resolved_output_raw_dir}/raw_boxes.json",
                            min_confidence=payload.get("qa_threshold", 0.5),
                            progress_callback=make_progress,
                            dim_thresholds=payload.get("qa_dim_thresholds"),
                        )
                else:
                    await _safe_ws_send(ws, {
                        "type": "progress",
                        "stage": "quality_check",
                        "current": 0,
                        "total": 1,
                        "engine": "moondream",
                        "message": f"VQA 引擎：Moondream2（{vqa_engine_decision.get('reason', '自动选择')}）",
                    })
                    passed, qc_stats = await asyncio.to_thread(
                        run_quality_check,
                        raw_boxes_path=f"{resolved_output_raw_dir}/raw_boxes.json",
                        min_confidence=payload.get("qa_threshold", 0.5),
                        progress_callback=make_progress,
                        dim_thresholds=payload.get("qa_dim_thresholds"),
                    )

            # 最终 NMS：合并多引擎/多轮检测后可能残留同类重复框；
            # 用户自带的预标注不动。nms_iou_threshold<=0 可关闭。
            nms_removed = 0
            if not use_existing:
                from utils.box_filter import DEFAULT_FINAL_NMS_IOU, nms_per_image

                passed, nms_removed = nms_per_image(
                    passed, payload.get("nms_iou_threshold", DEFAULT_FINAL_NMS_IOU)
                )

            enable_sam2_seg = bool(payload.get("enable_sam2_seg", False))
            sam2_stats = None
            if enable_sam2_seg and not use_existing:
                from pipeline.sam2_refiner import save_yolo_seg_dataset

                await _safe_ws_send(ws, {
                    "type": "progress",
                    "stage": "sam2_refine",
                    "current": 0,
                    "total": max(1, count_images_with_boxes(passed)),
                    "message": "正在使用 SAM 2.1 生成像素级多边形掩码（YOLO-Seg）...",
                })
                sam2_stats = await asyncio.to_thread(
                    save_yolo_seg_dataset,
                    passed,
                    output_label_dir=resolved_output_label_dir,
                    output_image_dir=resolved_output_image_dir,
                    weights=payload.get("sam2_weights", "sam2.1_b.pt"),
                    progress_callback=make_progress,
                )
            else:
                await asyncio.to_thread(
                    save_yolo_labels,
                    passed,
                    output_label_dir=resolved_output_label_dir,
                    output_image_dir=resolved_output_image_dir,
                )

            class_balance = compute_class_balance(passed, payload.get("classes", []))
            result_payload = build_labeling_result(
                raw_boxes, passed, use_existing, skip_quality_check, qc_stats, class_balance
            )
            result_payload["engine_used"] = engine_used
            result_payload["nms_removed_count"] = nms_removed
            result_payload["annotation_format"] = "yolo_seg" if (enable_sam2_seg and not use_existing) else "yolo_bbox"
            if sam2_stats is not None:
                result_payload["sam2_stats"] = sam2_stats
            await _safe_ws_send(ws, {
                "type": "stage_complete",
                "stage": "labeling",
                "result": result_payload,
            })
        except CancelError:
            await _safe_ws_send(ws, {"type": "cancel_ack", "cancelled": True, "stage": "labeling"})

    elif cmd == "start_augmentation":
        from pipeline.stage25_augmentor import augment_dataset
        from utils.image_files import list_image_files

        def _send(msg: dict):
            asyncio.run_coroutine_threadsafe(_safe_ws_send(ws, msg), loop)

        def aug_progress(current, total, _phase):
            _send({
                "type": "progress",
                "stage": "augmentation",
                "current": current,
                "total": total,
            })

        src_image_dir = _resolve_path(payload["src_image_dir"])
        src_label_dir = _resolve_path(payload["src_label_dir"])
        output_image_dir = _resolve_path(payload["output_image_dir"])
        output_label_dir = _resolve_path(payload["output_label_dir"])

        if not list_image_files(src_image_dir):
            await _safe_ws_send(ws, {
                "type": "error",
                "stage": "augmentation",
                "message": (
                    f"增强无法开始：上一阶段没有生成有效标注图片，源目录为空：{src_image_dir}。"
                    "请返回需求确认页调整监测对象提示词，或上传已有 YOLO 标注后重新打标。"
                ),
            })
            return

        result = await asyncio.to_thread(
            augment_dataset,
            src_image_dir=str(src_image_dir),
            src_label_dir=str(src_label_dir),
            output_image_dir=str(output_image_dir),
            output_label_dir=str(output_label_dir),
            target_count=payload["target_count"],
            strength=payload.get("strength", "medium"),
            enabled=payload.get("enabled"),
            progress_callback=aug_progress,
            delete_original=payload.get("delete_original", False),
            min_visibility=payload.get("min_visibility", 0.1),
            max_per_image=payload.get("max_per_image", 10),
        )

        await _safe_ws_send(ws, {
            "type": "stage_complete",
            "stage": "augmentation",
            "result": result,
        })

    elif cmd == "start_local_training":
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        from pipeline.local_trainer import LocalTrainer

        global _ACTIVE_LOCAL_TRAINER
        trainer = LocalTrainer()
        with _ACTIVE_LOCAL_TRAINER_LOCK:
            _ACTIVE_LOCAL_TRAINER = trainer

        def _send(msg: dict):
            asyncio.run_coroutine_threadsafe(_safe_ws_send(ws, msg), loop)

        def training_progress_cb(status: dict):
            _send({
                "type": "training_progress",
                "currentEpoch": status.get("current_epoch", 0),
                "totalEpochs": status.get("total_epochs", 100),
                "currentMap": status.get("current_map", 0.0),
                "done": status.get("done", False),
            })

        task_id = payload.get("task_id", "")
        train_config = payload.get("train_config", {})

        # 解析前端传来的相对路径（如 '../backend/uploads/...' -> 项目根目录下的绝对路径）
        raw_dataset_dir = payload.get("dataset_dir", "dataset")
        dataset_dir = str(_resolve_path(raw_dataset_dir))
        # 增量训练时使用合并后的 data.yaml（由 startIncremental API 生成）
        raw_data_yaml = payload.get("data_yaml")
        data_yaml = str(_resolve_path(raw_data_yaml)) if raw_data_yaml else None

        try:
            artifacts = await asyncio.to_thread(
                trainer.train,
                dataset_dir=dataset_dir,
                train_config=train_config,
                progress_callback=training_progress_cb,
                data_yaml=data_yaml,
            )

            await _safe_ws_send(ws, {
                "type": "training_complete",
                "mode": "local",
                "task_id": task_id,
                "artifacts": artifacts,
                "metrics": {
                    "current_epoch": train_config.get("epochs", 100),
                    "total_epochs": train_config.get("epochs", 100),
                    "current_map": artifacts.get("best_map", 0.0),
                    "best_map": artifacts.get("best_map", 0.0),
                    "last_map": artifacts.get("last_map", 0.0),
                },
            })

            # 通知后端写入数据库（即使前端 WebSocket 断连也能保证闭环）
            if task_id:
                _notify_backend_complete(task_id, artifacts, train_config)

        except Exception as e:
            await _safe_ws_send(ws, {
                "type": "training_error",
                "message": str(e),
                "recoverable": train_config.get("resume_last", False),
            })
            if task_id:
                _notify_backend_error(task_id, str(e))
        finally:
            with _ACTIVE_LOCAL_TRAINER_LOCK:
                if _ACTIVE_LOCAL_TRAINER is trainer:
                    _ACTIVE_LOCAL_TRAINER = None

    elif cmd == "start_seed_training":
        from pipeline.seed_trainer import prepare_seed_dataset, run_seed_training
        from pipeline.seed_auto_labeler import run_seed_auto_labeling, merge_seed_and_auto_labels

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        task_id = payload.get("task_id", "")
        task_dir = str(_resolve_upload_root() / task_id) if task_id else ""
        class_names = payload.get("class_names", [])

        if not task_dir or not Path(task_dir).exists():
            await _safe_ws_send(ws, {"type": "error", "message": f"Task directory not found: {task_dir}"})
            return

        def _send_seed(msg: dict):
            asyncio.run_coroutine_threadsafe(_safe_ws_send(ws, msg), loop)

        try:
            # Phase 1: Prepare dataset
            await _safe_ws_send(ws, {"type": "seed_training_started"})
            prep = await loop.run_in_executor(
                None,
                lambda: prepare_seed_dataset(task_dir, class_names),
            )

            # Phase 2: Train seed model
            def _train_progress(msg):
                _send_seed(msg)

            result = await loop.run_in_executor(
                None,
                lambda: run_seed_training(
                    dataset_dir=prep["dataset_dir"],
                    class_names=class_names,
                    progress_callback=_train_progress,
                    device=get_device(),
                ),
            )

            await _safe_ws_send(ws, {
                "type": "seed_training_complete",
                "seed_model_path": result["seed_model_path"],
                "best_map": result["best_map"],
                "training_time_seconds": result["training_time_seconds"],
            })

            # Phase 3: Auto-label remaining images
            def _auto_label_progress(msg):
                _send_seed(msg)

            auto_result = await loop.run_in_executor(
                None,
                lambda: run_seed_auto_labeling(
                    seed_model_path=result["seed_model_path"],
                    task_dir=task_dir,
                    class_names=class_names,
                    progress_callback=_auto_label_progress,
                    high_conf=payload.get("high_conf", 0.5),
                    low_conf=payload.get("low_conf", 0.25),
                ),
            )

            # Phase 4: Merge labels
            merge_result = await loop.run_in_executor(
                None,
                lambda: merge_seed_and_auto_labels(task_dir, class_names),
            )

            await _safe_ws_send(ws, {
                "type": "seed_auto_label_complete",
                "auto_accepted": auto_result["auto_accepted"],
                "needs_review": auto_result["needs_review"],
                "no_detection": auto_result["no_detection"],
                "avg_confidence": auto_result["avg_confidence"],
                "total_labeled": merge_result["total_labeled"],
            })

        except Exception as e:
            await _safe_ws_send(ws, {"type": "error", "message": f"Seed training failed: {str(e)}"})

    elif cmd == "cancel":
        cancel_current_stage()
        with _ACTIVE_LOCAL_TRAINER_LOCK:
            active_trainer = _ACTIVE_LOCAL_TRAINER
        if active_trainer is not None:
            await asyncio.to_thread(active_trainer.cancel)
        await _safe_ws_send(ws, {"type": "cancel_ack", "cancelled": True})

    elif cmd == "ping":
        await _safe_ws_send(ws, {"type": "pong"})


def _notify_backend_complete(task_id: str, artifacts: dict, train_config: dict):
    """训练完成后通知后端写入 artifact_paths 和 mAP"""
    try:
        payload = {
            "task_id": task_id,
            "status": "complete",
            "artifacts": artifacts,
            "metrics": {
                "current_epoch": train_config.get("epochs", 100),
                "total_epochs": train_config.get("epochs", 100),
                "current_map": artifacts.get("best_map", 0.0),
            },
        }
        httpx.post(
            f"{_BACKEND_BASE_URL}/api/training/worker-callback",
            json=payload,
            headers={"X-Worker-Secret": _WORKER_CALLBACK_SECRET},
            timeout=15,
        )
    except Exception:
        pass  # 后端回调失败不影响前端体验


def _notify_backend_error(task_id: str, error_msg: str):
    """训练出错后通知后端记录错误"""
    try:
        httpx.post(
            f"{_BACKEND_BASE_URL}/api/training/worker-callback",
            json={"task_id": task_id, "status": "error", "error_message": error_msg},
            headers={"X-Worker-Secret": _WORKER_CALLBACK_SECRET},
            timeout=15,
        )
    except Exception:
        pass


def _build_gpu_info_msg() -> dict:
    from pipeline.gpu_manager import get_hardware_report

    return get_hardware_report()


@app.get("/gpu-info")
def get_gpu_info():
    return _build_gpu_info_msg()


@app.get("/model-status")
def get_model_status():
    _refresh_model_status_only()

    with _MODEL_PREP_LOCK:
        return copy.deepcopy(_MODEL_PREP_STATE)


@app.post("/prepare-models")
async def prepare_models(payload: dict):
    include_moondream = bool(payload.get("include_moondream", False))
    include_locate_anything = bool(payload.get("include_locate_anything", False))
    include_eagle_vqa = bool(payload.get("include_eagle_vqa", False))

    with _MODEL_PREP_LOCK:
        if _MODEL_PREP_STATE["running"]:
            return dict(_MODEL_PREP_STATE)
        _MODEL_PREP_STATE["running"] = True
        _MODEL_PREP_STATE["include_moondream"] = include_moondream
        _MODEL_PREP_STATE["include_locate_anything"] = include_locate_anything
        _MODEL_PREP_STATE["include_eagle_vqa"] = include_eagle_vqa
        _MODEL_PREP_STATE["error"] = None
        _MODEL_PREP_STATE["steps"]["yoloe"] = {"status": "running", "message": "准备 YOLOE-26 权重"}
        if include_locate_anything:
            _MODEL_PREP_STATE["steps"]["locate_anything"] = {"status": "pending", "message": "等待下载 LocateAnything-3B"}
        if include_eagle_vqa:
            _MODEL_PREP_STATE["steps"]["eagle_vqa"] = {"status": "pending", "message": "等待下载 Eagle2.5-8B"}
        if include_moondream:
            _MODEL_PREP_STATE["steps"]["moondream"] = {"status": "pending", "message": "等待下载 Moondream2"}
        else:
            _MODEL_PREP_STATE["steps"]["moondream"] = {"status": "optional", "message": "已选择跳过 Moondream2 离线质检"}

    asyncio.create_task(asyncio.to_thread(
        _run_model_prepare, include_moondream, include_locate_anything, include_eagle_vqa
    ))

    with _MODEL_PREP_LOCK:
        return dict(_MODEL_PREP_STATE)


@app.post("/detection-preview")
async def detection_preview(payload: dict):
    import logging
    from fastapi import HTTPException

    try:
        return await _detection_preview_impl(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logging.getLogger("worker.preview").exception("detection_preview failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


async def _detection_preview_impl(payload: dict):
    from pipeline.stage2_labeler import run_detection
    from utils.image_files import list_image_files
    from utils.box_filter import filter_boxes, nms
    import cv2
    import numpy as np

    image_dir = _resolve_path(payload["image_dir"])
    classes = payload.get("classes", [])
    max_images = max(1, min(int(payload.get("max_images", 3)), 4))
    accepted_conf_threshold = float(payload.get("conf_threshold", 0.20))
    show_rejected = bool(payload.get("show_rejected", False))
    diagnostic_conf_threshold = (
        float(payload.get("diagnostic_conf_threshold", min(0.05, accepted_conf_threshold)))
        if show_rejected
        else accepted_conf_threshold
    )
    iou_threshold = float(payload.get("iou_threshold", 0.45))
    imgsz = int(payload.get("imgsz", 1280))
    engine_pref = str(payload.get("engine_preference", "auto") or "auto").strip().lower()
    prompts_used = []
    for class_item in classes:
        for prompt in [*(class_item.get("prompt_aliases") or []), class_item.get("prompt", "")]:
            value = str(prompt or "").strip()
            if value and value not in prompts_used:
                prompts_used.append(value)

    image_paths = list_image_files(image_dir)[:max_images]
    # 兼容视频拆帧目录：若 images 为空，自动尝试同级 video_frames
    if not image_paths and image_dir.name == "images":
        vf_dir = image_dir.parent / "video_frames"
        if vf_dir.is_dir():
            image_paths = list_image_files(vf_dir)[:max_images]
            if image_paths:
                image_dir = vf_dir
    if not image_paths:
        return {
            "total_images": 0,
            "raw_box_count": 0,
            "accepted_box_count": 0,
            "engine_used": "none",
            "results": [],
            "message": f"预览目录中没有可处理图片: {image_dir}",
        }

    with tempfile.TemporaryDirectory(prefix="cv_preview_") as tmp:
        preview_dir = Path(tmp) / "images"
        raw_dir = Path(tmp) / "raw"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for src in image_paths:
            dst = preview_dir / src.name
            try:
                dst.symlink_to(src)
            except Exception:
                import shutil
                shutil.copy(src, dst)

        # 按用户选择的打标引擎路由（已彻底移除 YOLO-World；旧值 yolo_world 自动映射到 yoloe）
        visual_prompts = payload.get("visual_prompts") or []
        task_id = payload.get("task_id")
        chosen_engine = "yoloe" if engine_pref == "yolo_world" else engine_pref
        if visual_prompts and chosen_engine == "auto":
            chosen_engine = "yoloe"
        elif chosen_engine == "auto":
            try:
                from pipeline.engine_router import select_detection_engine
                chosen_engine = select_detection_engine(classes, user_preference="auto").get("engine", "yoloe")
            except Exception:
                chosen_engine = "yoloe"

        engine_used = "yoloe"
        engine_fallback_note = None
        raw_boxes = None
        if chosen_engine == "vlm_api":
            try:
                from pipeline.vlm_api_engine import run_vlm_api_detection
                raw_boxes = await asyncio.to_thread(
                    run_vlm_api_detection,
                    image_dir=str(preview_dir),
                    classes=classes,
                    output_raw_dir=str(raw_dir),
                    task_id=task_id,
                    conf_threshold=diagnostic_conf_threshold,
                    progress_callback=None,
                )
                engine_used = "vlm_api"
            except Exception as exc:
                engine_fallback_note = f"统一 VLM 试打标失败（{exc}），已回退 YOLOE-26"
                raw_boxes = None
        elif chosen_engine == "grounding_dino":
            try:
                from pipeline.grounding_dino_detector import (
                    is_grounding_dino_available,
                    run_grounding_dino_detection,
                )
                if is_grounding_dino_available():
                    raw_boxes = await asyncio.to_thread(
                        run_grounding_dino_detection,
                        image_dir=str(preview_dir),
                        classes=classes,
                        output_raw_dir=str(raw_dir),
                        box_threshold=diagnostic_conf_threshold,
                        text_threshold=max(0.20, diagnostic_conf_threshold),
                        progress_callback=None,
                    )
                    engine_used = "grounding_dino"
                else:
                    engine_fallback_note = "Grounding DINO 权重或依赖未就绪，已自动回退 YOLOE-26"
                    raw_boxes = None
            except Exception as exc:
                engine_fallback_note = f"Grounding DINO 运行失败（{exc}），已回退 YOLOE-26"
                raw_boxes = None
        elif chosen_engine == "locate_anything":
            try:
                from pipeline.stage2_labeler import run_locate_anything_detection
                raw_boxes = await asyncio.to_thread(
                    run_locate_anything_detection,
                    image_dir=str(preview_dir),
                    classes=classes,
                    output_raw_dir=str(raw_dir),
                    conf_threshold=diagnostic_conf_threshold,
                    batch_size=1,
                    progress_callback=None,
                )
                engine_used = "locate_anything"
            except Exception as exc:
                engine_fallback_note = f"LocateAnything-3B 未就绪（{exc}），已回退 YOLOE-26"
                raw_boxes = None

        if raw_boxes is None:
            from pipeline.yoloe_detector import run_yoloe_detection
            try:
                raw_boxes = await asyncio.to_thread(
                    run_yoloe_detection,
                    image_dir=str(preview_dir),
                    classes=classes,
                    output_raw_dir=str(raw_dir),
                    conf_threshold=diagnostic_conf_threshold,
                    iou_threshold=iou_threshold,
                    batch_size=1,
                    imgsz=imgsz,
                    visual_prompts=visual_prompts or None,
                    progress_callback=None,
                )
                engine_used = "yoloe_vp" if visual_prompts else "yoloe"
            except Exception as ye_exc:
                prefix = f"{engine_fallback_note}；" if engine_fallback_note else ""
                raise RuntimeError(
                    f"{prefix}YOLOE-26 运行失败（{ye_exc}）。请确认 models/ultralytics/ 已放入 yoloe-26s-seg.pt 与 mobileclip_blt.ts，或改用「统一 VLM 中文定位」。"
                ) from ye_exc

        results = []
        per_class_counts: dict[str, int] = {
            str(c.get("class_name", "")): 0 for c in classes if isinstance(c, dict) and c.get("class_name")
        }
        total_accepted = 0
        total_candidates = 0

        for img_path, boxes in raw_boxes.items():
            # 使用字节流 imdecode 读取，避免中文文件名（如「未标记3.png」）在部分环境 cv2.imread 返回 None
            try:
                raw_bytes = Path(img_path).read_bytes()
                img = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                img = None
            if img is None:
                continue
            h, w = img.shape[:2]

            # 先按最小面积过滤，再做同类 NMS 去重，避免重叠烂框堆叠
            filtered = filter_boxes(
                boxes,
                min_confidence=0.0,
                min_area=0.0005,
            )
            deduped = nms(filtered, iou_threshold=iou_threshold, class_aware=True)
            total_candidates += len(deduped)

            # 仅绘制并统计达到置信度阈值的有效检测框（不再把 3%/5%/6% 废框画满屏！）
            accepted_boxes = [
                b for b in deduped if float(b.get("conf", 0)) >= accepted_conf_threshold
            ]
            low_conf_count = len(deduped) - len(accepted_boxes)
            draw_boxes = deduped if show_rejected else accepted_boxes

            for box in draw_boxes:
                conf_val = float(box.get("conf", 0))
                accepted = conf_val >= accepted_conf_threshold
                cx, cy, bw, bh = box["bbox_xywhn"]
                x1 = max(0, int((cx - bw / 2) * w))
                y1 = max(0, int((cy - bh / 2) * h))
                x2 = min(w - 1, int((cx + bw / 2) * w))
                y2 = min(h - 1, int((cy + bh / 2) * h))
                color = (91, 245, 217) if accepted else (0, 154, 255)  # BGR: 荧光绿/橙色
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label = f"{box.get('class_name', 'target')} {conf_val:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ly = max(th + 6, y1)
                cv2.rectangle(img, (x1, ly - th - 6), (x1 + tw + 8, ly), (23, 27, 32), -1)
                cv2.putText(img, label, (x1 + 4, ly - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            for box in accepted_boxes:
                cname = str(box.get("class_name", ""))
                per_class_counts[cname] = per_class_counts.get(cname, 0) + 1
            total_accepted += len(accepted_boxes)

            ok, encoded = cv2.imencode(".jpg", img)
            if not ok:
                continue
            results.append({
                "image_name": Path(img_path).name,
                "image_base64": base64.b64encode(encoded.tobytes()).decode("utf-8"),
                "detections": [
                    {
                        "class_name": box.get("class_name", ""),
                        "prompt": box.get("prompt", ""),
                        "confidence": float(box.get("conf", 0)),
                        "accepted": float(box.get("conf", 0)) >= accepted_conf_threshold,
                        "bbox_xywhn": box.get("bbox_xywhn", []),
                    }
                    for box in draw_boxes
                ],
                "detection_count": len(accepted_boxes),
                "low_conf_filtered_count": low_conf_count,
            })

        missing_classes = [k for k, v in per_class_counts.items() if v == 0]
        if total_accepted > 0 and not missing_classes:
            message = f"{engine_used} 预览完成，所有目标类别均有检出"
            suggestions = [
                "请目视检查框位置是否贴合目标边缘；若个别误检较多，可适当调高置信度阈值。",
            ]
        elif total_accepted > 0 and missing_classes:
            message = f"{engine_used} 部分目标未检出：{', '.join(missing_classes)}"
            suggestions = [
                "零样本开放词模型（如 YOLO-World）对通用大类（车辆/人员）效果好，但对工业专有小部件（三角木/加油枪/特定轮胎）容易漏检。",
                "建议在「检测配置」切到 Grounding DINO 复测，或直接走「手标 10~20 张种子图 → 种子训练滚雪球」路线训出专用高召回模型。",
            ]
        else:
            message = f"{engine_used} 在置信度 ≥ {accepted_conf_threshold:.2f} 下未检出有效目标"
            suggestions = [
                "可适当调低置信度阈值（如 0.12~0.18）或切换为 Grounding DINO 重试。",
                "对于工业专有部件（如三角木/仓口/特定工具），最稳妥高效的做法是直接走「手标 10~20 张种子图滚雪球」路线。",
            ]
        if engine_fallback_note:
            suggestions.insert(0, engine_fallback_note)

        return {
            "total_images": len(image_paths),
            "raw_box_count": total_accepted,
            "accepted_box_count": total_accepted,
            "candidate_box_count": total_candidates,
            "diagnostic_conf_threshold": diagnostic_conf_threshold,
            "accepted_conf_threshold": accepted_conf_threshold,
            "engine_used": engine_used,
            "per_class_counts": per_class_counts,
            "missing_classes": missing_classes,
            "imgsz": imgsz,
            "prompts_used": prompts_used,
            "results": results,
            "message": message,
            "suggestions": suggestions,
        }


@app.post("/check-health")
def check_health():
    return {
        "status": "ok",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host=WORKER_HOST, port=WORKER_PORT)
