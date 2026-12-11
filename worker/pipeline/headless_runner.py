"""无头 GPU 批跑执行器（M4）：在租赁 GPU 机器免开前端，直接从任务断点跑完打标 / 增强 / 划分 / 训练。

安全防呆：
- 启动前强制检查 `get_hardware_report()`：若发现 `cudaMismatch`（有 NVIDIA 卡但装了 CPU 版 torch），直接报错退出，
  绝不让用户在付费 GPU 上白白用 CPU 空跑！
- 若传入 `require_gpu=True` 且当前设备是 CPU，同样直接中止。
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(PROJECT_ROOT / "backend"), str(PROJECT_ROOT / "worker")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _extract_classes(task, image_dir: Path) -> list[dict]:
    vlm = task.vlm_result
    raw_list = []
    if isinstance(vlm, list):
        raw_list = vlm
    elif isinstance(vlm, dict) and isinstance(vlm.get("classes"), list):
        raw_list = vlm["classes"]
    if raw_list:
        out = []
        for idx, c in enumerate(raw_list):
            if isinstance(c, dict):
                name = str(c.get("class_name") or f"class_{idx}")
                out.append({
                    "class_name": name,
                    "prompt": str(c.get("prompt") or name),
                    "negative_prompt": str(c.get("negative_prompt") or ""),
                    "color_hint": c.get("color_hint"),
                })
            else:
                out.append({"class_name": str(c), "prompt": str(c), "negative_prompt": "", "color_hint": None})
        return out
    # 回退：从 images/classes.txt 读取（COCO/VOC 导入或 LabelImg 生成）
    classes_txt = image_dir / "classes.txt"
    if classes_txt.is_file():
        names = [l.strip() for l in classes_txt.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [{"class_name": n, "prompt": n, "negative_prompt": "", "color_hint": None} for n in names]
    return []


def run_task_headless(
    task_id: str,
    steps: str = "auto",
    model: Optional[str] = None,
    epochs: Optional[int] = None,
    imgsz: Optional[int] = None,
    batch: Optional[int] = None,
    engine: str = "auto",
    enable_vqa: bool = False,
    vqa_engine: str = "auto",
    enable_sam2_seg: bool = False,
    export_formats: Optional[list[str]] = None,
    require_gpu: bool = False,
    output_bundle: Optional[str] = None,
) -> dict:
    from models.database import SessionLocal
    from models.db import Task
    from pipeline.gpu_manager import get_hardware_report
    from pipeline.local_trainer import LocalTrainer
    from services.dataset_packer import prepare_full_dataset
    from services.path_utils import get_upload_root, to_portable_artifacts, to_portable_upload_path
    from utils.image_files import list_image_files

    hw = get_hardware_report()
    print(f"[算力检查] device={hw['device']} name={hw.get('name')} mem={hw.get('totalMemoryGB')}GB torch={hw.get('torchVersion')}", flush=True)
    if hw.get("cudaMismatch"):
        raise RuntimeError(f"中止执行：{hw['warning']}")
    if require_gpu and hw["device"] == "cpu":
        raise RuntimeError("中止执行：已指定 --require-gpu，但当前环境无可用 GPU（device=cpu）。")

    upload_root = get_upload_root()
    db = SessionLocal()
    try:
        task = db.query(Task).filter(Task.id == task_id).first()
        if not task:
            raise ValueError(f"找不到任务: {task_id}")

        task_dir = upload_root / task.id
        img_dir = task_dir / "images"
        if not list_image_files(img_dir) and (task_dir / "video_frames").is_dir():
            img_dir = task_dir / "video_frames"
        labeled_images_dir = task_dir / "labeled_images"
        labels_dir = task_dir / "labels"
        aug_images_dir = task_dir / "labeled_images_aug"
        aug_labels_dir = task_dir / "labels_aug"
        dataset_dir = task_dir / "dataset"

        classes = _extract_classes(task, img_dir)
        class_names = [c["class_name"] for c in classes]

        if steps == "auto":
            todo: list[str] = []
            if not list_image_files(labeled_images_dir):
                todo.append("label")
            if task.augment_config and not list_image_files(aug_images_dir):
                todo.append("augment")
            if not (dataset_dir / "data.yaml").is_file():
                todo.append("prepare")
            todo.append("train")
        else:
            todo = [s.strip().lower() for s in steps.split(",") if s.strip()]

        print(f"[任务] {task.name} ({task.id}) -> 执行步骤: {todo}", flush=True)
        summary: dict = {"task_id": task.id, "device": hw["device"], "steps_executed": []}

        # ── 1. 打标 + 可选 VQA 质检 ────────────────────────────────────
        if "label" in todo:
            if not list_image_files(img_dir):
                raise RuntimeError(f"图片目录为空: {img_dir}")
            if not classes:
                raise RuntimeError("任务缺少类别定义（vlm_result 或 classes.txt），无法自动打标")
            from pipeline.stage2_labeler import (
                run_detection,
                run_eagle_vqa_quality_check,
                run_locate_anything_detection,
                run_quality_check,
            )
            from utils.box_filter import DEFAULT_FINAL_NMS_IOU, nms_per_image
            from utils.yolo_io import save_yolo_labels

            raw_dir = task_dir / "raw"
            ws_state = task.workflow_state or {}
            use_existing = bool(ws_state.get("skipLabeling", False))
            print(f"[1/label] 开始打标 (engine={engine}, use_existing={use_existing}, vqa={enable_vqa})...", flush=True)

            if use_existing:
                raw_boxes = run_detection(str(img_dir), classes, str(raw_dir), use_existing_labels=True)
            elif engine == "grounding_dino":
                from pipeline.grounding_dino_detector import run_grounding_dino_detection
                raw_boxes = run_grounding_dino_detection(str(img_dir), classes, str(raw_dir))
            elif engine == "locate_anything":
                raw_boxes = run_locate_anything_detection(str(img_dir), classes, str(raw_dir))
            else:
                raw_boxes = run_detection(str(img_dir), classes, str(raw_dir))

            passed = raw_boxes
            if enable_vqa and not use_existing:
                raw_json = str(raw_dir / "raw_boxes.json")
                if vqa_engine == "eagle_vqa":
                    passed, _ = run_eagle_vqa_quality_check(raw_json)
                else:
                    passed, _ = run_quality_check(raw_json)

            if not use_existing:
                passed, removed = nms_per_image(passed, DEFAULT_FINAL_NMS_IOU)
                print(f"[1/label] NMS 去重移除 {removed} 个重复框", flush=True)

            if enable_sam2_seg and not use_existing:
                from pipeline.sam2_refiner import save_yolo_seg_dataset

                print("[1/label] 启动 SAM 2.1 生成像素级多边形掩码（YOLO-Seg）...", flush=True)
                sam2_res = save_yolo_seg_dataset(passed, str(labels_dir), str(labeled_images_dir))
                summary["sam2"] = sam2_res
            else:
                save_yolo_labels(passed, str(labels_dir), str(labeled_images_dir))
            labeled_cnt = len(list_image_files(labeled_images_dir))
            task.labeled_image_count = labeled_cnt
            task.current_stage = "labeling"
            db.commit()
            summary["steps_executed"].append("label")
            summary["labeled_images"] = labeled_cnt
            print(f"[1/label] 完成，有效标注图片 {labeled_cnt} 张", flush=True)

        # ── 2. 数据增强 ────────────────────────────────────────────────
        if "augment" in todo:
            from pipeline.stage25_augmentor import augment_dataset

            aug_cfg = dict(task.augment_config or {})
            src_cnt = len(list_image_files(labeled_images_dir))
            target_count = int(aug_cfg.get("targetCount") or aug_cfg.get("target_count") or max(src_cnt * 3, 50))
            strength = str(aug_cfg.get("strength") or "medium")
            print(f"[2/augment] 开始增强 ({src_cnt} -> {target_count}, strength={strength})...", flush=True)
            aug_res = augment_dataset(
                src_image_dir=str(labeled_images_dir),
                src_label_dir=str(labels_dir),
                output_image_dir=str(aug_images_dir),
                output_label_dir=str(aug_labels_dir),
                target_count=target_count,
                strength=strength,
                enabled=aug_cfg.get("enabled"),
            )
            task.current_stage = "augment"
            db.commit()
            summary["steps_executed"].append("augment")
            summary["augment"] = aug_res
            print(f"[2/augment] 完成: {aug_res}", flush=True)

        # ── 3. 划分数据集与生成 data.yaml ──────────────────────────────
        if "prepare" in todo:
            use_aug = list_image_files(aug_images_dir)
            src_imgs = aug_images_dir if use_aug else labeled_images_dir
            src_lbls = aug_labels_dir if use_aug else labels_dir
            if not class_names:
                class_names = ["object"]
            print(f"[3/prepare] 划分数据集 ({src_imgs})...", flush=True)
            prep = prepare_full_dataset(
                labeled_images_dir=str(src_imgs),
                labels_dir=str(src_lbls),
                output_root=str(dataset_dir),
                class_names=class_names,
            )
            task.dataset_dir = to_portable_upload_path(prep["dataset_root"], upload_root)
            task.label_dir = to_portable_upload_path(Path(prep["dataset_root"]) / "labels", upload_root)
            task.total_image_count = sum(prep["split_stats"].values())
            task.train_split_count = prep["split_stats"].get("train", 0)
            task.val_split_count = prep["split_stats"].get("val", 0)
            task.test_split_count = prep["split_stats"].get("test", 0)
            task.split_stats = prep["split_stats"]
            task.quality_report = prep["quality_report"]
            task.current_stage = "train_config"
            db.commit()
            summary["steps_executed"].append("prepare")
            summary["split_stats"] = prep["split_stats"]
            print(f"[3/prepare] 完成: {prep['split_stats']}", flush=True)

        # ── 4. 正式训练 ────────────────────────────────────────────────
        if "train" in todo:
            if not (dataset_dir / "data.yaml").is_file():
                raise RuntimeError(f"缺少数据集配置文件: {dataset_dir / 'data.yaml'}，请先执行 prepare 步骤")
            rec = hw.get("recommendedTrainConfig") or {}
            saved_cfg = dict(task.train_config or {})
            saved_cfg.pop("device", None)  # 永不继承旧机 CPU 设置

            train_cfg = {
                "model": model or saved_cfg.get("model") or rec.get("model", "yolo11s.pt"),
                "epochs": int(epochs if epochs is not None else (saved_cfg.get("epochs") or rec.get("epochs", 50))),
                "imgsz": int(imgsz if imgsz is not None else (saved_cfg.get("imgsz") or rec.get("imgsz", 640))),
                "batch": int(batch) if batch is not None else (saved_cfg.get("batch") or rec.get("batch")),
                "lr0": float(saved_cfg.get("lr0", 0.01)),
                "patience": int(saved_cfg.get("patience", 20)),
                "export_formats": export_formats if export_formats is not None else (
                    saved_cfg.get("export_formats") or saved_cfg.get("exportFormats") or []
                ),
            }
            print(f"[4/train] 启动本地训练 (device={hw['device']}): {train_cfg}", flush=True)
            task.train_config = train_cfg
            task.training_state = "running"
            task.training_started_at = datetime.now(timezone.utc)
            task.status = "training_local"
            db.commit()

            def _on_progress(st: dict):
                print(
                    f"  [epoch {st.get('current_epoch')}/{st.get('total_epochs')}] mAP50={st.get('current_map', 0):.4f}",
                    flush=True,
                )

            artifacts = LocalTrainer().train(
                dataset_dir=str(dataset_dir),
                train_config=train_cfg,
                progress_callback=_on_progress,
            )
            best_map = artifacts.get("best_map")
            task.artifact_paths = to_portable_artifacts(artifacts, upload_root)
            task.best_map50 = float(best_map) if best_map is not None else None
            task.training_state = "done"
            task.training_finished_at = datetime.now(timezone.utc)
            task.training_progress = {
                "current_epoch": train_cfg["epochs"],
                "total_epochs": train_cfg["epochs"],
                "current_map": float(best_map or 0.0),
                "done": True,
            }
            task.status = "done"
            task.current_stage = "delivery"
            completed = list(task.completed_stages or [])
            for st_name in ("labeling", "augment", "train_config", "training", "delivery"):
                if st_name not in completed:
                    completed.append(st_name)
            task.completed_stages = completed
            db.commit()
            summary["steps_executed"].append("train")
            summary["artifacts"] = artifacts
            summary["best_map50"] = best_map
            print(f"[4/train] 完成！best_map50={best_map} artifacts={list(artifacts.keys())}", flush=True)

        # ── 5. 可选：导出带权重的迁移包供拷回本地 ──────────────────────
        if output_bundle:
            from services.task_bundle import export_task_bundle

            bundle_res = export_task_bundle(db, task, Path(output_bundle), upload_root, include_weights=True)
            summary["bundle"] = bundle_res
            print(f"[5/bundle] 已导出结果包: {bundle_res['bundle_path']} ({bundle_res['size_bytes']/1e6:.1f} MB)", flush=True)

        return summary
    finally:
        db.close()
