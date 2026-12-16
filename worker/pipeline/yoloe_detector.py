"""YOLOE / YOLOE-26 开放词 + 视觉参考框（Visual Prompt）检测与分割引擎。

基于 Ultralytics 原生 YOLOE（需 ultralytics>=8.3.100，当前 8.4+ 已内置）：
1. 文本提示模式（Text Prompt）：`yoloe-26s-seg.pt` / `yoloe-11s-seg.pt`，端到端无 NMS，速度与小目标召回优于 2024 YOLO-World。
2. 视觉提示模式（Visual Prompt, SAVPE）：用户只需在 1~2 张样图上框选工业非标部件（如三角木、加油枪、仓口），
   YOLOE 直接按视觉特征在全量数据集中检索同类目标，彻底突破 CLIP 词表盲区。
3. 原生实例分割：模型自带分割头，顺手保留 `polygon_xyn` 供 YOLO-Seg 导出复用。
"""
from __future__ import annotations

import gc
import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from pipeline.gpu_manager import CancelError, check_cancel_and_yield, get_device, gpu_stage
from utils.image_files import list_image_files
from utils.model_store import resolve_ultralytics_weight, sync_ultralytics_weight_to_store

logger = logging.getLogger(__name__)

DEFAULT_YOLOE_WEIGHT = os.getenv("CV_AUTO_TRAINER_YOLOE_MODEL", "yoloe-26s-seg.pt").strip() or "yoloe-26s-seg.pt"
FALLBACK_YOLOE_WEIGHTS = ("yoloe-26s-seg.pt", "yoloe-11s-seg.pt", "yoloe-v8s-seg.pt")


def is_yoloe_supported() -> bool:
    """检查当前 ultralytics 版本是否原生支持 YOLOE。"""
    try:
        import ultralytics
        return hasattr(ultralytics, "YOLOE")
    except Exception:
        return False


def resolve_yoloe_weight(weight_name: Optional[str] = None) -> str:
    """优先查找本地已缓存的 YOLOE 权重，未命中则返回默认权重名交由 Ultralytics 下载。"""
    candidates = [weight_name] if weight_name else list(FALLBACK_YOLOE_WEIGHTS)
    if DEFAULT_YOLOE_WEIGHT not in candidates:
        candidates.insert(0, DEFAULT_YOLOE_WEIGHT)
    for name in candidates:
        if not name:
            continue
        resolved = resolve_ultralytics_weight(name)
        if Path(resolved).is_file():
            return resolved
    return weight_name or DEFAULT_YOLOE_WEIGHT


def is_yoloe_weight_cached(weight_name: Optional[str] = None) -> bool:
    resolved = resolve_yoloe_weight(weight_name)
    return Path(resolved).is_file()


def _expand_prompt_entries(classes: list[dict]) -> list[dict]:
    """将每个类别的 prompt 与 prompt_aliases 展开，同时保留原始 class_idx。"""
    expanded: list[dict] = []
    seen: set[str] = set()
    for idx, cls in enumerate(classes or []):
        primary = str(cls.get("prompt") or cls.get("class_name") or "").strip()
        aliases = cls.get("prompt_aliases") or []
        candidates = [primary] + [str(a).strip() for a in aliases if str(a).strip()]
        if not any(candidates):
            candidates = [f"object_{idx}"]
        for p in candidates:
            key = p.lower()
            if not p or key in seen:
                continue
            seen.add(key)
            expanded.append({
                "prompt": p,
                "_source_class_idx": idx,
                "class_name": cls.get("class_name") or f"class_{idx}",
            })
    return expanded


def _extract_result_boxes(
    result,
    idx_to_class: dict[int, tuple[int, str, str]],
    engine_tag: str,
) -> list[dict]:
    boxes: list[dict] = []
    if result is None or getattr(result, "boxes", None) is None:
        return boxes
    masks_xyn = None
    if getattr(result, "masks", None) is not None and getattr(result.masks, "xyn", None) is not None:
        masks_xyn = result.masks.xyn

    for bi, box in enumerate(result.boxes):
        pred_cls = int(box.cls[0])
        if pred_cls not in idx_to_class:
            continue
        src_idx, cname, prompt = idx_to_class[pred_cls]
        item = {
            "class_idx": src_idx,
            "class_name": cname,
            "prompt": prompt,
            "bbox_xywhn": box.xywhn[0].tolist(),
            "conf": float(box.conf[0]),
            "_engine": engine_tag,
        }
        if masks_xyn is not None and bi < len(masks_xyn):
            poly = masks_xyn[bi]
            if poly is not None and len(poly) >= 3:
                item["polygon_xyn"] = [[round(float(pt[0]), 5), round(float(pt[1]), 5)] for pt in poly]
        boxes.append(item)
    return boxes


def _ensure_mobileclip_synced() -> None:
    """若 models/ultralytics/mobileclip_blt.ts 已离线缓存，同步到当前工作目录供 Ultralytics 直接加载，免连 GitHub。"""
    import shutil
    from utils.model_store import get_ultralytics_dir

    fname = "mobileclip_blt.ts"
    store_file = get_ultralytics_dir() / fname
    cwd_file = Path.cwd() / fname
    if store_file.is_file() and store_file.stat().st_size > 0:
        if not cwd_file.is_file() or cwd_file.stat().st_size != store_file.stat().st_size:
            try:
                shutil.copy2(store_file, cwd_file)
            except OSError:
                pass


def _sync_mobileclip_to_store() -> None:
    """下载完成后将 mobileclip_blt.ts 同步回 models/ultralytics/ 便于离线迁移。"""
    sync_ultralytics_weight_to_store("mobileclip_blt.ts")


def _set_yoloe_text_classes(model, prompt_texts: list[str]) -> None:
    """兼容 ultralytics YOLOE 不同小版本的 set_classes 调用方式，并处理 mobileclip_blt.ts 离线缓存。"""
    _ensure_mobileclip_synced()
    if hasattr(model, "get_text_pe"):
        pe = model.get_text_pe(prompt_texts)
        _sync_mobileclip_to_store()
        model.set_classes(prompt_texts, pe)
    else:
        model.set_classes(prompt_texts)


def _normalize_visual_prompts(
    visual_prompts: Optional[list[dict]],
    classes: list[dict],
    image_paths: list[Path],
) -> dict[str, list[dict]]:
    """
    将前端传来的视觉参考框整理为 {refer_image_path: [{class_idx, class_name, bbox_xyxy_px}]}。
    支持输入格式：
      - image_path / image_name（若未指定则默认匹配第一张样图）
      - class_name 或 class_idx
      - bbox_xywhn: [cx, cy, w, h]（0~1）或 bbox_xyxy_norm: [x1, y1, x2, y2]（0~1）或 x,y,width,height（0~100 百分比）
    """
    if not visual_prompts:
        return {}

    from PIL import Image

    cname_to_idx = {str(c.get("class_name") or "").strip(): i for i, c in enumerate(classes or [])}
    name_to_path = {p.name: str(p) for p in image_paths}
    default_img = str(image_paths[0]) if image_paths else ""

    grouped: dict[str, list[dict]] = {}
    size_cache: dict[str, tuple[int, int]] = {}

    for vp in visual_prompts:
        if not isinstance(vp, dict):
            continue
        ref_path = str(vp.get("image_path") or "").strip()
        if not ref_path or not Path(ref_path).is_file():
            img_name = str(vp.get("image_name") or "").strip()
            ref_path = name_to_path.get(img_name, default_img)
        if not ref_path or not Path(ref_path).is_file():
            continue

        if ref_path not in size_cache:
            try:
                with Image.open(ref_path) as im:
                    size_cache[ref_path] = im.size
            except Exception:
                continue
        W, H = size_cache[ref_path]

        cls_idx = vp.get("class_idx")
        cname = str(vp.get("class_name") or "").strip()
        if cls_idx is None:
            if cname in cname_to_idx:
                cls_idx = cname_to_idx[cname]
            else:
                continue
        cls_idx = int(cls_idx)
        if not (0 <= cls_idx < len(classes)):
            continue
        cname = classes[cls_idx].get("class_name") or cname

        bbox_px = None
        if isinstance(vp.get("bbox_xyxy_px"), (list, tuple)) and len(vp["bbox_xyxy_px"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in vp["bbox_xyxy_px"]]
            bbox_px = [x1, y1, x2, y2]
        elif isinstance(vp.get("bbox_xyxy_norm"), (list, tuple)) and len(vp["bbox_xyxy_norm"]) == 4:
            x1, y1, x2, y2 = [float(v) for v in vp["bbox_xyxy_norm"]]
            bbox_px = [x1 * W, y1 * H, x2 * W, y2 * H]
        elif isinstance(vp.get("bbox_xywhn"), (list, tuple)) and len(vp["bbox_xywhn"]) == 4:
            cx, cy, bw, bh = [float(v) for v in vp["bbox_xywhn"]]
            bbox_px = [(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H]
        elif all(k in vp for k in ("x", "y", "width", "height")):
            x = float(vp["x"]) / 100.0 * W
            y = float(vp["y"]) / 100.0 * H
            bw = float(vp["width"]) / 100.0 * W
            bh = float(vp["height"]) / 100.0 * H
            bbox_px = [x, y, x + bw, y + bh]

        if not bbox_px:
            continue
        x1, y1, x2, y2 = bbox_px
        x1, x2 = max(0.0, min(x1, x2)), min(float(W), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(H), max(y1, y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue

        grouped.setdefault(ref_path, []).append({
            "class_idx": cls_idx,
            "class_name": cname,
            "bbox_xyxy_px": [x1, y1, x2, y2],
        })

    return grouped


def run_yoloe_detection(
    image_dir: str,
    classes: list[dict],
    output_raw_dir: str,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    batch_size: int = 4,
    imgsz: int = 1280,
    weight_name: Optional[str] = None,
    visual_prompts: Optional[list[dict]] = None,
    progress_callback: Optional[Callable] = None,
) -> dict:
    """
    使用 YOLOE-26 / YOLOE-11 运行开放词或视觉参考框检测。
    若提供了 `visual_prompts`：
      - 有视觉参考框的类别走 SAVPE 视觉提示（按样例长相搜同类，专治三角木/加油枪等工业冷门部件）；
      - 其余未画框的类别自动补跑文本提示，结果合并去重。
    """
    if not is_yoloe_supported():
        raise RuntimeError("当前 ultralytics 版本不支持 YOLOE，请升级至 ultralytics>=8.3.100")

    image_paths = list_image_files(image_dir)
    if not image_paths:
        raise ValueError(f"图片目录为空或未找到支持格式图片: {image_dir}")

    import numpy as np
    import torch
    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPDetectPredictor, YOLOEVPSegPredictor
    from utils.box_filter import nms

    resolved_weight = resolve_yoloe_weight(weight_name)
    vp_grouped = _normalize_visual_prompts(visual_prompts, classes, image_paths)
    vp_class_indices = {item["class_idx"] for items in vp_grouped.values() for item in items}
    text_only_classes = [
        (idx, cls) for idx, cls in enumerate(classes) if idx not in vp_class_indices
    ]

    results_map: dict[str, list[dict]] = {str(p): [] for p in image_paths}
    effective_imgsz = max(640, int(imgsz or 1280))

    model = None
    try:
        with gpu_stage("yoloe_detection", required_gb=3.0):
            device = get_device()
            # CPU 模式下自动将推理分辨率上限收紧至 640，避免 1280 导致 4 倍耗时与超时
            if device == "cpu":
                effective_imgsz = min(effective_imgsz, 640)
            logger.info("[YOLOE] Loading %s on %s (imgsz=%d, vp_classes=%s, text_classes=%s)",
                        resolved_weight, device, effective_imgsz, sorted(vp_class_indices), [i for i, _ in text_only_classes])
            model = YOLOE(resolved_weight)
            sync_ultralytics_weight_to_store(resolved_weight)
            if device in ("cuda", "mps"):
                model.to(device)

            if progress_callback:
                progress_callback(0, len(image_paths), "detection")

            # ── 分支 A：视觉参考框提示（SAVPE Visual Prompt） ──
            if vp_grouped:
                is_seg_model = "-seg" in Path(resolved_weight).name.lower()
                vp_predictor = YOLOEVPSegPredictor if is_seg_model else YOLOEVPDetectPredictor
                for ref_img_path, ref_items in vp_grouped.items():
                    # 为本张参考图构建连续局部类别编号 0..K-1
                    unique_src_indices = sorted({it["class_idx"] for it in ref_items})
                    src_to_local = {s: li for li, s in enumerate(unique_src_indices)}
                    local_to_meta = {
                        li: (
                            s,
                            classes[s].get("class_name") or f"class_{s}",
                            f"visual_prompt:{classes[s].get('display_name_zh') or classes[s].get('class_name')}",
                        )
                        for s, li in src_to_local.items()
                    }
                    vp_dict = {
                        "bboxes": np.array([it["bbox_xyxy_px"] for it in ref_items], dtype=np.float32),
                        "cls": np.array([src_to_local[it["class_idx"]] for it in ref_items], dtype=np.int64),
                    }

                    for idx_img, img_path in enumerate(image_paths):
                        check_cancel_and_yield()
                        preds = model.predict(
                            source=str(img_path),
                            refer_image=ref_img_path,
                            visual_prompts=vp_dict,
                            predictor=vp_predictor,
                            conf=conf_threshold,
                            iou=iou_threshold,
                            imgsz=effective_imgsz,
                            device=device,
                            verbose=False,
                        )
                        if preds:
                            extracted = _extract_result_boxes(preds[0], local_to_meta, "yoloe_vp")
                            results_map[str(img_path)].extend(extracted)
                        if progress_callback and not text_only_classes:
                            progress_callback(idx_img + 1, len(image_paths), "detection")

            # ── 分支 B：文本提示（Text Prompt，覆盖全部或剩余未画框类别） ──
            if text_only_classes:
                subset_classes = [cls for _, cls in text_only_classes]
                sub_to_orig = {sub_i: orig_i for sub_i, (orig_i, _) in enumerate(text_only_classes)}
                expanded = _expand_prompt_entries(subset_classes)
                prompt_texts = [e["prompt"] for e in expanded]
                idx_to_class = {
                    pi: (
                        sub_to_orig[e["_source_class_idx"]],
                        e["class_name"],
                        e["prompt"],
                    )
                    for pi, e in enumerate(expanded)
                }

                # 若前面跑过 Visual Prompt，重建干净文本推理实例避免状态串扰
                if vp_grouped:
                    del model
                    model = YOLOE(resolved_weight)
                    if device in ("cuda", "mps"):
                        model.to(device)

                _set_yoloe_text_classes(model, prompt_texts)

                effective_batch = 1 if device in ("mps", "cpu") else max(1, batch_size)
                for i in range(0, len(image_paths), effective_batch):
                    check_cancel_and_yield()
                    batch = [str(p) for p in image_paths[i : i + effective_batch]]
                    preds = model.predict(
                        batch,
                        conf=conf_threshold,
                        iou=iou_threshold,
                        imgsz=effective_imgsz,
                        device=device,
                        verbose=False,
                    )
                    for img_p, pred in zip(batch, preds):
                        extracted = _extract_result_boxes(pred, idx_to_class, "yoloe")
                        results_map[img_p].extend(extracted)
                    if progress_callback:
                        progress_callback(min(i + effective_batch, len(image_paths)), len(image_paths), "detection")

            # 同类 NMS 去重
            for k, b_list in list(results_map.items()):
                if len(b_list) > 1:
                    results_map[k] = nms(b_list, iou_threshold=iou_threshold, class_aware=True)

    except CancelError:
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    os.makedirs(output_raw_dir, exist_ok=True)
    with open(f"{output_raw_dir}/raw_boxes.json", "w", encoding="utf-8") as f:
        json.dump(results_map, f, ensure_ascii=False)
    return results_map
