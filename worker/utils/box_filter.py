"""检测框过滤与 NMS 去重（纯 Python，无 GPU/torch 依赖）。

框格式与 yolo_io.save_yolo_labels 一致：
    {"class_idx": int, "bbox_xywhn": [cx, cy, w, h], 可选 "confidence"/"score"/"conf"}
"""
from __future__ import annotations

from typing import Iterable


def _score(box: dict) -> float:
    for key in ("confidence", "score", "conf"):
        if key in box and box[key] is not None:
            return float(box[key])
    return 1.0


def iou_xywhn(a: Iterable[float], b: Iterable[float]) -> float:
    """两个归一化 xywh（中心点格式）框的 IoU。"""
    acx, acy, aw, ah = a
    bcx, bcy, bw, bh = b
    ax1, ay1, ax2, ay2 = acx - aw / 2, acy - ah / 2, acx + aw / 2, acy + ah / 2
    bx1, by1, bx2, by2 = bcx - bw / 2, bcy - bh / 2, bcx + bw / 2, bcy + bh / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def filter_boxes(
    boxes: list[dict],
    min_confidence: float = 0.0,
    min_area: float = 0.0,
    max_area: float = 1.0,
) -> list[dict]:
    """按置信度与归一化面积过滤，保持原有顺序。"""
    kept = []
    for box in boxes:
        _, _, w, h = box["bbox_xywhn"]
        area = w * h
        if _score(box) < min_confidence:
            continue
        if area < min_area or area > max_area:
            continue
        kept.append(box)
    return kept


def nms(boxes: list[dict], iou_threshold: float = 0.5, class_aware: bool = True) -> list[dict]:
    """按置信度降序的贪心 NMS。class_aware=True 时只在同类框之间去重。"""
    ordered = sorted(boxes, key=_score, reverse=True)
    kept: list[dict] = []
    for box in ordered:
        duplicate = False
        for k in kept:
            if class_aware and k["class_idx"] != box["class_idx"]:
                continue
            if iou_xywhn(k["bbox_xywhn"], box["bbox_xywhn"]) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


DEFAULT_FINAL_NMS_IOU = 0.6


def nms_per_image(
    boxes_map: dict[str, list[dict]],
    iou_threshold: float = DEFAULT_FINAL_NMS_IOU,
    class_aware: bool = True,
) -> tuple[dict[str, list[dict]], int]:
    """对 {图片路径: 框列表} 逐图做 NMS，返回 (新映射, 被移除的框数)。

    iou_threshold 为 None 或 <= 0（或 >= 1）时视为关闭，原样返回。
    不修改输入；保留的框对象与输入是同一对象（附加字段如 qa_score 不丢失）。
    """
    if iou_threshold is None or iou_threshold <= 0 or iou_threshold >= 1:
        return boxes_map, 0
    out: dict[str, list[dict]] = {}
    removed = 0
    for path, boxes in boxes_map.items():
        kept = nms(boxes, iou_threshold, class_aware) if len(boxes) > 1 else list(boxes)
        removed += len(boxes) - len(kept)
        out[path] = kept
    return out, removed
