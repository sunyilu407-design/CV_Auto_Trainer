"""实例分割标注工具：mask ↔ 多边形、YOLO-Seg 标注读写。

YOLO-Seg 行格式：`class x1 y1 x2 y2 ... xn yn`（坐标归一化到 0~1）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

Polygon = list[tuple[float, float]]  # 像素坐标


def mask_to_polygon(mask: np.ndarray, min_area: float = 4.0, epsilon_ratio: float = 0.005) -> Polygon:
    """二值 mask → 最大外轮廓多边形（像素坐标）。无有效轮廓返回空列表。"""
    import cv2

    m = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    eps = epsilon_ratio * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, eps, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = largest.reshape(-1, 2)
    return [(float(x), float(y)) for x, y in approx]


def polygon_to_mask(polygon: Polygon, width: int, height: int) -> np.ndarray:
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    if len(polygon) >= 3:
        pts = np.array([[round(x), round(y)] for x, y in polygon], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


def polygon_to_bbox_xywhn(polygon: Polygon, width: int, height: int) -> list[float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return [(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]


def save_yolo_seg_label(label_path: str, items: list[dict], width: int, height: int) -> None:
    """items: [{"class_idx": int, "polygon": [(x, y), ...]}]（像素坐标）。少于 3 点的多边形被跳过。"""
    Path(label_path).parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w", encoding="utf-8") as f:
        for it in items:
            poly = it["polygon"]
            if len(poly) < 3:
                continue
            coords = " ".join(
                f"{min(max(x / width, 0.0), 1.0):.6f} {min(max(y / height, 0.0), 1.0):.6f}" for x, y in poly
            )
            f.write(f"{it['class_idx']} {coords}\n")


def load_yolo_seg_label(label_path: str, width: int, height: int) -> list[dict]:
    """读取 YOLO-Seg 标注，返回像素坐标多边形。"""
    items: list[dict] = []
    p = Path(label_path)
    if not p.exists():
        return items
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or (len(parts) - 1) % 2:
            continue
        nums = list(map(float, parts[1:]))
        poly = [(nums[i] * width, nums[i + 1] * height) for i in range(0, len(nums), 2)]
        items.append({"class_idx": int(parts[0]), "polygon": poly})
    return items
