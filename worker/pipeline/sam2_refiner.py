"""SAM2 mask 细化器：把检测框细化为多边形，用于生成 YOLO-Seg 标注。

遵循项目的显存规则：必须在 gpu_stage 中使用，细化结束后释放模型。
模型通过 predictor 注入，便于测试；默认使用 ultralytics 的 SAM（权重如 sam2.1_b.pt）。
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable, Optional

from utils.seg_io import Polygon, save_yolo_seg_label

# predictor(image_path, bboxes_xyxy_px) -> list[Polygon]，与 bboxes 一一对应（失败的框返回空多边形）
Predictor = Callable[[str, list[list[float]]], list[Polygon]]


def _ultralytics_predictor(weights: str) -> Predictor:
    try:
        from ultralytics import SAM
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("未安装 ultralytics，无法使用 SAM2 细化") from e
    from utils.model_store import resolve_ultralytics_weight

    try:
        model = SAM(resolve_ultralytics_weight(weights))
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"加载 SAM2 权重失败：{weights}（{e}）") from e

    def predict(image_path: str, bboxes: list[list[float]]) -> list[Polygon]:
        if not bboxes:
            return []
        result = model(image_path, bboxes=bboxes, verbose=False)[0]
        polys = result.masks.xy if result.masks is not None else []
        out: list[Polygon] = [[(float(x), float(y)) for x, y in p] for p in polys]
        return (out + [[] for _ in bboxes])[: len(bboxes)]

    return predict


class Sam2Refiner:
    def __init__(self, weights: str = "sam2.1_b.pt", predictor: Optional[Predictor] = None):
        self._weights = weights
        self._predictor = predictor

    def _get_predictor(self) -> Predictor:
        if self._predictor is None:
            self._predictor = _ultralytics_predictor(self._weights)
        return self._predictor

    def release(self) -> None:
        """释放模型引用；调用方随后由 gpu_stage 清理显存。"""
        self._predictor = None

    def refine(self, image_path: str, boxes: list[dict], width: int, height: int) -> list[dict]:
        """
        boxes: [{"class_idx", "bbox_xywhn": [cx, cy, w, h]}]
        返回 [{"class_idx", "polygon"}]；SAM 未能分割出多边形时回退为矩形框多边形。
        """
        bboxes = []
        for b in boxes:
            cx, cy, w, h = b["bbox_xywhn"]
            bboxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
        polys = self._get_predictor()(image_path, bboxes) if bboxes else []
        items = []
        for b, box, poly in zip(boxes, bboxes, polys):
            if len(poly) < 3:
                x1, y1, x2, y2 = box
                poly = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            items.append({"class_idx": b["class_idx"], "polygon": poly})
        return items


def save_yolo_seg_dataset(
    passed_boxes: dict[str, list[dict]],
    output_label_dir: str,
    output_image_dir: str,
    weights: str = "sam2.1_b.pt",
    predictor: Optional[Predictor] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """
    在 gpu_stage 显存安全上下文内，使用 SAM 2.1 将每张图通过质检的矩形框细化为
    YOLO-Seg 多边形标注（.txt）并拷贝图片到输出目录。
    """
    from PIL import Image
    from pipeline.gpu_manager import check_cancel_and_yield, gpu_stage

    os.makedirs(output_label_dir, exist_ok=True)
    os.makedirs(output_image_dir, exist_ok=True)

    non_empty = [(img_path, boxes) for img_path, boxes in passed_boxes.items() if boxes]
    total = len(non_empty)
    refiner = Sam2Refiner(weights=weights, predictor=predictor)
    refined_images = 0
    refined_polygons = 0

    try:
        with gpu_stage("sam2_refine", required_gb=3.0):
            for idx, (img_path, boxes) in enumerate(non_empty, start=1):
                check_cancel_and_yield()
                p = Path(img_path)
                if not p.is_file():
                    continue
                with Image.open(p) as im:
                    w, h = im.size
                items = refiner.refine(str(p), boxes, w, h)
                if not items:
                    continue
                save_yolo_seg_label(str(Path(output_label_dir) / f"{p.stem}.txt"), items, w, h)
                shutil.copy(p, Path(output_image_dir) / p.name)
                refined_images += 1
                refined_polygons += len(items)
                if progress_callback:
                    progress_callback(idx, total, "sam2_refine")
    finally:
        refiner.release()

    return {"refined_images": refined_images, "refined_polygons": refined_polygons}
