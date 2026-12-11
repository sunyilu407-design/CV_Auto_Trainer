import numpy as np
import pytest

pytest.importorskip("cv2")

from pipeline.sam2_refiner import Sam2Refiner  # noqa: E402
from utils.seg_io import (  # noqa: E402
    load_yolo_seg_label, mask_to_polygon, polygon_to_bbox_xywhn, polygon_to_mask, save_yolo_seg_label,
)


def _rect_mask():
    m = np.zeros((60, 100), dtype=np.uint8)
    m[10:40, 20:70] = 1
    return m


def test_mask_polygon_roundtrip_iou():
    mask = _rect_mask()
    poly = mask_to_polygon(mask)
    assert len(poly) >= 4
    back = polygon_to_mask(poly, 100, 60)
    inter = np.logical_and(mask, back).sum()
    union = np.logical_or(mask, back).sum()
    assert inter / union > 0.9


def test_empty_mask_gives_no_polygon():
    assert mask_to_polygon(np.zeros((10, 10), dtype=np.uint8)) == []


def test_bbox_from_polygon():
    box = polygon_to_bbox_xywhn([(20, 10), (70, 10), (70, 40), (20, 40)], 100, 60)
    assert box == pytest.approx([0.45, 25 / 60, 0.5, 0.5])


def test_yolo_seg_roundtrip(tmp_path):
    poly = [(10.0, 10.0), (50.0, 10.0), (30.0, 40.0)]
    p = tmp_path / "a.txt"
    save_yolo_seg_label(str(p), [{"class_idx": 2, "polygon": poly}, {"class_idx": 0, "polygon": poly[:2]}], 100, 50)
    items = load_yolo_seg_label(str(p), 100, 50)
    assert len(items) == 1 and items[0]["class_idx"] == 2
    assert items[0]["polygon"] == pytest.approx(poly, abs=1e-3)


def test_refiner_uses_predictor_and_falls_back_to_rect():
    calls = {}

    def fake(path, bboxes):
        calls["bboxes"] = bboxes
        return [[(1.0, 1.0), (5.0, 1.0), (3.0, 4.0)], []]

    r = Sam2Refiner(predictor=fake)
    boxes = [{"class_idx": 0, "bbox_xywhn": [0.5, 0.5, 0.2, 0.2]}, {"class_idx": 1, "bbox_xywhn": [0.5, 0.5, 0.2, 0.2]}]
    items = r.refine("x.jpg", boxes, 100, 100)
    assert calls["bboxes"][0] == pytest.approx([40, 40, 60, 60])
    assert items[0]["polygon"][0] == (1.0, 1.0)
    assert items[1]["polygon"] == [(40.0, 40.0), (60.0, 40.0), (60.0, 60.0), (40.0, 60.0)]


def test_refiner_no_boxes_does_not_load_model():
    r = Sam2Refiner(weights="missing.pt")
    assert r.refine("x.jpg", [], 10, 10) == []


def test_save_yolo_seg_dataset_writes_polygons_and_copies_image(tmp_path):
    from PIL import Image
    from pipeline.sam2_refiner import save_yolo_seg_dataset

    img = tmp_path / "a.jpg"
    Image.new("RGB", (100, 100)).save(img)

    def fake(_p, bboxes):
        return [[(10.0, 10.0), (50.0, 10.0), (50.0, 50.0), (10.0, 50.0)] for _ in bboxes]

    stats = save_yolo_seg_dataset(
        {str(img): [{"class_idx": 1, "bbox_xywhn": [0.3, 0.3, 0.4, 0.4]}]},
        str(tmp_path / "labels"),
        str(tmp_path / "images"),
        predictor=fake,
    )
    assert stats == {"refined_images": 1, "refined_polygons": 1}
    assert (tmp_path / "images" / "a.jpg").is_file()
    items = load_yolo_seg_label(str(tmp_path / "labels" / "a.txt"), 100, 100)
    assert len(items) == 1 and items[0]["class_idx"] == 1 and len(items[0]["polygon"]) == 4


def test_augmentor_preserves_yolo_seg_polygons(tmp_path):
    from PIL import Image
    from pipeline.stage25_augmentor import augment_dataset

    src_i, src_l = tmp_path / "si", tmp_path / "sl"
    src_i.mkdir(); src_l.mkdir()
    Image.new("RGB", (80, 80), (120, 130, 140)).save(src_i / "x.jpg")
    (src_l / "x.txt").write_text("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4\n", encoding="utf-8")

    res = augment_dataset(str(src_i), str(src_l), str(tmp_path / "oi"), str(tmp_path / "ol"), target_count=4)
    assert res["format"] == "yolo_seg" and res["total"] == 4
    lbls = list((tmp_path / "ol").glob("*.txt"))
    assert len(lbls) == 4
    # 每张增强图的标注都保持合法多边形格式（>= 7 列）
    for f in lbls:
        parts = f.read_text(encoding="utf-8").strip().split()
        assert len(parts) == 9 and parts[0] == "0"
