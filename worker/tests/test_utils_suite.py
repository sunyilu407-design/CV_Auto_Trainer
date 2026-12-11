import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from utils.box_filter import filter_boxes, iou_xywhn, nms
from utils.dataset_formats import coco_to_yolo, voc_to_yolo, yolo_to_coco, yolo_to_voc
from utils.dataset_splitter import split_dataset
from utils.frame_dedup import dedup_frames, global_ssim
from utils.yolo_io import load_yolo_labels, save_yolo_labels

SNAPSHOT = Path(__file__).parent / "snapshots" / "box_pipeline.json"


def _box(c, cx, cy, w, h, conf=0.9):
    return {"class_idx": c, "bbox_xywhn": [cx, cy, w, h], "confidence": conf}


# ── box_filter ─────────────────────────────────────────────────────────

def test_iou_identical_and_disjoint():
    assert iou_xywhn([0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.2, 0.2]) == pytest.approx(1.0)
    assert iou_xywhn([0.1, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]) == 0.0


def test_nms_class_aware():
    boxes = [_box(0, 0.5, 0.5, 0.2, 0.2, 0.9), _box(0, 0.51, 0.5, 0.2, 0.2, 0.8), _box(1, 0.5, 0.5, 0.2, 0.2, 0.7)]
    kept = nms(boxes, 0.5)
    assert len(kept) == 2 and kept[0]["confidence"] == 0.9
    assert len(nms(boxes, 0.5, class_aware=False)) == 1


def test_filter_boxes():
    boxes = [_box(0, 0.5, 0.5, 0.2, 0.2, 0.2), _box(0, 0.5, 0.5, 0.001, 0.001, 0.9), _box(0, 0.5, 0.5, 0.3, 0.3, 0.9)]
    kept = filter_boxes(boxes, min_confidence=0.3, min_area=0.01)
    assert kept == [boxes[2]]


def test_regression_snapshot():
    """过滤+NMS 输出必须与基线一致，用于发现框位置漂移。"""
    boxes = [
        _box(0, 0.30, 0.30, 0.20, 0.20, 0.95), _box(0, 0.31, 0.30, 0.20, 0.20, 0.60),
        _box(1, 0.70, 0.70, 0.30, 0.30, 0.80), _box(1, 0.70, 0.71, 0.30, 0.30, 0.85),
        _box(2, 0.50, 0.50, 0.005, 0.005, 0.99), _box(2, 0.50, 0.50, 0.10, 0.10, 0.10),
    ]
    result = nms(filter_boxes(boxes, min_confidence=0.3, min_area=0.001), 0.5)
    actual = [{"c": b["class_idx"], "box": [round(v, 4) for v in b["bbox_xywhn"]]} for b in result]
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert actual == expected


# ── yolo_io / splitter ─────────────────────────────────────────────────

def _make_image(path: Path, size=(100, 50), color=(10, 20, 30)):
    Image.new("RGB", size, color).save(path)


def test_yolo_roundtrip(tmp_path):
    img = tmp_path / "a.jpg"
    _make_image(img)
    save_yolo_labels({str(img): [_box(1, 0.5, 0.5, 0.2, 0.4)]}, str(tmp_path / "l"), str(tmp_path / "i"))
    bboxes, labels = load_yolo_labels(str(tmp_path / "l" / "a.txt"))
    assert labels == [1] and bboxes[0] == pytest.approx([0.5, 0.5, 0.2, 0.4])
    assert (tmp_path / "i" / "a.jpg").exists()


def test_save_skips_images_without_boxes(tmp_path):
    img = tmp_path / "b.jpg"
    _make_image(img)
    save_yolo_labels({str(img): []}, str(tmp_path / "l"), str(tmp_path / "i"))
    assert not (tmp_path / "l" / "b.txt").exists()


def test_split_dataset_counts(tmp_path):
    imgs, lbls = tmp_path / "im", tmp_path / "lb"
    imgs.mkdir(); lbls.mkdir()
    for i in range(20):
        _make_image(imgs / f"{i}.jpg")
        (lbls / f"{i}.txt").write_text(f"{i % 2} 0.5 0.5 0.2 0.2\n")
    stats = split_dataset(str(imgs), str(lbls), str(tmp_path / "out"), (0.8, 0.1, 0.1))
    assert sum(stats.values()) == 20 and stats["train"] == 16
    assert len(list((tmp_path / "out" / "labels" / "train").glob("*.txt"))) == 16


def test_split_ratio_must_sum_to_one(tmp_path):
    with pytest.raises(AssertionError):
        split_dataset(str(tmp_path), str(tmp_path), str(tmp_path / "o"), (0.5, 0.1, 0.1))


# ── dataset_formats ────────────────────────────────────────────────────

@pytest.fixture()
def yolo_ds(tmp_path):
    imgs, lbls = tmp_path / "im", tmp_path / "lb"
    imgs.mkdir(); lbls.mkdir()
    _make_image(imgs / "x.jpg", (200, 100))
    (lbls / "x.txt").write_text("0 0.5 0.5 0.25 0.5\n1 0.25 0.25 0.1 0.2\n")
    return tmp_path, imgs, lbls


def _assert_same(label_a: Path, label_b: Path):
    a = [list(map(float, l.split())) for l in label_a.read_text().splitlines()]
    b = [list(map(float, l.split())) for l in label_b.read_text().splitlines()]
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert ra[0] == rb[0]
        assert ra[1:] == pytest.approx(rb[1:], abs=1e-2)


def test_coco_roundtrip(yolo_ds):
    root, imgs, lbls = yolo_ds
    coco = yolo_to_coco(str(imgs), str(lbls), ["cat", "dog"], str(root / "c.json"))
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == 2
    assert coco["annotations"][0]["bbox"] == [75.0, 25.0, 50.0, 50.0]
    names = coco_to_yolo(str(root / "c.json"), str(root / "back"))
    assert names == ["cat", "dog"]
    _assert_same(lbls / "x.txt", root / "back" / "x.txt")


def test_voc_roundtrip(yolo_ds):
    root, imgs, lbls = yolo_ds
    assert yolo_to_voc(str(imgs), str(lbls), ["cat", "dog"], str(root / "xml")) == 1
    names = voc_to_yolo(str(root / "xml"), str(root / "back"), ["cat", "dog"])
    assert names == ["cat", "dog"]
    _assert_same(lbls / "x.txt", root / "back" / "x.txt")


def test_voc_auto_class_names(yolo_ds):
    root, imgs, lbls = yolo_ds
    yolo_to_voc(str(imgs), str(lbls), ["cat", "dog"], str(root / "xml"))
    assert voc_to_yolo(str(root / "xml"), str(root / "back")) == ["cat", "dog"]


# ── frame_dedup ────────────────────────────────────────────────────────

def test_ssim_and_dedup():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (80, 80, 3), dtype=np.uint8)
    assert global_ssim(a, a) == pytest.approx(1.0)
    assert dedup_frames([a, a.copy(), b, b.copy()], 0.95) == [0, 2]
