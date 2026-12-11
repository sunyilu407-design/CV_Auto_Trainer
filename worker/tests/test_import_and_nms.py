import json
from pathlib import Path

import pytest
from PIL import Image

from utils.box_filter import nms_per_image
from utils.dataset_formats import coco_to_yolo, voc_to_yolo


def _box(c, cx, cy, w, h, conf):
    return {"class_idx": c, "bbox_xywhn": [cx, cy, w, h], "conf": conf, "qa_score": 0.8}


# ── nms_per_image ───────────────────────────────────────────────────────

def test_nms_per_image_removes_duplicates_and_counts():
    data = {
        "a.jpg": [_box(0, 0.5, 0.5, 0.2, 0.2, 0.9), _box(0, 0.51, 0.5, 0.2, 0.2, 0.7), _box(0, 0.1, 0.1, 0.1, 0.1, 0.6)],
        "b.jpg": [_box(1, 0.5, 0.5, 0.2, 0.2, 0.9)],
        "c.jpg": [],
    }
    out, removed = nms_per_image(data, 0.6)
    assert removed == 1
    assert [b["conf"] for b in out["a.jpg"]] == [0.9, 0.6]
    assert out["b.jpg"] == data["b.jpg"] and out["c.jpg"] == []
    assert len(data["a.jpg"]) == 3  # 输入不被修改
    assert out["a.jpg"][0]["qa_score"] == 0.8  # 附加字段保留


def test_nms_per_image_keeps_overlapping_different_classes():
    data = {"a.jpg": [_box(0, 0.5, 0.5, 0.2, 0.2, 0.9), _box(1, 0.5, 0.5, 0.2, 0.2, 0.8)]}
    assert nms_per_image(data, 0.5)[1] == 0


@pytest.mark.parametrize("thr", [None, 0, -1, 1, 1.5])
def test_nms_per_image_disabled(thr):
    data = {"a.jpg": [_box(0, 0.5, 0.5, 0.2, 0.2, 0.9), _box(0, 0.5, 0.5, 0.2, 0.2, 0.8)]}
    out, removed = nms_per_image(data, thr)
    assert removed == 0 and out is data


# ── COCO / VOC 导入增强 ────────────────────────────────────────────────

def _coco(path: Path, cats, images, anns):
    path.write_text(json.dumps({
        "categories": [{"id": i, "name": n} for i, n in cats],
        "images": [{"id": i, "file_name": f, "width": 100, "height": 100} for i, f in images],
        "annotations": [
            {"id": k, "image_id": im, "category_id": c, "bbox": b} for k, (im, c, b) in enumerate(anns, 1)
        ],
    }), encoding="utf-8")


def test_coco_merges_with_existing_classes_and_filters_stems(tmp_path):
    f = tmp_path / "c.json"
    _coco(f, [(1, "dog"), (2, "cat")], [(1, "a.jpg"), (2, "b.jpg")],
          [(1, 1, [10, 10, 20, 20]), (2, 2, [0, 0, 50, 50])])
    out = tmp_path / "lbl"
    names = coco_to_yolo(str(f), str(out), class_names=["cat"], image_stems={"a"})
    assert names == ["cat", "dog"]  # 已有类别保持下标，新类别追加
    assert (out / "a.txt").read_text().split()[0] == "1"  # dog → 1
    assert not (out / "b.txt").exists()  # 不在 image_stems 中


def test_voc_uses_image_size_when_missing_and_reports_bad_files(tmp_path):
    Image.new("RGB", (200, 100)).save(tmp_path / "x.jpg")
    (tmp_path / "x.xml").write_text(
        "<annotation><object><name>car</name><bndbox><xmin>0</xmin><ymin>0</ymin>"
        "<xmax>100</xmax><ymax>50</ymax></bndbox></object></annotation>", encoding="utf-8")
    (tmp_path / "bad.xml").write_text("<annotation><oops", encoding="utf-8")
    errors: list[str] = []
    names = voc_to_yolo(str(tmp_path), str(tmp_path), image_dir=str(tmp_path), errors=errors)
    assert names == ["car"]
    cls, cx, cy, w, h = map(float, (tmp_path / "x.txt").read_text().split())
    assert (cx, cy, w, h) == pytest.approx((0.25, 0.25, 0.5, 0.5))
    assert len(errors) == 1 and errors[0].startswith("bad.xml")


def test_voc_extend_appends_new_classes(tmp_path):
    (tmp_path / "x.xml").write_text(
        "<annotation><size><width>10</width><height>10</height></size>"
        "<object><name>bus</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>5</xmax><ymax>5</ymax></bndbox></object>"
        "</annotation>", encoding="utf-8")
    assert voc_to_yolo(str(tmp_path), str(tmp_path / "o1"), ["car"], extend=False) == ["car"]
    assert not any(l for l in (tmp_path / "o1" / "x.txt").read_text().splitlines())  # 新类别被忽略
    assert voc_to_yolo(str(tmp_path), str(tmp_path / "o2"), ["car"], extend=True) == ["car", "bus"]
    assert (tmp_path / "o2" / "x.txt").read_text().startswith("1 ")
