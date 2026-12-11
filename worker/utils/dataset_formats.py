"""YOLO 数据集 与 COCO / Pascal VOC 的互转（纯标准库 + Pillow 读图尺寸）。

约定：YOLO 标注为 `class cx cy w h`（归一化）。
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from utils.image_files import list_image_files


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (w, h)


def _read_yolo(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    if not label_path.exists():
        return rows
    for line in label_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) == 5:
            rows.append((int(p[0]), *map(float, p[1:])))
    return rows


def _write_yolo(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, cx, cy, w, h in rows:
            f.write(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def _to_abs(cx, cy, w, h, iw, ih):
    bw, bh = w * iw, h * ih
    return cx * iw - bw / 2, cy * ih - bh / 2, bw, bh


def _to_norm(x, y, bw, bh, iw, ih):
    return (x + bw / 2) / iw, (y + bh / 2) / ih, bw / iw, bh / ih


# ── 导出 ────────────────────────────────────────────────────────────────

def yolo_to_coco(image_dir: str, label_dir: str, class_names: list[str], output_json: str) -> dict:
    images, annotations = [], []
    ann_id = 1
    for img_id, img in enumerate(list_image_files(image_dir), start=1):
        iw, ih = _image_size(img)
        images.append({"id": img_id, "file_name": img.name, "width": iw, "height": ih})
        for c, cx, cy, w, h in _read_yolo(Path(label_dir) / f"{img.stem}.txt"):
            x, y, bw, bh = _to_abs(cx, cy, w, h, iw, ih)
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": c + 1,
                "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2), "iscrowd": 0,
            })
            ann_id += 1
    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)],
    }
    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return coco


def yolo_to_voc(image_dir: str, label_dir: str, class_names: list[str], output_dir: str) -> int:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for img in list_image_files(image_dir):
        iw, ih = _image_size(img)
        root = ET.Element("annotation")
        ET.SubElement(root, "filename").text = img.name
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(iw)
        ET.SubElement(size, "height").text = str(ih)
        ET.SubElement(size, "depth").text = "3"
        for c, cx, cy, w, h in _read_yolo(Path(label_dir) / f"{img.stem}.txt"):
            x, y, bw, bh = _to_abs(cx, cy, w, h, iw, ih)
            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = class_names[c] if c < len(class_names) else str(c)
            bnd = ET.SubElement(obj, "bndbox")
            ET.SubElement(bnd, "xmin").text = str(round(x))
            ET.SubElement(bnd, "ymin").text = str(round(y))
            ET.SubElement(bnd, "xmax").text = str(round(x + bw))
            ET.SubElement(bnd, "ymax").text = str(round(y + bh))
        ET.ElementTree(root).write(out / f"{img.stem}.xml", encoding="utf-8")
        count += 1
    return count


# ── 导入 ────────────────────────────────────────────────────────────────

def _resolve_classes(names: list[str], class_names: Optional[list[str]]) -> list[str]:
    """以 class_names 为基础，把 names 中尚未出现的类别按顺序追加，保证多文件导入时下标一致。"""
    merged = list(class_names or [])
    for n in names:
        if n not in merged:
            merged.append(n)
    return merged


def coco_to_yolo(
    coco_json: str,
    output_label_dir: str,
    class_names: Optional[list[str]] = None,
    image_stems: Optional[set[str]] = None,
) -> list[str]:
    """COCO → YOLO txt，返回合并后的类别名列表（下标即 class_idx）。

    class_names: 已有类别表；COCO 中同名类别沿用其下标，新类别追加在末尾。
    image_stems: 只为这些图片文件名（不含扩展名）写标注；None 表示全部。
    """
    data = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    cats = sorted(data["categories"], key=lambda c: c["id"])
    names = _resolve_classes([c["name"] for c in cats], class_names)
    cat_index = {c["id"]: names.index(c["name"]) for c in cats}
    imgs = {i["id"]: i for i in data["images"]}
    rows: dict[int, list] = {i: [] for i in imgs}
    for a in data["annotations"]:
        img = imgs.get(a["image_id"])
        if img is None or a["category_id"] not in cat_index:
            continue
        if not img.get("width") or not img.get("height"):
            continue
        x, y, bw, bh = a["bbox"]
        cx, cy, w, h = _to_norm(x, y, bw, bh, img["width"], img["height"])
        rows[a["image_id"]].append((cat_index[a["category_id"]], cx, cy, w, h))
    for img_id, img in imgs.items():
        stem = Path(img["file_name"]).stem
        if image_stems is not None and stem not in image_stems:
            continue
        _write_yolo(Path(output_label_dir) / f"{stem}.txt", rows[img_id])
    return names


def voc_to_yolo(
    xml_dir: str,
    output_label_dir: str,
    class_names: Optional[list[str]] = None,
    image_stems: Optional[set[str]] = None,
    image_dir: Optional[str] = None,
    extend: bool = False,
    errors: Optional[list[str]] = None,
) -> list[str]:
    """VOC xml → YOLO txt，返回类别名列表。

    class_names 为空时按字母序自动生成；给定 class_names 且 extend=True 时，
    未出现的新类别追加在末尾，extend=False 时新类别的框被忽略。
    image_stems: 只处理这些图片；image_dir: xml 缺少 size 时从图片读取尺寸。
    errors: 传入列表时，坏文件信息追加到其中而不是静默跳过。
    """
    parsed = []
    discovered: list[str] = []
    for f in sorted(Path(xml_dir).glob("*.xml")):
        if image_stems is not None and f.stem not in image_stems:
            continue
        try:
            root = ET.parse(f).getroot()
            if root.tag != "annotation":
                continue
            iw = float(root.findtext("size/width") or 0)
            ih = float(root.findtext("size/height") or 0)
            if (iw <= 0 or ih <= 0) and image_dir:
                from utils.image_files import find_image_for_stem

                img = find_image_for_stem(image_dir, f.stem)
                if img is not None:
                    iw, ih = _image_size(img)
            if iw <= 0 or ih <= 0:
                raise ValueError("缺少图片尺寸")
            objs = []
            for o in root.findall("object"):
                name = (o.findtext("name") or "").strip()
                b = o.find("bndbox")
                if not name or b is None:
                    continue
                box = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                objs.append((name, box))
                if name not in discovered:
                    discovered.append(name)
            parsed.append((f.stem, iw, ih, objs))
        except (ET.ParseError, ValueError, TypeError) as e:
            if errors is not None:
                errors.append(f"{f.name}: {e}")
    if class_names:
        names = _resolve_classes(sorted(discovered), class_names) if extend else list(class_names)
    else:
        names = sorted(discovered)
    index = {n: i for i, n in enumerate(names)}
    for stem, iw, ih, objs in parsed:
        rows = []
        for name, (x1, y1, x2, y2) in objs:
            if name not in index:
                continue
            cx, cy, w, h = _to_norm(x1, y1, x2 - x1, y2 - y1, iw, ih)
            rows.append((index[name], cx, cy, w, h))
        _write_yolo(Path(output_label_dir) / f"{stem}.txt", rows)
    return names
