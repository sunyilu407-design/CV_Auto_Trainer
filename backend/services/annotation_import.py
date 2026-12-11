"""上传后的标注导入：把任务图片目录里的 COCO json / Pascal VOC xml 转成同名 YOLO .txt。

约定（与既有"预标注"流程一致）：标注与图片同目录、同名 .txt；类别表写在 classes.txt（labelImg 惯例，
每行一个类别名，行号即 class_idx）。已存在同名 .txt 的图片不会被覆盖。
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

_WORKER = Path(__file__).resolve().parents[2] / "worker"
if str(_WORKER) not in sys.path:
    sys.path.insert(0, str(_WORKER))

from utils.dataset_formats import coco_to_yolo, voc_to_yolo  # noqa: E402
from utils.image_files import list_image_files  # noqa: E402

CLASSES_FILE = "classes.txt"
SOURCE_DIR = "_annotation_sources"


def read_class_names(directory: Path) -> list[str]:
    p = directory / CLASSES_FILE
    if not p.exists():
        return []
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _is_coco(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and all(k in data for k in ("images", "annotations", "categories"))


def _count(directory: Path, stems: set[str]) -> tuple[int, int]:
    images = boxes = 0
    for s in stems:
        p = directory / f"{s}.txt"
        if p.exists():
            n = sum(1 for l in p.read_text(encoding="utf-8").splitlines() if len(l.split()) == 5)
            if n:
                images += 1
                boxes += n
    return images, boxes


def import_annotations(directory: Path) -> dict:
    """转换 directory 下的 COCO/VOC 标注。返回汇总；没有可导入文件时 imported=False。"""
    images = list_image_files(directory)
    present = {p.stem for p in images}
    # 已有同名 .txt 的图片保持原样，不被覆盖
    todo = {s for s in present if not (directory / f"{s}.txt").exists()}

    coco_files = sorted(p for p in directory.glob("*.json") if _is_coco(p))
    xml_files = sorted(directory.glob("*.xml"))
    summary = {
        "imported": False, "coco_files": [p.name for p in coco_files], "voc_file_count": len(xml_files),
        "labeled_images": 0, "boxes": 0, "class_names": read_class_names(directory),
        "skipped_existing": len(present - todo) if (coco_files or xml_files) else 0,
        "errors": [],
    }
    if not coco_files and not xml_files:
        return summary

    names = list(summary["class_names"])
    for f in coco_files:
        try:
            names = coco_to_yolo(str(f), str(directory), class_names=names, image_stems=todo)
        except (KeyError, ValueError, TypeError) as e:
            summary["errors"].append(f"{f.name}: {e}")
    if xml_files:
        errors: list[str] = []
        names = voc_to_yolo(str(directory), str(directory), class_names=names or None,
                            image_stems=todo, image_dir=str(directory), extend=True, errors=errors)
        summary["errors"].extend(errors)

    # 只统计本次写入的图片
    wrote = {s for s in todo if (directory / f"{s}.txt").exists()}
    summary["labeled_images"], summary["boxes"] = _count(directory, wrote)

    if names:
        (directory / CLASSES_FILE).write_text("\n".join(names) + "\n", encoding="utf-8")
    summary["class_names"] = names
    summary["imported"] = summary["labeled_images"] > 0

    # 源文件归档，避免重复导入时再次解析
    if summary["imported"]:
        src = directory / SOURCE_DIR
        src.mkdir(exist_ok=True)
        for f in [*coco_files, *xml_files]:
            shutil.move(str(f), str(src / f.name))
    return summary
