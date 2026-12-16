"""RF-DETR（Roboflow 实时 Transformer 检测器）本地训练适配器。

自动将平台标准的 YOLO 数据集（data.yaml + images/ + labels/）转换为 RF-DETR 所需的
COCO 目录结构（train/_annotations.coco.json + valid/_annotations.coco.json），
并通过独立子进程训练、同步输出 results.csv 与 best.pt / best.onnx，无缝兼容 LocalTrainer 进度条与产物交付。
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Optional

from PIL import Image


RFDETR_MODEL_MAP = {
    "rfdetr-nano": "RFDETRNano",
    "rfdetr-small": "RFDETRSmall",
    "rfdetr-base": "RFDETRBase",
    "rfdetr-medium": "RFDETRMedium",
    "rfdetr-large": "RFDETRLarge",
}


def is_rfdetr_model(model_name: str) -> bool:
    return str(model_name or "").strip().lower().startswith("rfdetr")


def convert_yolo_dataset_to_rfdetr_coco(data_yaml: Path, coco_out_dir: Path) -> Path:
    """将标准 YOLO 数据集转换为 RF-DETR 所需的 train/ + valid/ COCO JSON 目录。"""
    import yaml

    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    root = Path(cfg.get("path") or data_yaml.parent).resolve()
    raw_names = cfg.get("names") or {}
    if isinstance(raw_names, dict):
        names = [raw_names[k] for k in sorted(raw_names.keys(), key=lambda x: int(x))]
    else:
        names = list(raw_names)

    categories = [{"id": i, "name": str(n), "supercategory": "object"} for i, n in enumerate(names)]

    def _build_split(rel_img_dir: str, split_name: str):
        img_dir = Path(rel_img_dir) if Path(rel_img_dir).is_absolute() else (root / rel_img_dir)
        # 推导对应 labels 目录
        parts = list(img_dir.parts)
        lbl_dir = img_dir
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] == "images":
                parts[i] = "labels"
                lbl_dir = Path(*parts)
                break

        split_dir = coco_out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        images_json = []
        annotations_json = []
        ann_id = 1
        img_id = 1

        img_files = sorted(
            p for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        ) if img_dir.is_dir() else []

        for img_path in img_files:
            dst_img = split_dir / img_path.name
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            with Image.open(img_path) as im:
                w, h = im.size
            images_json.append({
                "id": img_id,
                "file_name": img_path.name,
                "width": w,
                "height": h,
            })

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.is_file():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    tokens = line.strip().split()
                    if len(tokens) < 5:
                        continue
                    cls_id = int(float(tokens[0]))
                    if len(tokens) == 5:
                        cx, cy, bw, bh = [float(t) for t in tokens[1:5]]
                        x = max(0.0, (cx - bw / 2.0) * w)
                        y = max(0.0, (cy - bh / 2.0) * h)
                        pw, ph = bw * w, bh * h
                    else:
                        # 兼容 YOLO-Seg 多边形行，取外接矩形
                        coords = [float(t) for t in tokens[1:]]
                        xs = [coords[j] * w for j in range(0, len(coords) - 1, 2)]
                        ys = [coords[j + 1] * h for j in range(0, len(coords) - 1, 2)]
                        if not xs or not ys:
                            continue
                        x, y = min(xs), min(ys)
                        pw, ph = max(xs) - x, max(ys) - y
                    if pw <= 1 or ph <= 1:
                        continue
                    annotations_json.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cls_id,
                        "bbox": [round(x, 2), round(y, 2), round(pw, 2), round(ph, 2)],
                        "area": round(pw * ph, 2),
                        "iscrowd": 0,
                    })
                    ann_id += 1
            img_id += 1

        coco_payload = {
            "images": images_json,
            "annotations": annotations_json,
            "categories": categories,
        }
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(coco_payload, ensure_ascii=False), encoding="utf-8"
        )

    train_rel = str(cfg.get("train") or "images/train")
    val_rel = str(cfg.get("val") or train_rel)
    _build_split(train_rel, "train")
    _build_split(val_rel, "valid")
    # 部分 RF-DETR 版本同时检查 test 目录
    if not (coco_out_dir / "test").exists():
        shutil.copytree(coco_out_dir / "valid", coco_out_dir / "test")
    return coco_out_dir


RFDETR_TRAIN_SCRIPT = (
    "import csv, json, shutil, sys\n"
    "from pathlib import Path\n"
    "p = json.loads(sys.argv[1])\n"
    "try:\n"
    "    import rfdetr\n"
    "except ImportError:\n"
    "    raise RuntimeError('未安装 RF-DETR 依赖，请在 Worker 环境中运行：pip install rfdetr supervision')\n"
    "cls_name = p['rfdetr_class']\n"
    "ModelCls = getattr(rfdetr, cls_name, None) or getattr(rfdetr, 'RFDETRBase')\n"
    "exp_dir = Path(p['exp_dir'])\n"
    "weights_dir = exp_dir / 'weights'\n"
    "weights_dir.mkdir(parents=True, exist_ok=True)\n"
    "results_csv = exp_dir / 'results.csv'\n"
    "with open(results_csv, 'w', newline='', encoding='utf-8') as f:\n"
    "    csv.writer(f).writerow(['epoch', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)'])\n"
    "model = ModelCls()\n"
    "def _on_epoch_end(log_stats):\n"
    "    ep = int(log_stats.get('epoch', 0)) + 1\n"
    "    coco_eval = log_stats.get('test_coco_eval_bbox') or []\n"
    "    map50 = float(coco_eval[1]) if len(coco_eval) > 1 else 0.0\n"
    "    map5095 = float(coco_eval[0]) if len(coco_eval) > 0 else 0.0\n"
    "    with open(results_csv, 'a', newline='', encoding='utf-8') as f:\n"
    "        csv.writer(f).writerow([ep, round(map50, 5), round(map5095, 5)])\n"
    "if hasattr(model, 'callbacks') and isinstance(model.callbacks, dict):\n"
    "    model.callbacks.setdefault('on_fit_epoch_end', []).append(_on_epoch_end)\n"
    "train_kw = dict(\n"
    "    dataset_dir=p['coco_dir'],\n"
    "    epochs=p['epochs'],\n"
    "    batch_size=p['batch'] or 4,\n"
    "    lr=p['lr0'] if p['lr0'] <= 1e-3 else 1e-4,\n"
    "    output_dir=str(exp_dir),\n"
    ")\n"
    "if p.get('device') == 'cpu':\n"
    "    train_kw['device'] = 'cpu'\n"
    "model.train(**train_kw)\n"
    "for cand in ('checkpoint_best_total.pth', 'checkpoint_best_ema.pth', 'checkpoint_best_regular.pth', 'checkpoint.pth'):\n"
    "    src = exp_dir / cand\n"
    "    if src.is_file():\n"
    "        shutil.copy2(src, weights_dir / 'best.pt')\n"
    "        break\n"
    "if 'onnx' in (p.get('export_formats') or []) and hasattr(model, 'export'):\n"
    "    try:\n"
    "        model.export(output_dir=str(weights_dir))\n"
    "    except Exception as exc:\n"
    "        print(f'[rfdetr export warning] {exc}', file=sys.stderr)\n"
)
