import albumentations as A
import cv2
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Optional, Callable
from utils.image_files import list_image_files

_logger = logging.getLogger("augmentor")


def build_pipeline(
    strength: str = "medium",
    enabled: Optional[dict] = None,
    min_visibility: float = 0.3,
) -> A.Compose:
    if enabled is None:
        enabled = {k: True for k in ["geometric", "color", "noise", "weather", "occlusion"]}

    transforms = []

    if enabled.get("geometric", True):
        transforms += [
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
                scale=(0.7, 1.3),
                rotate=(-15, 15) if strength != "light" else (-5, 5),
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5,
            ),
            A.Perspective(scale=(0.05, 0.1), p=0.3),
        ]

    if enabled.get("color", True):
        transforms += [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=20, sat_shift_limit=30,
                val_shift_limit=20, p=0.4,
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        ]
        if strength in ("medium", "heavy"):
            transforms.append(A.CLAHE(clip_limit=4.0, p=0.2))

    if enabled.get("noise", True) and strength != "light":
        transforms += [
            A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
            A.MotionBlur(blur_limit=7, p=0.3),
            A.ImageCompression(quality_range=(60, 95), p=0.2),
        ]

    if enabled.get("weather", False) and strength == "heavy":
        transforms += [
            A.RandomRain(slant_range=(-10, 10), drop_length=20, p=0.2),
            A.RandomFog(fog_coef_range=(0.1, 0.3), p=0.15),
            A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), p=0.1),
        ]

    if enabled.get("occlusion", False) and strength == "heavy":
        transforms.append(
            A.CoarseDropout(
                num_holes_range=(1, 8),
                hole_height_range=(16, 32),
                hole_width_range=(16, 32),
                fill=0, p=0.3,
            )
        )

    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["labels"],
            min_visibility=min_visibility,
            clip=True,
        ),
    )


def augment_dataset(
    src_image_dir: str,
    src_label_dir: str,
    output_image_dir: str,
    output_label_dir: str,
    target_count: int,
    strength: str = "medium",
    enabled: Optional[dict] = None,
    progress_callback: Optional[Callable] = None,
    delete_original: bool = False,
    min_visibility: float = 0.3,
    max_per_image: int = 10,
) -> dict:
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    src_images = list_image_files(src_image_dir)
    if not src_images:
        raise ValueError(f"源目录无图片: {src_image_dir}")

    # 检测标注是普通 YOLO bbox（每行 5 列）还是 YOLO-Seg 多边形（每行 > 5 列）
    is_seg_dataset = _is_yolo_seg_dataset(src_label_dir)
    if is_seg_dataset:
        return _augment_seg_dataset(
            src_images=src_images,
            src_label_dir=src_label_dir,
            output_image_dir=output_image_dir,
            output_label_dir=output_label_dir,
            target_count=target_count,
            strength=strength,
            enabled=enabled,
            progress_callback=progress_callback,
            delete_original=delete_original,
            max_per_image=max_per_image,
        )

    pipeline = build_pipeline(strength, enabled, min_visibility)

    # 复制原始数据（仅复制到增强目录，不覆盖原始目录）
    for img_path in src_images:
        label_path = Path(src_label_dir) / f"{img_path.stem}.txt"
        shutil.copy(img_path, Path(output_image_dir) / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, Path(output_label_dir) / label_path.name)

    existing = len(src_images)
    needed = max(0, target_count - existing)
    # 每张图最多生成 max_per_image 张增强图
    per_image_cap = max(1, max_per_image)
    per_image = min(math.ceil(needed / existing), per_image_cap) if needed > 0 else 0
    generated = 0

    for img_path in src_images:
        if generated >= needed:
            break

        label_path = Path(src_label_dir) / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        bboxes, labels = _load_yolo_label(label_path)

        if img is None:
            continue

        for aug_idx in range(per_image):
            if generated >= needed:
                break
            try:
                result = pipeline(image=img, bboxes=bboxes, labels=labels)
                result_bboxes = result.get("bboxes")
                if not result_bboxes:
                    continue

                result_labels = result.get("labels", [])
                out_stem = f"{img_path.stem}_aug{generated:05d}"
                cv2.imwrite(f"{output_image_dir}/{out_stem}.jpg", result["image"])
                _save_yolo_label(
                    f"{output_label_dir}/{out_stem}.txt",
                    result_bboxes,
                    result_labels,
                )
                generated += 1

                if progress_callback:
                    progress_callback(generated, needed, "augmentation")

            except Exception as exc:
                _logger.warning(
                    "Augmentation failed for %s (aug_idx=%d): %s. Skipping this augmentation.",
                    img_path.stem, aug_idx, exc,
                )
                continue

    # 可选：删除原图以节省存储（增强图已复制，原图不再需要）
    if delete_original:
        deleted_count = 0
        for img_path in src_images:
            try:
                img_path.unlink()
                label_path = Path(src_label_dir) / f"{img_path.stem}.txt"
                if label_path.exists():
                    label_path.unlink()
                deleted_count += 1
            except OSError:
                pass

    if generated < needed * 0.8:
        _logger.warning(
            "Augmentation produced fewer images than targeted: generated=%d, needed=%d (%.0f%%). "
            "Check logs above for per-image failures.",
            generated, needed, (generated / needed * 100) if needed > 0 else 0,
        )

    return {
        "existing": existing,
        "generated": generated,
        "total": existing + generated,
    }


def _load_yolo_label(label_path: Path) -> tuple[list, list]:
    bboxes, labels = [], []
    if not label_path.exists():
        return bboxes, labels
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                labels.append(int(parts[0]))
                bboxes.append([float(x) for x in parts[1:]])
    return bboxes, labels


def _save_yolo_label(path: str, bboxes: list, labels: list):
    with open(path, "w", encoding="utf-8") as f:
        for label, bbox in zip(labels, bboxes):
            cx, cy, w, h = bbox
            f.write(f"{int(label)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")


def _is_yolo_seg_dataset(label_dir: str) -> bool:
    for p in Path(label_dir).glob("*.txt"):
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 7:
                    return True
                if len(parts) == 5:
                    return False
        except OSError:
            continue
    return False


def _flip_seg_label_horizontal(raw_text: str) -> str:
    out_lines = []
    for line in raw_text.splitlines():
        parts = line.split()
        if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
            cls = parts[0]
            nums = [float(v) for v in parts[1:]]
            flipped = []
            for i in range(0, len(nums), 2):
                x = min(max(1.0 - nums[i], 0.0), 1.0)
                y = nums[i + 1]
                flipped.append(f"{x:.6f} {y:.6f}")
            out_lines.append(f"{cls} " + " ".join(flipped))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def _augment_seg_dataset(
    src_images: list[Path],
    src_label_dir: str,
    output_image_dir: str,
    output_label_dir: str,
    target_count: int,
    strength: str,
    enabled: Optional[dict],
    progress_callback: Optional[Callable],
    delete_original: bool,
    max_per_image: int,
) -> dict:
    """YOLO-Seg 多边形数据集增强：支持像素级颜色/噪声增强 + 水平镜像（同步镜像多边形 x 坐标）。"""
    import random

    cfg = enabled or {"geometric": True, "color": True, "noise": True}
    pixel_transforms = []
    if cfg.get("color", True):
        pixel_transforms += [
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.4),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        ]
    if cfg.get("noise", True) and strength != "light":
        pixel_transforms += [
            A.GaussNoise(std_range=(0.02, 0.08), p=0.3),
            A.MotionBlur(blur_limit=5, p=0.25),
        ]
    pixel_pipe = A.Compose(pixel_transforms) if pixel_transforms else None
    allow_hflip = bool(cfg.get("geometric", True))

    for img_path in src_images:
        label_path = Path(src_label_dir) / f"{img_path.stem}.txt"
        shutil.copy(img_path, Path(output_image_dir) / img_path.name)
        if label_path.exists():
            shutil.copy(label_path, Path(output_label_dir) / label_path.name)

    existing = len(src_images)
    needed = max(0, target_count - existing)
    per_image = min(math.ceil(needed / existing), max(1, max_per_image)) if needed > 0 else 0
    generated = 0

    for img_path in src_images:
        if generated >= needed:
            break
        label_path = Path(src_label_dir) / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None or not label_path.exists():
            continue
        raw_lbl = label_path.read_text(encoding="utf-8")
        if not raw_lbl.strip():
            continue
        for _ in range(per_image):
            if generated >= needed:
                break
            aug_img = img.copy()
            aug_lbl = raw_lbl
            if allow_hflip and random.random() < 0.5:
                aug_img = cv2.flip(aug_img, 1)
                aug_lbl = _flip_seg_label_horizontal(aug_lbl)
            if pixel_pipe is not None:
                aug_img = pixel_pipe(image=aug_img)["image"]
            out_stem = f"{img_path.stem}_aug{generated:05d}"
            cv2.imwrite(f"{output_image_dir}/{out_stem}.jpg", aug_img)
            Path(f"{output_label_dir}/{out_stem}.txt").write_text(aug_lbl, encoding="utf-8")
            generated += 1
            if progress_callback:
                progress_callback(generated, needed, "augmentation")

    if delete_original:
        for img_path in src_images:
            try:
                img_path.unlink(missing_ok=True)
                (Path(src_label_dir) / f"{img_path.stem}.txt").unlink(missing_ok=True)
            except OSError:
                pass

    return {"existing": existing, "generated": generated, "total": existing + generated, "format": "yolo_seg"}
