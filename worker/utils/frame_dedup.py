"""视频抽帧去重：基于灰度缩略图的 SSIM（全局版本，仅依赖 numpy）。"""
from __future__ import annotations

import numpy as np


def _to_gray_small(frame: np.ndarray, size: int = 64) -> np.ndarray:
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., :3].mean(axis=2)
    h, w = arr.shape
    ys = np.linspace(0, h - 1, size).astype(int)
    xs = np.linspace(0, w - 1, size).astype(int)
    return arr[np.ix_(ys, xs)]


def global_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """整图 SSIM（单窗口），范围约 [-1, 1]，相同图像为 1。"""
    x, y = _to_gray_small(a), _to_gray_small(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = ((x - mx) * (y - my)).mean()
    return float(((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2)))


def dedup_frames(frames: list[np.ndarray], threshold: float = 0.95) -> list[int]:
    """返回保留帧的下标：与上一个保留帧 SSIM >= threshold 的帧被丢弃。"""
    kept: list[int] = []
    for i, frame in enumerate(frames):
        if not kept or global_ssim(frames[kept[-1]], frame) < threshold:
            kept.append(i)
    return kept
