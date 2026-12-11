import base64
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from ultralytics import YOLO


def _draw_pipeline_overlays(
    frame: np.ndarray,
    pipeline_config: Optional[Dict[str, Any]],
    frame_events: List[Dict[str, Any]],
) -> None:
    """把多边形/矩形 ROI、虚拟拌线与本帧命中的业务规则告警绘制到帧画面上。"""
    if not pipeline_config:
        return
    h, w = frame.shape[:2]

    # 绘制多边形 / 矩形区域
    for idx, region in enumerate(pipeline_config.get("regions", []) or []):
        color = [(239, 114, 10), (16, 185, 129), (11, 158, 245), (246, 92, 139)][idx % 4]
        name = str(region.get("name") or region.get("region_id") or "ROI")
        points = region.get("points")
        if isinstance(points, list) and len(points) >= 3:
            pts = np.array([[int(float(p[0]) * w), int(float(p[1]) * h)] for p in points], dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(frame, name, (int(pts[0][0]), max(int(pts[0][1]) - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elif region.get("bbox_xywhn") and len(region["bbox_xywhn"]) >= 4:
            cx, cy, rw, rh = [float(v) for v in region["bbox_xywhn"][:4]]
            x1, y1 = int((cx - rw / 2) * w), int((cy - rh / 2) * h)
            x2, y2 = int((cx + rw / 2) * w), int((cy + rh / 2) * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1 + 4, max(y1 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # 绘制虚拟拌线
    for line in pipeline_config.get("lines", []) or []:
        pts = line.get("points")
        if isinstance(pts, list) and len(pts) >= 2:
            p1 = (int(float(pts[0][0]) * w), int(float(pts[0][1]) * h))
            p2 = (int(float(pts[1][0]) * w), int(float(pts[1][1]) * h))
            cv2.line(frame, p1, p2, (0, 0, 255), 3)
            cv2.circle(frame, p1, 5, (0, 0, 255), -1)
            cv2.circle(frame, p2, 5, (0, 0, 255), -1)
            cv2.putText(
                frame,
                str(line.get("name") or line.get("line_id") or "LINE"),
                ((p1[0] + p2[0]) // 2, max((p1[1] + p2[1]) // 2 - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

    # 绘制本帧触发的规则告警横幅
    if frame_events:
        banner_h = min(28 * len(frame_events) + 12, max(60, h // 4))
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 24, 185), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        for i, ev in enumerate(frame_events[:4]):
            txt = f"ALERT: {ev.get('event_code')} ({ev.get('class_name') or '-'})"
            cv2.putText(frame, txt, (12, 22 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def annotate_video_frames(
    video_path: str,
    weights_path: str,
    conf: float = 0.25,
    iou: float = 0.45,
    max_frames: int = 30,
    class_names: list[str] | None = None,
    pipeline_config: Optional[Dict[str, Any]] = None,
) -> list[dict]:
    """
    用训练好的模型在视频帧上推理；如提供 `pipeline_config`，同步驱动 R1 规则引擎
    （多边形 ROI、拌线、停稳、三角木/仓位配对、防抖与冷却）并把区域/告警绘制到画面上。
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, total // max_frames) if total > 0 else 1

    model = YOLO(weights_path)
    labels = class_names or model.names

    session = None
    if pipeline_config and pipeline_config.get("rules"):
        worker_dir = str(Path(__file__).resolve().parents[2] / "worker")
        if worker_dir not in sys.path:
            sys.path.insert(0, worker_dir)
        from pipeline.runtime_session import RuntimeSession

        session = RuntimeSession(pipeline_config)

    results_list: list[dict] = []
    frame_idx = 0
    sampled_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval != 0:
            frame_idx += 1
            continue

        h, w = frame.shape[:2]
        timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if timestamp_ms <= 0 and frame_idx > 0:
            timestamp_ms = (frame_idx / fps) * 1000.0

        detections: list[dict] = []
        runtime_detections: list[dict] = []

        preds = model.predict(source=frame, conf=conf, iou=iou, verbose=False)
        for r in preds:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                if isinstance(labels, dict):
                    label = labels.get(cls_id, f"class_{cls_id}")
                elif labels and cls_id < len(labels):
                    label = labels[cls_id]
                else:
                    label = f"class_{cls_id}"

                detections.append({
                    "class": label,
                    "conf": round(conf_val, 3),
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                })
                if w > 0 and h > 0:
                    runtime_detections.append({
                        "class_name": label,
                        "confidence": round(conf_val, 4),
                        "bbox_xywhn": [
                            round(((x1 + x2) / 2.0) / w, 4),
                            round(((y1 + y2) / 2.0) / h, 4),
                            round(max(x2 - x1, 1) / w, 4),
                            round(max(y2 - y1, 1) / h, 4),
                        ],
                    })

                color = (0, 220, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"{label} {conf_val:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2,
                )

        sampled_idx += 1
        frame_events: list[dict] = []
        if session is not None:
            rt_res = session.process_frame({
                "frame_index": sampled_idx,
                "timestamp_ms": int(round(timestamp_ms)),
                "detections": runtime_detections,
            })
            frame_events = rt_res.get("events", [])

        _draw_pipeline_overlays(frame, pipeline_config, frame_events)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_b64 = base64.b64encode(buf).decode("ascii")
        results_list.append({
            "frame_idx": frame_idx,
            "timestamp_ms": round(timestamp_ms, 1),
            "frame_b64": frame_b64,
            "detections": detections,
            "events": frame_events,
        })
        frame_idx += 1
        if sampled_idx >= max_frames:
            break

    cap.release()
    return results_list
