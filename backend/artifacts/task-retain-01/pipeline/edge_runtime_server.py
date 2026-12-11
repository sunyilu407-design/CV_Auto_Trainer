"""
边缘视频流推理与外部信号网关微服务（Edge Runtime Server）。

随算法工程包导出，可直接运行在油库/工厂边缘服务器或工控机上：
- 支持单路 `--source rtsp://...` / `.mp4` / `0`，或 `--cameras cameras.json` 多路鹤位共享一套 YOLO 权重
- 后台拉流线程自动断线重连（指数退避）+ 仅保留最新帧防延迟积压 + 掉流 `camera_offline` 告警
- 实时驱动 R1 规则引擎（含 `triggered` / `recovered` 状态恢复信号）并通过 Webhook / MQTT / Modbus TCP 推送外部系统
- 自动收集低置信度帧（默认 0.25~0.45）与告警帧到 `hard_samples/`，支持拖回训练平台做增量微调闭环
- 提供 REST 接口：GET /health、GET /status、GET /stream.mjpeg、POST /infer/image、POST /reload-rules、POST /signals/test
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
try:
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import StreamingResponse
except ImportError:  # 允许仅导入 HardSampleCollector 时不强依赖 FastAPI
    FastAPI = File = HTTPException = UploadFile = StreamingResponse = None  # type: ignore

from pipeline.runtime_session import RuntimeSession
from pipeline.signal_dispatcher import SignalDispatcher, build_default_signal_config

logger = logging.getLogger("edge_runtime")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")


def draw_runtime_overlays(
    frame: np.ndarray,
    pipeline_config: Dict[str, Any],
    detections: List[Dict[str, Any]],
    active_alerts: List[Dict[str, Any]],
) -> np.ndarray:
    """在画面上绘制检测框、多边形/矩形 ROI、虚拟拌线与活跃告警横幅。"""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    for idx, region in enumerate(pipeline_config.get("regions", []) or []):
        color = [(239, 114, 10), (16, 185, 129), (11, 158, 245), (246, 92, 139)][idx % 4]
        name = str(region.get("name") or region.get("region_id") or "ROI")
        points = region.get("points")
        if isinstance(points, list) and len(points) >= 3:
            pts = np.array([[int(float(p[0]) * w), int(float(p[1]) * h)] for p in points], dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
            cv2.putText(canvas, name, (int(pts[0][0]), max(int(pts[0][1]) - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        elif region.get("bbox_xywhn") and len(region["bbox_xywhn"]) >= 4:
            cx, cy, rw, rh = [float(v) for v in region["bbox_xywhn"][:4]]
            x1, y1 = int((cx - rw / 2) * w), int((cy - rh / 2) * h)
            x2, y2 = int((cx + rw / 2) * w), int((cy + rh / 2) * h)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.putText(canvas, name, (x1 + 4, max(y1 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    for line in pipeline_config.get("lines", []) or []:
        pts = line.get("points")
        if isinstance(pts, list) and len(pts) >= 2:
            p1 = (int(float(pts[0][0]) * w), int(float(pts[0][1]) * h))
            p2 = (int(float(pts[1][0]) * w), int(float(pts[1][1]) * h))
            cv2.line(canvas, p1, p2, (0, 0, 255), 3)
            cv2.circle(canvas, p1, 5, (0, 0, 255), -1)
            cv2.circle(canvas, p2, 5, (0, 0, 255), -1)

    for det in detections:
        bbox = det.get("bbox_xywhn")
        if not bbox or len(bbox) < 4:
            continue
        cx, cy, bw, bh = [float(v) for v in bbox[:4]]
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{det.get('class_name', 'obj')} {float(det.get('confidence', 0)):.2f}"
        cv2.putText(canvas, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

    if active_alerts:
        banner_h = min(28 * len(active_alerts) + 12, max(56, h // 4))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 24, 185), -1)
        cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)
        for i, al in enumerate(active_alerts[:4]):
            txt = f"ALERT: {al.get('event_code')} ({al.get('class_name') or '-'})"
            cv2.putText(canvas, txt, (12, 22 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return canvas


class HardSampleCollector:
    """
    现场难例自动回流收集器：
    将低置信度帧（默认 0.25~0.45）或告警帧的原图（未画框，便于回流训练）保存到 hard_samples/，
    同时写出同名 .json 元数据记录检测框与告警原因。
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, base_dir: Optional[Path] = None):
        defaults = build_default_signal_config()["hard_samples"]
        cfg = {**defaults, **(config or {})}
        self.enabled = bool(cfg.get("enabled", True))
        self.min_conf = float(cfg.get("min_conf", 0.25))
        self.max_conf = float(cfg.get("max_conf", 0.45))
        self.save_on_alert = bool(cfg.get("save_on_alert", True))
        self.cooldown_seconds = float(cfg.get("cooldown_seconds", 5.0))
        self.max_saved = int(cfg.get("max_saved", 2000))

        out_dir = Path(str(cfg.get("output_dir") or "hard_samples"))
        if not out_dir.is_absolute() and base_dir is not None:
            out_dir = base_dir / out_dir
        self.output_dir = out_dir
        self._last_saved_at: Dict[str, float] = {}
        self.saved_count = 0
        self._lock = threading.Lock()

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.saved_count = sum(1 for p in self.output_dir.glob("*.jpg"))

    def maybe_save(
        self,
        *,
        camera_id: str,
        raw_frame: np.ndarray,
        detections: List[Dict[str, Any]],
        events: List[Dict[str, Any]],
        now_monotonic: Optional[float] = None,
    ) -> Optional[Path]:
        if not self.enabled:
            return None

        low_conf_dets = [
            d for d in detections
            if self.min_conf <= float(d.get("confidence", 0.0)) <= self.max_conf
        ]
        alert_events = [e for e in events if e.get("state") != "recovered"]

        reason = ""
        if low_conf_dets:
            reason = "lowconf"
        elif self.save_on_alert and alert_events:
            reason = f"alert_{alert_events[0].get('event_code', 'evt')}"
        else:
            return None

        now = time.monotonic() if now_monotonic is None else now_monotonic
        with self._lock:
            if self.saved_count >= self.max_saved:
                return None
            last = self._last_saved_at.get(camera_id, -1e9)
            if (now - last) < self.cooldown_seconds:
                return None
            self._last_saved_at[camera_id] = now

            ts = int(time.time() * 1000)
            safe_cam = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in camera_id)
            safe_reason = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in reason)[:32]
            stem = f"{safe_cam}_{ts}_{safe_reason}"
            img_path = self.output_dir / f"{stem}.jpg"
            meta_path = self.output_dir / f"{stem}.json"

            self.output_dir.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                return None
            img_path.write_bytes(buf.tobytes())
            meta = {
                "camera_id": camera_id,
                "reason": reason,
                "timestamp_ms": ts,
                "low_conf_count": len(low_conf_dets),
                "detections": detections,
                "events": events,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            self.saved_count += 1
            return img_path


class CameraStreamRunner:
    """单路视频流/RTSP 后台推理器（断线重连 + 防积压最新帧 + 规则引擎 + 信号发射 + 难例回流）。"""

    def __init__(
        self,
        *,
        camera_id: str,
        source: str,
        pipeline_config: Dict[str, Any],
        model: Any,
        model_lock: threading.Lock,
        dispatcher: SignalDispatcher,
        hard_collector: HardSampleCollector,
        conf: float = 0.25,
        iou: float = 0.45,
        infer_fps: float = 5.0,
    ):
        self.camera_id = camera_id
        self.source = source
        self.pipeline_config = copy.deepcopy(pipeline_config)
        # 边缘运行时默认开启状态恢复信号，方便外部发油/安防联锁解除告警
        self.pipeline_config.setdefault("signal_config", {})
        self.pipeline_config["signal_config"].setdefault("emit_recovery", True)

        self.model = model
        self.model_lock = model_lock
        self.dispatcher = dispatcher
        self.hard_collector = hard_collector
        self.conf = conf
        self.iou = iou
        self.infer_interval = 1.0 / max(infer_fps, 0.2)

        self.session = RuntimeSession(self.pipeline_config)
        self._stop = threading.Event()
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_lock = threading.Lock()
        self.online = False
        self.fps = 0.0
        self.processed_frames = 0
        self.last_frame_epoch = 0.0
        self.recent_events: List[Dict[str, Any]] = []

    def reload_pipeline(self, new_pipeline: Dict[str, Any]) -> None:
        cfg = copy.deepcopy(new_pipeline)
        cfg.setdefault("signal_config", {})
        cfg["signal_config"].setdefault("emit_recovery", True)
        self.pipeline_config = cfg
        self.session = RuntimeSession(cfg)

    def start(self) -> None:
        threading.Thread(target=self._grab_loop, daemon=True, name=f"grab-{self.camera_id}").start()
        threading.Thread(target=self._infer_loop, daemon=True, name=f"infer-{self.camera_id}").start()

    def stop(self) -> None:
        self._stop.set()

    def _grab_loop(self) -> None:
        src: Any = int(self.source) if str(self.source).isdigit() else self.source
        backoff = 1.0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                if self.online:
                    self.online = False
                    self._dispatch_async({"event_code": "camera_offline", "state": "triggered", "payload": {"source": str(self.source)}})
                logger.warning("[%s] 无法打开视频源 %s，%.1fs 后重试", self.camera_id, self.source, backoff)
                self._stop.wait(backoff)
                backoff = min(backoff * 1.5, 15.0)
                continue

            if not self.online:
                self.online = True
                backoff = 1.0
                logger.info("[%s] 视频源已连接: %s", self.camera_id, self.source)

            while not self._stop.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    logger.warning("[%s] 视频流中断或结束，准备重连", self.camera_id)
                    self.online = False
                    self._dispatch_async({"event_code": "camera_offline", "state": "triggered", "payload": {"source": str(self.source)}})
                    break
                with self._frame_lock:
                    self._latest_raw = frame
                    self.last_frame_epoch = time.time()
            cap.release()
            self._stop.wait(1.0)

    def _infer_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            with self._frame_lock:
                frame = self._latest_raw.copy() if self._latest_raw is not None else None
            if frame is None:
                self._stop.wait(0.1)
                continue

            res = self.infer_single_frame(frame, emit_signals=True)
            self.processed_frames += 1
            elapsed = max(time.monotonic() - t0, 1e-3)
            self.fps = round(0.8 * self.fps + 0.2 * (1.0 / elapsed), 1) if self.fps else round(1.0 / elapsed, 1)
            wait_s = max(0.0, self.infer_interval - elapsed)
            if wait_s > 0:
                self._stop.wait(wait_s)

    def infer_single_frame(self, raw_frame: np.ndarray, *, emit_signals: bool = False) -> Dict[str, Any]:
        h, w = raw_frame.shape[:2]
        detections: List[Dict[str, Any]] = []
        with self.model_lock:
            preds = self.model.predict(source=raw_frame, conf=self.conf, iou=self.iou, verbose=False)
        for r in preds:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                names = getattr(self.model, "names", {})
                label = names.get(cls_id, f"class_{cls_id}") if isinstance(names, dict) else str(cls_id)
                detections.append({
                    "class_name": label,
                    "confidence": round(conf_val, 4),
                    "bbox_xywhn": [
                        round(((x1 + x2) / 2.0) / max(w, 1), 4),
                        round(((y1 + y2) / 2.0) / max(h, 1), 4),
                        round(max(x2 - x1, 1) / max(w, 1), 4),
                        round(max(y2 - y1, 1) / max(h, 1), 4),
                    ],
                })

        ts_ms = int(time.time() * 1000)
        rt = self.session.process_frame({
            "frame_index": self.processed_frames + 1,
            "timestamp_ms": ts_ms,
            "detections": detections,
        })
        events = rt.get("events", [])
        live_status = self.session.get_live_status()

        annotated = draw_runtime_overlays(raw_frame, self.pipeline_config, detections, live_status["active_alerts"])
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        jpeg_bytes = buf.tobytes() if ok else b""
        with self._frame_lock:
            self._latest_jpeg = jpeg_bytes

        # 收集低置信度 / 告警难例原图
        saved_path = self.hard_collector.maybe_save(
            camera_id=self.camera_id,
            raw_frame=raw_frame,
            detections=detections,
            events=events,
        )

        if events:
            self.recent_events = (self.recent_events + events)[-50:]
            if emit_signals:
                for ev in events:
                    self._dispatch_async(ev, snapshot_jpeg=jpeg_bytes, snapshot_path=str(saved_path) if saved_path else None)

        return {
            "detections": detections,
            "events": events,
            "status": live_status,
            "annotated_jpeg": jpeg_bytes,
            "hard_sample_saved": str(saved_path) if saved_path else None,
        }

    def _dispatch_async(
        self,
        event: Dict[str, Any],
        snapshot_jpeg: Optional[bytes] = None,
        snapshot_path: Optional[str] = None,
    ) -> None:
        threading.Thread(
            target=self.dispatcher.dispatch_event,
            args=(event,),
            kwargs={"snapshot_jpeg": snapshot_jpeg, "snapshot_path": snapshot_path, "camera_id": self.camera_id},
            daemon=True,
        ).start()

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._frame_lock:
            return self._latest_jpeg

    def get_health(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "source": str(self.source),
            "online": self.online,
            "fps": self.fps,
            "processed_frames": self.processed_frames,
            "last_frame_age_seconds": round(time.time() - self.last_frame_epoch, 2) if self.last_frame_epoch else None,
        }


def find_default_weights(base_dir: Path, pipeline: Dict[str, Any]) -> str:
    for step in pipeline.get("model_pipeline", []) or []:
        rel = step.get("bundle_weight_path")
        if rel and (base_dir / rel).exists():
            return str(base_dir / rel)
    for cand in [base_dir / "models" / "best.pt", *sorted(base_dir.glob("models/**/best.pt")), base_dir / "best.pt"]:
        if cand.exists():
            return str(cand)
    return str((pipeline.get("training_recommendation") or {}).get("recommended_model") or "yolo11s.pt")


def create_edge_app(
    *,
    config_path: Path,
    weights_path: str,
    cameras: List[Dict[str, Any]],
    conf: float = 0.25,
    iou: float = 0.45,
    infer_fps: float = 5.0,
    model_override: Any = None,
):
    if FastAPI is None:
        raise RuntimeError("请先安装 fastapi 与 uvicorn：pip install fastapi uvicorn python-multipart")

    base_dir = config_path.resolve().parent
    pipeline = json.loads(config_path.read_text(encoding="utf-8"))
    signal_cfg = pipeline.get("signal_config") or build_default_signal_config()
    task_id = str((pipeline.get("metadata") or {}).get("task_id") or base_dir.name)

    if model_override is not None:
        model = model_override
    else:
        from ultralytics import YOLO
        model = YOLO(weights_path)

    model_lock = threading.Lock()
    dispatcher = SignalDispatcher(signal_cfg, task_id=task_id)
    hard_collector = HardSampleCollector(signal_cfg.get("hard_samples"), base_dir=base_dir)
    started_at = time.time()

    runners: Dict[str, CameraStreamRunner] = {}
    for cam in cameras:
        cid = str(cam.get("camera_id") or f"cam_{len(runners) + 1:02d}")
        cam_pipeline = copy.deepcopy(pipeline)
        if cam.get("regions"):
            cam_pipeline["regions"] = cam["regions"]
        if cam.get("lines"):
            cam_pipeline["lines"] = cam["lines"]
        runner = CameraStreamRunner(
            camera_id=cid,
            source=str(cam.get("source", "")),
            pipeline_config=cam_pipeline,
            model=model,
            model_lock=model_lock,
            dispatcher=dispatcher,
            hard_collector=hard_collector,
            conf=conf,
            iou=iou,
            infer_fps=infer_fps,
        )
        runners[cid] = runner
        if cam.get("source"):
            runner.start()

    # 若未配置视频流，至少保留一个单图推理会话供 POST /infer/image 与 GET /status 使用
    if not runners:
        default_cid = str(signal_cfg.get("camera_id") or "cam_01")
        runners[default_cid] = CameraStreamRunner(
            camera_id=default_cid,
            source="",
            pipeline_config=pipeline,
            model=model,
            model_lock=model_lock,
            dispatcher=dispatcher,
            hard_collector=hard_collector,
            conf=conf,
            iou=iou,
            infer_fps=infer_fps,
        )

    app = FastAPI(title="CV Auto Trainer Edge Runtime", version="2.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "uptime_seconds": round(time.time() - started_at, 1),
            "weights_path": weights_path,
            "hard_samples_saved": hard_collector.saved_count,
            "hard_samples_dir": str(hard_collector.output_dir),
            "cameras": [r.get_health() for r in runners.values()],
        }

    @app.get("/status")
    def status(camera_id: Optional[str] = None):
        if camera_id:
            if camera_id not in runners:
                raise HTTPException(status_code=404, detail=f"Camera not found: {camera_id}")
            r = runners[camera_id]
            return {"camera_id": camera_id, **r.session.get_live_status(), "online": r.online}
        per_cam = {cid: {**r.session.get_live_status(), "online": r.online} for cid, r in runners.items()}
        all_alerts = [al for st in per_cam.values() for al in st["active_alerts"]]
        return {
            "compliant": len(all_alerts) == 0,
            "active_alert_count": len(all_alerts),
            "active_alerts": all_alerts,
            "cameras": per_cam,
        }

    @app.get("/stream.mjpeg")
    def stream_mjpeg(camera_id: Optional[str] = None):
        cid = camera_id or next(iter(runners.keys()))
        if cid not in runners:
            raise HTTPException(status_code=404, detail=f"Camera not found: {cid}")
        runner = runners[cid]

        def _gen():
            while True:
                jpg = runner.get_latest_jpeg()
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.15)

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/infer/image")
    async def infer_image(file: UploadFile = File(...), camera_id: Optional[str] = None, emit_signals: bool = False):
        cid = camera_id or next(iter(runners.keys()))
        if cid not in runners:
            raise HTTPException(status_code=404, detail=f"Camera not found: {cid}")
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="无法解码上传的图片")
        res = runners[cid].infer_single_frame(frame, emit_signals=emit_signals)
        return {
            "camera_id": cid,
            "detections": res["detections"],
            "events": res["events"],
            "status": res["status"],
            "hard_sample_saved": res["hard_sample_saved"],
            "annotated_base64": base64.b64encode(res["annotated_jpeg"]).decode("ascii") if res["annotated_jpeg"] else "",
        }

    @app.post("/reload-rules")
    def reload_rules():
        latest = json.loads(config_path.read_text(encoding="utf-8"))
        for r in runners.values():
            r.reload_pipeline(latest)
        return {"ok": True, "rules_count": len(latest.get("rules", []))}

    @app.post("/signals/test")
    def test_signals(event_code: str = "test_signal"):
        return dispatcher.send_test_signal(event_code=event_code)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="CV Auto Trainer Edge Video & Signal Runtime Server")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "pipeline.json"))
    parser.add_argument("--weights", default="", help="YOLO 权重路径（默认自动发现 models/best.pt）")
    parser.add_argument("--source", default="", help="单路视频源（本地 mp4 / RTSP URL / 摄像头编号 0）")
    parser.add_argument("--camera-id", default="cam_01")
    parser.add_argument("--cameras", default="", help="多路摄像头 JSON 配置文件路径（参考 cameras.example.json）")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--infer-fps", type=float, default=5.0)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    pipeline = json.loads(config_path.read_text(encoding="utf-8"))
    weights = args.weights or find_default_weights(config_path.parent, pipeline)

    cameras: List[Dict[str, Any]] = []
    if args.cameras and Path(args.cameras).exists():
        cameras = json.loads(Path(args.cameras).read_text(encoding="utf-8"))
    elif args.source:
        cameras = [{"camera_id": args.camera_id, "source": args.source}]

    app = create_edge_app(
        config_path=config_path,
        weights_path=weights,
        cameras=cameras,
        conf=args.conf,
        iou=args.iou,
        infer_fps=args.infer_fps,
    )

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
