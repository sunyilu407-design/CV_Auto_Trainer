"""D1 + D2 + 模型永久留存 + 现场 hard_samples 难例回流全链路测试。"""

from __future__ import annotations

import hashlib
import hmac
import http.server
import io
import json
import socket
import struct
import sys
import threading
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT / "worker"), str(PROJECT_ROOT / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.edge_runtime_server import HardSampleCollector, create_edge_app  # noqa: E402
from pipeline.runtime_session import RuntimeSession  # noqa: E402
from pipeline.signal_dispatcher import SignalDispatcher  # noqa: E402
from services.algorithm_planner import build_algorithm_plan  # noqa: E402
from services.model_retention import list_retained_versions, resolve_retained_weight, retain_trained_model  # noqa: E402
from services.pipeline_compiler import compile_algorithm_pipeline  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 规则状态恢复（triggered -> recovered）与 RuntimeSession 实时联锁状态
# ---------------------------------------------------------------------------

def test_rule_state_recovery_and_live_interlock_status():
    plan = build_algorithm_plan("油库车辆停稳后检测轮胎前后三角木，缺失2秒告警", None)
    plan["signal_config"] = {"emit_recovery": True}
    compiled = compile_algorithm_pipeline(plan)
    rule = compiled["rules"][0]
    rule["stationary_seconds"] = 2
    rule["duration_seconds"] = 1
    rule["duration_ms"] = 1000
    rule["min_consecutive_frames"] = 1

    session = RuntimeSession(compiled)
    # 停稳无三角木 -> 触发 missing_wheel_chock (state=triggered)
    session.process_frame({"frame_index": 1, "timestamp_ms": 0, "detections": [{"class_name": "tire", "bbox_xywhn": [0.5, 0.7, 0.1, 0.12]}]})
    session.process_frame({"frame_index": 2, "timestamp_ms": 2500, "detections": [{"class_name": "tire", "bbox_xywhn": [0.5, 0.7, 0.1, 0.12]}]})
    res_trig = session.process_frame({"frame_index": 3, "timestamp_ms": 4000, "detections": [{"class_name": "tire", "bbox_xywhn": [0.5, 0.7, 0.1, 0.12]}]})
    assert len(res_trig["events"]) == 1
    assert res_trig["events"][0]["state"] == "triggered"
    assert res_trig["events"][0]["event_code"] == "missing_wheel_chock"

    st_alert = session.get_live_status()
    assert st_alert["compliant"] is False
    assert st_alert["active_alert_count"] == 1

    # 放齐前后两块三角木 -> 发出 state=recovered 解除联锁信号，且 compliant 变回 True
    res_rec = session.process_frame({
        "frame_index": 4,
        "timestamp_ms": 5000,
        "detections": [
            {"class_name": "tire", "bbox_xywhn": [0.5, 0.7, 0.1, 0.12]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.42, 0.74, 0.05, 0.05]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.58, 0.74, 0.05, 0.05]},
        ],
    })
    assert len(res_rec["events"]) == 1
    assert res_rec["events"][0]["state"] == "recovered"
    assert res_rec["events"][0]["event_code"] == "missing_wheel_chock"

    st_ok = session.get_live_status()
    assert st_ok["compliant"] is True
    assert st_ok["active_alert_count"] == 0


# ---------------------------------------------------------------------------
# 2. HTTP Webhook (含 HMAC-SHA256) & 纯 Python Modbus TCP 写线圈实测
# ---------------------------------------------------------------------------

def test_signal_dispatcher_webhook_hmac_and_modbus_tcp():
    received_webhooks = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received_webhooks.append({
                "raw": raw,
                "sig": self.headers.get("X-Signature-256"),
                "json": json.loads(raw.decode("utf-8")),
            })
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    wh_port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # 启动极简 Modbus TCP 模拟从站接收 FC05 写单线圈帧
    modbus_frames = []
    mb_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    mb_sock.bind(("127.0.0.1", 0))
    mb_port = mb_sock.getsockname()[1]
    mb_sock.listen(4)

    def _mb_server():
        for _ in range(2):
            try:
                conn, _ = mb_sock.accept()
                data = conn.recv(64)
                modbus_frames.append(data)
                conn.sendall(data)  # FC05 标准回显
                conn.close()
            except OSError:
                break

    threading.Thread(target=_mb_server, daemon=True).start()

    try:
        secret = "oil-depot-secret-123"
        dispatcher = SignalDispatcher(
            {
                "camera_id": "bay_03",
                "webhook": {
                    "enabled": True,
                    "url": f"http://127.0.0.1:{wh_port}/hook",
                    "secret": secret,
                    "retry_count": 0,
                },
                "modbus_tcp": {
                    "enabled": True,
                    "host": "127.0.0.1",
                    "port": mb_port,
                    "unit_id": 1,
                    "mappings": [
                        {"event_code": "missing_wheel_chock", "function": "coil", "address": 100, "trigger_value": 1, "recover_value": 0}
                    ],
                },
            },
            task_id="task-oil-01",
        )

        # 触发信号
        out1 = dispatcher.dispatch_event({"event_code": "missing_wheel_chock", "state": "triggered", "payload": {"missing_sides": ["back_or_right"]}})
        assert all(r.get("ok") for r in out1["results"])
        # 恢复信号
        out2 = dispatcher.dispatch_event({"event_code": "missing_wheel_chock", "state": "recovered"})
        assert all(r.get("ok") for r in out2["results"])

        assert len(received_webhooks) == 2
        expected_sig = "sha256=" + hmac.new(secret.encode(), received_webhooks[0]["raw"], hashlib.sha256).hexdigest()
        assert received_webhooks[0]["sig"] == expected_sig
        assert received_webhooks[0]["json"]["state"] == "triggered"
        assert received_webhooks[1]["json"]["state"] == "recovered"

        # 校验 Modbus TCP FC05 帧：触发写 0xFF00，恢复写 0x0000
        assert len(modbus_frames) == 2
        fc1, addr1, val1 = struct.unpack(">BHH", modbus_frames[0][7:12])
        fc2, addr2, val2 = struct.unpack(">BHH", modbus_frames[1][7:12])
        assert (fc1, addr1, val1) == (5, 100, 0xFF00)
        assert (fc2, addr2, val2) == (5, 100, 0x0000)
    finally:
        httpd.shutdown()
        mb_sock.close()


# ---------------------------------------------------------------------------
# 3. HardSampleCollector 难例自动回流 + Edge Runtime FastAPI 接口
# ---------------------------------------------------------------------------

def test_hard_sample_collector_and_edge_runtime_app(tmp_path):
    collector = HardSampleCollector(
        {"enabled": True, "output_dir": "hard_samples", "min_conf": 0.25, "max_conf": 0.45, "cooldown_seconds": 5.0},
        base_dir=tmp_path,
    )
    dummy_img = np.zeros((120, 160, 3), dtype=np.uint8)

    # 高分且无告警 -> 不保存
    p0 = collector.maybe_save(camera_id="bay_01", raw_frame=dummy_img, detections=[{"class_name": "tire", "confidence": 0.92}], events=[], now_monotonic=10.0)
    assert p0 is None

    # 落在 0.25~0.45 区间 -> 保存原图 + json 元数据
    p1 = collector.maybe_save(camera_id="bay_01", raw_frame=dummy_img, detections=[{"class_name": "wheel_chock", "confidence": 0.34}], events=[], now_monotonic=11.0)
    assert p1 is not None and p1.is_file()
    assert p1.with_suffix(".json").is_file()
    assert collector.saved_count == 1

    # 冷却期内不重复保存
    p2 = collector.maybe_save(camera_id="bay_01", raw_frame=dummy_img, detections=[{"class_name": "wheel_chock", "confidence": 0.31}], events=[], now_monotonic=13.0)
    assert p2 is None

    # 测试 create_edge_app（使用轻量 mock YOLO 模型）
    class _FakeTensor:
        def __init__(self, vals):
            self._vals = np.array(vals, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self._vals

        def __getitem__(self, idx):
            return self._vals[idx]

    class _FakeBox:
        def __init__(self, cls_id, conf, xyxy):
            self.cls = [cls_id]
            self.conf = [conf]
            self.xyxy = [_FakeTensor(xyxy)]

    class _FakeResult:
        def __init__(self, boxes):
            self.boxes = boxes

    class _MockYOLO:
        names = {0: "tire", 1: "wheel_chock"}

        def predict(self, source, conf=0.25, iou=0.45, verbose=False):
            return [_FakeResult([_FakeBox(0, 0.36, [40, 40, 100, 100])])]

    plan = build_algorithm_plan("油库车辆停稳后检测轮胎前后三角木", None)
    compiled = compile_algorithm_pipeline(plan)
    cfg_path = tmp_path / "pipeline.json"
    cfg_path.write_text(json.dumps(compiled, ensure_ascii=False), encoding="utf-8")

    from fastapi.testclient import TestClient

    edge_app = create_edge_app(
        config_path=cfg_path,
        weights_path="mock.pt",
        cameras=[],
        model_override=_MockYOLO(),
    )
    client = TestClient(edge_app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.json()["compliant"] is True

    ok, jpg_buf = cv2.imencode(".jpg", dummy_img)
    assert ok
    r_infer = client.post("/infer/image", files={"file": ("frame.jpg", jpg_buf.tobytes(), "image/jpeg")})
    assert r_infer.status_code == 200
    body = r_infer.json()
    assert len(body["detections"]) == 1
    assert body["detections"][0]["class_name"] == "tire"
    # 0.36 命中低置信度难例收集！
    assert body["hard_sample_saved"] is not None
    assert Path(body["hard_sample_saved"]).is_file()

    r_reload = client.post("/reload-rules")
    assert r_reload.status_code == 200
    assert r_reload.json()["ok"] is True


# ---------------------------------------------------------------------------
# 4. 模型永久留存归档 + 信号配置 API + 一键整包 ZIP 下载（含留存权重）
# ---------------------------------------------------------------------------

def test_model_retention_and_full_bundle_zip_download(monkeypatch, tmp_path):
    monkeypatch.setenv("CV_AUTO_TRAINER_WORKSPACE_DIR", str(tmp_path / "ws"))

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from models.database import get_db
    from models.db import Base, Task
    from routers.algorithm import router as algo_router
    from routers.auth import require_auth
    from routers.tasks import router as tasks_router

    db_file = tmp_path / "retention.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_db():
        s = SessionLocal()
        try:
            yield s
        finally:
            s.close()

    app = FastAPI()
    app.include_router(algo_router)
    app.include_router(tasks_router)
    app.dependency_overrides[require_auth] = lambda: {"user_id": 1, "username": "tester", "role": "user"}
    app.dependency_overrides[get_db] = _override_db

    # 模拟训练生成的临时 best.pt，然后归档留存，再把临时文件删掉验证依然可找回！
    temp_pt = tmp_path / "temp_best.pt"
    temp_pt.write_bytes(b"FAKE_YOLO_WEIGHTS_CONTENT_V1")

    db = SessionLocal()
    try:
        plan = build_algorithm_plan("油库发油台加油枪插入仓位识别", None)
        compiled = compile_algorithm_pipeline(plan)
        task = Task(
            id="task-retain-01",
            name="油库发油仓位识别项目",
            owner_user_id=1,
            status="done",
            training_state="done",
            best_map50=0.91,
            algorithm_plan=plan,
            pipeline_config=compiled,
        )
        rec = retain_trained_model(task, temp_pt, metrics={"current_map": 0.91}, note="首次训练留存")
        assert rec is not None
        assert rec["version"] == 1
        db.add(task)
        db.commit()
    finally:
        db.close()

    # 即使删掉原临时权重文件，留存归档依然存在且可解析
    temp_pt.unlink()
    versions = list_retained_versions("task-retain-01")
    assert len(versions) == 1 and versions[0]["exists"] is True

    client = TestClient(app)

    # 任务列表明确返回 has_retained_model=True & retained_version_count=1
    r_list = client.get("/api/tasks")
    assert r_list.status_code == 200
    raw_list = r_list.json()
    t_item = raw_list["data"][0] if isinstance(raw_list, dict) else raw_list[0]
    assert t_item["has_retained_model"] is True
    assert t_item["retained_version_count"] == 1

    # 保存信号对接配置
    r_sig = client.put(
        "/api/algorithm/plan/task-retain-01/signals",
        json={
            "signal_config": {
                "emit_recovery": True,
                "camera_id": "bay_05",
                "webhook": {"enabled": False, "url": "http://127.0.0.1:9999/hook"},
                "hard_samples": {"enabled": True, "min_conf": 0.25, "max_conf": 0.45},
            }
        },
    )
    assert r_sig.status_code == 200
    assert r_sig.json()["data"]["pipeline_config"]["signal_config"]["camera_id"] == "bay_05"

    # 一键下载完整部署包 ZIP，校验内含留存 best.pt、微服务、对接文档、Dockerfile 与脚本
    r_zip = client.get("/api/algorithm/package/task-retain-01/download-zip")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
        names = set(zf.namelist())
        assert "models/best.pt" in names
        assert "serve_runtime.py" in names
        assert "run_video.py" in names
        assert "INTEGRATION_API.md" in names
        assert "Dockerfile.runtime" in names
        assert "cameras.example.json" in names
        assert "pipeline/signal_dispatcher.py" in names
        assert "pipeline/edge_runtime_server.py" in names
        assert zf.read("models/best.pt") == b"FAKE_YOLO_WEIGHTS_CONTENT_V1"
        bundled_pipeline = json.loads(zf.read("pipeline.json").decode("utf-8"))
        assert bundled_pipeline["signal_config"]["camera_id"] == "bay_05"
