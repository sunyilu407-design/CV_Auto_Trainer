"""
外部工业系统信号分发器（Signal Dispatcher）。

将视觉规则引擎输出的事件（触发 triggered / 恢复 recovered / 掉流 camera_offline / 心跳 heartbeat）
可靠地分发到外部业务或控制设备：
1. HTTP Webhook（JSON + 可选抓拍 Base64 + HMAC-SHA256 签名 + 自动重试）
2. MQTT（兼容 EMQX/Mosquitto，按需加载 paho-mqtt）
3. Modbus TCP（内置零依赖纯 Python FC05 写单线圈 / FC06 写单寄存器，直连油库 PLC/声光报警/发油联锁）
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import socket
import struct
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def build_default_signal_config() -> Dict[str, Any]:
    return {
        "emit_recovery": True,
        "heartbeat_interval_seconds": 30,
        "camera_id": "cam_01",
        "webhook": {
            "enabled": False,
            "url": "",
            "secret": "",
            "timeout_seconds": 5,
            "retry_count": 2,
            "include_snapshot": True,
            "headers": {},
        },
        "mqtt": {
            "enabled": False,
            "host": "127.0.0.1",
            "port": 1883,
            "topic_prefix": "cv_auto_trainer",
            "username": "",
            "password": "",
            "qos": 1,
        },
        "modbus_tcp": {
            "enabled": False,
            "host": "127.0.0.1",
            "port": 502,
            "unit_id": 1,
            "timeout_seconds": 3,
            "mappings": [
                # 示例：{"event_code": "missing_wheel_chock", "function": "coil", "address": 100, "trigger_value": 1, "recover_value": 0}
            ],
        },
        "hard_samples": {
            "enabled": True,
            "output_dir": "hard_samples",
            "min_conf": 0.25,
            "max_conf": 0.45,
            "save_on_alert": True,
            "cooldown_seconds": 5,
            "max_saved": 2000,
        },
    }


def _modbus_tcp_write_single(
    *,
    host: str,
    port: int,
    unit_id: int,
    function: str,
    address: int,
    value: int,
    timeout_seconds: float = 3.0,
) -> Dict[str, Any]:
    """
    零外部依赖纯 Python Modbus TCP 写单线圈 (FC05) / 写单寄存器 (FC06)。
    - coil: value != 0 写入 0xFF00 (ON)，value == 0 写入 0x0000 (OFF)
    - register: 写入 0..65535 整型寄存器值
    """
    t0 = time.monotonic()
    func_code = 5 if str(function).lower() == "coil" else 6
    reg_val = (0xFF00 if int(value) != 0 else 0x0000) if func_code == 5 else (int(value) & 0xFFFF)
    tx_id = int(time.time() * 1000) & 0xFFFF
    pdu = struct.pack(">BHH", func_code, int(address) & 0xFFFF, reg_val)
    mbap = struct.pack(">HHHB", tx_id, 0, len(pdu) + 1, int(unit_id) & 0xFF)
    frame = mbap + pdu

    with socket.create_connection((host, int(port)), timeout=float(timeout_seconds)) as sock:
        sock.settimeout(float(timeout_seconds))
        sock.sendall(frame)
        resp = sock.recv(64)

    latency_ms = round((time.monotonic() - t0) * 1000, 1)
    if len(resp) < 9:
        raise RuntimeError(f"Modbus 响应长度异常 ({len(resp)} bytes)")
    resp_fc = resp[7]
    if resp_fc & 0x80:
        exc_code = resp[8] if len(resp) > 8 else -1
        raise RuntimeError(f"Modbus 设备返回异常码 0x{exc_code:02X}")
    return {
        "ok": True,
        "function": "coil" if func_code == 5 else "register",
        "address": int(address),
        "value": int(value),
        "latency_ms": latency_ms,
    }


class SignalDispatcher:
    """统一将规则事件与心跳分发到 Webhook / MQTT / Modbus TCP。"""

    def __init__(
        self,
        signal_config: Optional[Dict[str, Any]] = None,
        *,
        task_id: str = "",
        camera_id: Optional[str] = None,
    ):
        defaults = build_default_signal_config()
        cfg = signal_config or {}
        self.config: Dict[str, Any] = {
            **defaults,
            **cfg,
            "webhook": {**defaults["webhook"], **(cfg.get("webhook") or {})},
            "mqtt": {**defaults["mqtt"], **(cfg.get("mqtt") or {})},
            "modbus_tcp": {**defaults["modbus_tcp"], **(cfg.get("modbus_tcp") or {})},
            "hard_samples": {**defaults["hard_samples"], **(cfg.get("hard_samples") or {})},
        }
        self.task_id = task_id
        self.camera_id = camera_id or self.config.get("camera_id") or "cam_01"

    def build_envelope(
        self,
        event: Dict[str, Any],
        *,
        snapshot_jpeg: Optional[bytes] = None,
        snapshot_path: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        state = str(event.get("state") or "triggered")
        envelope: Dict[str, Any] = {
            "event_id": f"evt_{uuid.uuid4().hex[:12]}",
            "task_id": self.task_id,
            "camera_id": camera_id or self.camera_id,
            "event_code": event.get("event_code") or "unknown_event",
            "rule_id": event.get("rule_id"),
            "rule_type": event.get("rule_type"),
            "state": state,
            "severity": "info" if state == "recovered" else "alert",
            "timestamp_ms": int(event.get("timestamp_ms") or int(time.time() * 1000)),
            "timestamp_iso": datetime.now(timezone.utc).isoformat(),
            "region_id": event.get("region_id"),
            "class_name": event.get("class_name"),
            "track_id": event.get("track_id"),
            "bbox_xywhn": event.get("bbox_xywhn"),
            "payload": event.get("payload") or {},
        }
        if snapshot_path:
            envelope["snapshot_path"] = snapshot_path
        if snapshot_jpeg and self.config["webhook"].get("include_snapshot", True):
            envelope["snapshot_base64"] = base64.b64encode(snapshot_jpeg).decode("ascii")
        return envelope

    def _send_webhook(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        wh = self.config["webhook"]
        if not wh.get("enabled") or not str(wh.get("url") or "").strip():
            return {"channel": "webhook", "skipped": True}

        url = str(wh["url"]).strip()
        timeout = float(wh.get("timeout_seconds") or 5)
        retries = max(int(wh.get("retry_count") or 0), 0)
        body = json.dumps(envelope, ensure_ascii=False).encode("utf-8")

        headers = {"Content-Type": "application/json; charset=utf-8"}
        if isinstance(wh.get("headers"), dict):
            for k, v in wh["headers"].items():
                if k and v is not None:
                    headers[str(k)] = str(v)

        secret = str(wh.get("secret") or "").strip()
        if secret:
            sig = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
            headers["X-Signature-256"] = f"sha256={sig}"

        last_err = ""
        for attempt in range(retries + 1):
            t0 = time.monotonic()
            try:
                req = urllib.request.Request(url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    return {
                        "channel": "webhook",
                        "ok": 200 <= status < 300,
                        "status_code": status,
                        "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                    }
            except urllib.error.HTTPError as exc:
                last_err = f"HTTP {exc.code}: {exc.reason}"
            except Exception as exc:
                last_err = str(exc)
            if attempt < retries:
                time.sleep(0.4 * (attempt + 1))

        return {"channel": "webhook", "ok": False, "error": last_err}

    def _send_mqtt(self, envelope: Dict[str, Any], subtopic: str = "events") -> Dict[str, Any]:
        mq = self.config["mqtt"]
        if not mq.get("enabled") or not str(mq.get("host") or "").strip():
            return {"channel": "mqtt", "skipped": True}
        t0 = time.monotonic()
        try:
            import paho.mqtt.publish as mqtt_publish  # type: ignore
        except ImportError:
            return {"channel": "mqtt", "ok": False, "error": "未安装 paho-mqtt，请执行 pip install paho-mqtt"}

        prefix = str(mq.get("topic_prefix") or "cv_auto_trainer").strip("/")
        topic = f"{prefix}/{envelope.get('camera_id', self.camera_id)}/{subtopic}"
        auth = None
        if mq.get("username"):
            auth = {"username": str(mq["username"]), "password": str(mq.get("password") or "")}
        try:
            mqtt_publish.single(
                topic=topic,
                payload=json.dumps(envelope, ensure_ascii=False),
                hostname=str(mq["host"]),
                port=int(mq.get("port") or 1883),
                qos=int(mq.get("qos") or 1),
                auth=auth,
            )
            return {
                "channel": "mqtt",
                "ok": True,
                "topic": topic,
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            }
        except Exception as exc:
            return {"channel": "mqtt", "ok": False, "error": str(exc)}

    def _send_modbus(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        mb = self.config["modbus_tcp"]
        if not mb.get("enabled") or not str(mb.get("host") or "").strip():
            return {"channel": "modbus_tcp", "skipped": True}

        event_code = str(envelope.get("event_code") or "")
        state = str(envelope.get("state") or "triggered")
        mappings = [
            m for m in (mb.get("mappings") or [])
            if isinstance(m, dict) and (m.get("event_code") in (event_code, "*"))
        ]
        if not mappings:
            return {"channel": "modbus_tcp", "skipped": True, "reason": f"未配置 {event_code} 寄存器映射"}

        written = []
        for m in mappings:
            val = int(m.get("recover_value", 0)) if state == "recovered" else int(m.get("trigger_value", 1))
            try:
                res = _modbus_tcp_write_single(
                    host=str(mb["host"]),
                    port=int(mb.get("port") or 502),
                    unit_id=int(m.get("unit_id", mb.get("unit_id", 1))),
                    function=str(m.get("function", "coil")),
                    address=int(m.get("address", 0)),
                    value=val,
                    timeout_seconds=float(mb.get("timeout_seconds") or 3),
                )
                written.append(res)
            except Exception as exc:
                return {"channel": "modbus_tcp", "ok": False, "error": str(exc)}

        return {"channel": "modbus_tcp", "ok": True, "writes": written}

    def dispatch_event(
        self,
        event: Dict[str, Any],
        *,
        snapshot_jpeg: Optional[bytes] = None,
        snapshot_path: Optional[str] = None,
        camera_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        envelope = self.build_envelope(
            event,
            snapshot_jpeg=snapshot_jpeg,
            snapshot_path=snapshot_path,
            camera_id=camera_id,
        )
        results = [
            self._send_webhook(envelope),
            self._send_mqtt(envelope, subtopic="events"),
            self._send_modbus(envelope),
        ]
        return {"envelope": envelope, "results": [r for r in results if not r.get("skipped")]}

    def dispatch_heartbeat(self, status_payload: Dict[str, Any], *, camera_id: Optional[str] = None) -> Dict[str, Any]:
        envelope = self.build_envelope(
            {
                "event_code": "system_heartbeat",
                "rule_id": "system",
                "rule_type": "heartbeat",
                "state": "heartbeat",
                "payload": status_payload,
            },
            camera_id=camera_id,
        )
        results = [
            self._send_webhook(envelope),
            self._send_mqtt(envelope, subtopic="heartbeat"),
        ]
        return {"envelope": envelope, "results": [r for r in results if not r.get("skipped")]}

    def send_test_signal(self, event_code: str = "test_signal") -> Dict[str, Any]:
        """同步发送一条联调测试信号，供前端交付页「发送测试信号」按钮使用。"""
        test_event = {
            "event_code": event_code,
            "rule_id": "test_rule",
            "rule_type": "connectivity_test",
            "state": "triggered",
            "region_id": "test_region",
            "class_name": "test_object",
            "payload": {"message": "CV Auto Trainer 外部系统联调测试信号"},
        }
        return self.dispatch_event(test_event)
