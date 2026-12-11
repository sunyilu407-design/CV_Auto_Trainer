# 外部系统接口对接说明书（任务 `task-retain-01`）

> **算法简介**：当「加油枪/鹤管(fuel_nozzle)」检测到「油罐车仓口(tank_compartment)」满足「重叠/插入」持续 3 秒 → 触发「加油枪正常插入仓位确认」（连续 2 帧防抖，冷却 15 秒）；当「加油枪/鹤管(fuel_nozzle)」缺少满足「重叠/插入」的「油罐车仓口(tank_compartment)」持续 3 秒 → 触发「加油枪未正常插入仓位告警」（连续 2 帧防抖，冷却 30 秒）

本文档随算法工程包自动生成，可直接交给发油控制系统、安防平台、MES 或 PLC/DCS 集成开发人员使用。

---

## 1. 快速启动边缘视觉微服务

```bash
pip install -r requirements_runtime.txt
# 单路 RTSP 摄像头或本地视频启动（默认监听 8080 端口）
python serve_runtime.py --source rtsp://user:pass@192.168.1.10:554/stream --camera-id bay_01 --port 8080
# 多路鹤位共享同一模型权重
python serve_runtime.py --cameras cameras.example.json --port 8080
```

---

## 2. 本算法输出的事件码清单（`event_code`）

| `event_code` | 算子类型 | 业务含义 | `state` 取值 |
| :--- | :--- | :--- | :--- |
| `nozzle_inserted_confirmed` | `co_occurrence_absence` | 当「fuel_nozzle」检测到「tank_compartment」满足「重叠/插入」持续 3 秒 → 触发「加油枪正常插入仓位确认」（连续 2 帧防抖，冷却 15 秒） | `triggered` / `recovered` |
| `nozzle_not_inserted_alert` | `co_occurrence_absence` | 当「fuel_nozzle」缺少满足「重叠/插入」的「tank_compartment」持续 3 秒 → 触发「加油枪未正常插入仓位告警」（连续 2 帧防抖，冷却 30 秒） | `triggered` / `recovered` |
| `camera_offline` | `system` | RTSP 视频流中断/摄像头离线 | `triggered` |
| `system_heartbeat` | `heartbeat` | 服务在线健康心跳 | `heartbeat` |

> **联锁安全说明**：`state = "triggered"` 表示违规/事件触发（外部系统执行报警、禁止发油或停泵）；`state = "recovered"` 表示现场已整改恢复合规（外部系统可据此自动解除联锁）。

---

## 3. 对接方式一：HTTP Webhook 主动推送（推荐）

当规则触发或恢复时，视觉服务会向 `pipeline.json -> signal_config.webhook.url` 发送 `POST` 请求（`Content-Type: application/json`，若配置了 `secret` 则附带 `X-Signature-256` HMAC 签名）：

```json
{
  "event_id": "evt_9a8b7c6d5e4f",
  "task_id": "task-retain-01",
  "camera_id": "bay_05",
  "event_code": "nozzle_inserted_confirmed",
  "state": "triggered",
  "severity": "alert",
  "timestamp_ms": 1733904000000,
  "timestamp_iso": "2026-12-11T08:00:00+00:00",
  "region_id": "primary_region",
  "class_name": "fuel_nozzle",
  "payload": {
    "duration_seconds": 3
  },
  "snapshot_base64": "<可选告警抓拍图 Base64>"
}
```

### 接收端 Python (FastAPI) 示例
```python
from fastapi import FastAPI, Request

app = FastAPI()

@app.post('/vision/webhook')
async def on_vision_event(req: Request):
    data = await req.json()
    if data['state'] == 'triggered':
        print('触发告警/联锁:', data['camera_id'], data['event_code'])
    elif data['state'] == 'recovered':
        print('恢复合规/解除限制:', data['camera_id'], data['event_code'])
    return {'ok': True}
```

---

## 4. 对接方式二：REST API 实时状态拉取与画面嵌入

- **发油前实时合规查验**：`GET http://<边缘IP>:8080/status` → 返回 `{"compliant": true/false, "active_alerts": [...]}`
- **服务与摄像头探活**：`GET http://<边缘IP>:8080/health` → 返回各路摄像头在线状态、FPS 与难例收集数量
- **实时叠加画面流（大屏直接嵌入）**：`<img src="http://<边缘IP>:8080/stream.mjpeg?camera_id=bay_01" />`
- **单张抓拍图同步判定**：`curl -X POST -F "file=@test.jpg" http://<边缘IP>:8080/infer/image`
- **热更新规则（无需重启）**：`curl -X POST http://<边缘IP>:8080/reload-rules`

---

## 5. 对接方式三：MQTT & Modbus TCP（PLC / 声光报警器直连）

- **MQTT 主题**：`cv_auto_trainer/<camera_id>/events` 与 `/heartbeat`
- **Modbus TCP**：目标 `127.0.0.1:502`（支持零依赖 FC05 写线圈 / FC06 写寄存器）

---

## 6. 现场难例自动回流闭环（模型越用越准）

运行时会自动将置信度落在 `0.25 ~ 0.45` 的低置信度帧及告警原图保存到 `hard_samples/`。
现场运行一段时间后，打开 CV Auto Trainer 顶部 **「我的任务」** → 找到当前项目 → 点击 **「回流难例增量微调」**，直接拖入 `hard_samples/` 文件夹即可用留存权重自动预标注并微调出下一版本模型。

