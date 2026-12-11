# 算法工程包：task-retain-01

## 内容说明

- `pipeline.json`：编译后的算法流水线配置（含规则引擎、时序窗口）
- `manifest.json`：bundle 文件清单与产物映射
- `sample_input.json`：示例 observation frame 输入
- `sample_output.json`：随包 runtime 生成的示例输出
- `run_pipeline.py`：离线 JSON/JSONL 帧数据规则推演入口
- `run_video.py`：单路视频/RTSP 离线标注推理脚本
- `serve_runtime.py`：7×24 边缘视频流推理与外部信号网关微服务（支持 RTSP 断线重连、多路摄像头、Webhook / MQTT / Modbus TCP、REST `/status` `/health` `/stream.mjpeg` `/infer/image` 与 `hard_samples/` 难例自动收集）
- `INTEGRATION_API.md`：给外部业务系统/甲方开发的标准接口对接说明书
- `cameras.example.json`：多路摄像头（多鹤位）配置模板
- `Dockerfile.runtime` / `start_runtime.sh` / `start_runtime.bat`：一键部署启动脚本
- `pipeline/`：随包导出的完整 runtime 实现（含规则引擎与工业信号分发器）

## 使用方式

支持以下输入形式：
- 单个 JSON 文件：兼容 `{"observation_frames": [...]}` 或直接传 frame 列表
- 单个 JSONL 文件：每行一个 frame JSON 对象
- 本地目录：按文件名顺序聚合目录内的 JSON / JSONL 文件

业务示例：仓位占用、区域持续出现、滞留检测等规则型算法。

`python run_pipeline.py --input sample_input.json --output output.json`
`python run_pipeline.py --input sample_input.jsonl --output output.json`
`python run_pipeline.py --input ./input_frames --output output.json`

### 端到端视频 / 摄像头 / RTSP 推理（推荐现场部署）

`python run_video.py --source test.mp4 --output annotated.mp4 --events-out events.json`
`python run_video.py --source rtsp://user:pass@ip:554/stream --events-out events.json --show`

## 输出说明

- `frame_count`：本次处理的 frame 数量
- `track_states`：最终跟踪状态快照
- `events`：命中的业务事件列表

## 关联产物

- `best.pt` -> `C:\Users\33537\AppData\Local\Temp\pytest-of-33537\pytest-24\test_model_retention_and_full_0\ws\model_archive\task-retain-01\v1\best.pt`
