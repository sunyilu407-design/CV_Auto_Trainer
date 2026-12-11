from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from pipeline.runtime_session import RuntimeSession
from pipeline.signal_dispatcher import build_default_signal_config


def _region_center(region: Dict[str, Any], fallback_x: float = 0.5) -> List[float]:
    bbox = region.get("bbox_xywhn") or [fallback_x, 0.5, 0.2, 0.2]
    if len(bbox) < 4:
        return [fallback_x, 0.5, 0.2, 0.2]
    return [float(bbox[0]), float(bbox[1]), 0.12, 0.18]


def _outside_left_bbox(region: Dict[str, Any]) -> List[float]:
    bbox = region.get("bbox_xywhn") or [0.5, 0.5, 0.2, 0.2]
    left = float(bbox[0]) - float(bbox[2]) / 2
    x = max(0.05, left - 0.12)
    return [x, float(bbox[1]), 0.12, 0.18]


def _outside_right_bbox(region: Dict[str, Any]) -> List[float]:
    bbox = region.get("bbox_xywhn") or [0.5, 0.5, 0.2, 0.2]
    right = float(bbox[0]) + float(bbox[2]) / 2
    x = min(0.95, right + 0.12)
    return [x, float(bbox[1]), 0.12, 0.18]


def _primary_target_class(pipeline_config: Dict[str, Any]) -> str:
    detectors = pipeline_config.get("detectors", [])
    if detectors and detectors[0].get("target_classes"):
        return detectors[0]["target_classes"][0]
    rules = pipeline_config.get("rules", [])
    if rules and rules[0].get("target_class"):
        return rules[0]["target_class"]
    return "target"


def _required_duration_ms(pipeline_config: Dict[str, Any]) -> int:
    duration_values = []
    for rule in pipeline_config.get("rules", []):
        if rule.get("duration_ms") is not None:
            duration_values.append(int(rule.get("duration_ms", 0)))
        elif rule.get("duration_seconds") is not None:
            duration_values.append(int(rule.get("duration_seconds", 0)) * 1000)
    return max(duration_values + [2000])


def _build_sample_frames(pipeline_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    regions = {
        region.get("region_id"): region
        for region in pipeline_config.get("regions", [])
        if region.get("region_id")
    }
    rules = pipeline_config.get("rules", [])
    target_class = _primary_target_class(pipeline_config)
    duration_ms = _required_duration_ms(pipeline_config)
    transition_rule = next(
        (rule for rule in rules if rule.get("rule_type") == "cross_region_transition"),
        None,
    )

    if transition_rule:
        from_region = regions.get(transition_rule.get("from_region_id"), {})
        to_region = regions.get(transition_rule.get("to_region_id"), {})
        return [
            {
                "frame_index": 1,
                "timestamp_ms": 0,
                "detections": [{"class_name": target_class, "bbox_xywhn": _outside_left_bbox(from_region), "confidence": 0.95}],
            },
            {
                "frame_index": 2,
                "timestamp_ms": 1000,
                "detections": [{"class_name": target_class, "bbox_xywhn": _region_center(from_region, 0.35), "confidence": 0.94}],
            },
            {
                "frame_index": 3,
                "timestamp_ms": max(1000 + duration_ms + 500, 2500),
                "detections": [{"class_name": target_class, "bbox_xywhn": _region_center(from_region, 0.35), "confidence": 0.93}],
            },
            {
                "frame_index": 4,
                "timestamp_ms": max(1000 + duration_ms + 1500, 3500),
                "detections": [{"class_name": target_class, "bbox_xywhn": _region_center(to_region, 0.65), "confidence": 0.92}],
            },
            {
                "frame_index": 5,
                "timestamp_ms": max(1000 + duration_ms + 2500, 4500),
                "detections": [{"class_name": target_class, "bbox_xywhn": _outside_right_bbox(to_region or from_region), "confidence": 0.91}],
            },
        ]

    primary_region = regions.get(rules[0].get("region_id"), {}) if rules else {}
    return [
        {
            "frame_index": 1,
            "timestamp_ms": 0,
            "detections": [{"class_name": target_class, "bbox_xywhn": _outside_left_bbox(primary_region), "confidence": 0.95}],
        },
        {
            "frame_index": 2,
            "timestamp_ms": 1000,
            "detections": [{"class_name": target_class, "bbox_xywhn": _region_center(primary_region), "confidence": 0.94}],
        },
        {
            "frame_index": 3,
            "timestamp_ms": 1000 + duration_ms + 500,
            "detections": [{"class_name": target_class, "bbox_xywhn": _region_center(primary_region), "confidence": 0.93}],
        },
        {
            "frame_index": 4,
            "timestamp_ms": 1000 + duration_ms + 1500,
            "detections": [{"class_name": target_class, "bbox_xywhn": _outside_right_bbox(primary_region), "confidence": 0.92}],
        },
    ]


def _run_sample_output(pipeline_config: Dict[str, Any], sample_frames: List[Dict[str, Any]]) -> Dict[str, Any]:
    session = RuntimeSession(pipeline_config)
    events: List[Dict[str, Any]] = []
    track_states: List[Dict[str, Any]] = []
    for frame in sample_frames:
        result = session.process_frame(frame)
        track_states = result.get("track_states", [])
        events.extend(result.get("events", []))
    return {
        "observation_frames": sample_frames,
        "track_states": track_states,
        "events": events,
    }


def _process_multi_model_artifacts(
    artifacts: Dict[str, Any],
    pipeline_config: Dict[str, Any],
    output_dir: Path,
) -> tuple[Dict[str, Any], List[str], List[Dict[str, Any]]]:
    """
    从 artifacts 中提取 __multi_model__ 字段，把每个模型的权重复制到
    bundle 的 models/<step_id>/ 子目录下，并在 pipeline_config 的 model_pipeline
    中补全 bundle_weight_path 字段。

    返回:
        - 更新后的 pipeline_config
        - 拷贝进 bundle 的文件相对路径列表
        - 模型清单（供 manifest.json 使用）
    """
    multi_model = artifacts.get("__multi_model__") or {}
    copied_files: List[str] = []
    model_manifest: List[Dict[str, Any]] = []

    if not multi_model:
        return pipeline_config, copied_files, model_manifest

    # 建立 step_id → pipeline step 的引用，便于回写 bundle_weight_path
    pipeline = dict(pipeline_config)
    model_pipeline = [dict(step) for step in pipeline.get("model_pipeline", [])]
    step_id_to_step = {step.get("step_id"): step for step in model_pipeline}

    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for step_id, record in multi_model.items():
        step_dir = models_dir / str(step_id)
        step_dir.mkdir(parents=True, exist_ok=True)

        entry: Dict[str, Any] = {
            "step_id": step_id,
            "role": record.get("role"),
            "model_id": record.get("model_id"),
            "source": record.get("source"),
            "files": [],
        }

        if record.get("source") == "reuse":
            weight_src = record.get("weight_path")
            if weight_src and Path(weight_src).exists():
                weight_dst = step_dir / "best.pt"
                shutil.copyfile(weight_src, weight_dst)
                rel = f"models/{step_id}/best.pt"
                copied_files.append(rel)
                entry["files"].append(rel)
                if step_id in step_id_to_step:
                    step_id_to_step[step_id]["bundle_weight_path"] = rel
            entry["cache_id"] = record.get("cache_id")
        elif record.get("source") == "trained":
            step_artifacts = record.get("artifacts") or {}
            for fname, src_path in step_artifacts.items():
                if not src_path or not Path(src_path).exists():
                    continue
                dst_path = step_dir / Path(fname).name
                try:
                    shutil.copyfile(src_path, dst_path)
                    rel = f"models/{step_id}/{Path(fname).name}"
                    copied_files.append(rel)
                    entry["files"].append(rel)
                    # best.pt 写入 pipeline step
                    if fname == "best.pt" and step_id in step_id_to_step:
                        step_id_to_step[step_id]["bundle_weight_path"] = rel
                except OSError:
                    continue
        elif record.get("source") == "builtin":
            # OCR 等内置模型无需权重文件，只记录元数据
            pass

        model_manifest.append(entry)

    if model_pipeline:
        pipeline["model_pipeline"] = model_pipeline

    return pipeline, copied_files, model_manifest


def _copy_runtime_modules(output_dir: Path) -> List[str]:
    source_dir = Path(__file__).resolve().parent
    bundle_pipeline_dir = output_dir / "pipeline"
    bundle_pipeline_dir.mkdir(parents=True, exist_ok=True)

    copied_files = []
    for name in [
        "__init__.py",
        "frame_adapter.py",
        "tracking_runtime.py",
        "event_engine.py",
        "runtime_session.py",
        "ocr_runtime.py",
        "signal_dispatcher.py",
        "edge_runtime_server.py",
    ]:
        source_path = source_dir / name
        if not source_path.exists():
            continue
        target_path = bundle_pipeline_dir / name
        shutil.copyfile(source_path, target_path)
        copied_files.append(f"pipeline/{name}")

    runtime_support = "\n".join(
        [
            "from pipeline.frame_adapter import normalize_observation_frames",
            "from pipeline.runtime_session import RuntimeSession",
            "from pipeline.signal_dispatcher import SignalDispatcher",
            "",
            "__all__ = ['RuntimeSession', 'SignalDispatcher', 'normalize_observation_frames']",
        ]
    )
    runtime_support_path = output_dir / "runtime_support.py"
    runtime_support_path.write_text(runtime_support + "\n", encoding="utf-8")
    copied_files.append("runtime_support.py")
    return copied_files


def _build_readme(
    task_id: str,
    artifacts: Dict[str, Any],
    model_manifest: List[Dict[str, Any]] | None = None,
) -> str:
    lines = [
        f"# 算法工程包：{task_id}",
        "",
        "## 内容说明",
        "",
        "- `pipeline.json`：编译后的算法流水线配置（含规则引擎、时序窗口）",
        "- `manifest.json`：bundle 文件清单与产物映射",
        "- `sample_input.json`：示例 observation frame 输入",
        "- `sample_output.json`：随包 runtime 生成的示例输出",
        "- `run_pipeline.py`：离线 JSON/JSONL 帧数据规则推演入口",
        "- `run_video.py`：单路视频/RTSP 离线标注推理脚本",
        "- `serve_runtime.py`：7×24 边缘视频流推理与外部信号网关微服务（支持 RTSP 断线重连、多路摄像头、Webhook / MQTT / Modbus TCP、REST `/status` `/health` `/stream.mjpeg` `/infer/image` 与 `hard_samples/` 难例自动收集）",
        "- `INTEGRATION_API.md`：给外部业务系统/甲方开发的标准接口对接说明书",
        "- `cameras.example.json`：多路摄像头（多鹤位）配置模板",
        "- `Dockerfile.runtime` / `start_runtime.sh` / `start_runtime.bat`：一键部署启动脚本",
        "- `pipeline/`：随包导出的完整 runtime 实现（含规则引擎与工业信号分发器）",
    ]

    # 检查是否有 OCR 步骤
    has_ocr = False
    if artifacts:
        multi = artifacts.get("__multi_model__") or {}
        for record in multi.values():
            if record.get("role") == "ocr" or record.get("source") == "builtin":
                has_ocr = True
                break

    if has_ocr:
        lines.append("- `pipeline/ocr_runtime.py`：文字识别运行时（EasyOCR，零训练开销）")
        lines.append("")
        lines.append("## OCR 依赖说明")
        lines.append("")
        lines.append("本算法方案包含文字识别（OCR）步骤，首次运行时会自动下载 EasyOCR 模型文件。")
        lines.append("如需预装，可执行：")
        lines.append("```bash")
        lines.append("python -c \"from pipeline.ocr_runtime import _get_reader; _get_reader(['ch_sim', 'en'])\"")
        lines.append("```")

    if model_manifest:
        lines.append("- `models/`：各阶段训练/复用的权重文件（按 step_id 分子目录）")

    lines.extend([
        "",
        "## 使用方式",
        "",
        "支持以下输入形式：",
        "- 单个 JSON 文件：兼容 `{\"observation_frames\": [...]}` 或直接传 frame 列表",
        "- 单个 JSONL 文件：每行一个 frame JSON 对象",
        "- 本地目录：按文件名顺序聚合目录内的 JSON / JSONL 文件",
        "",
        "业务示例：仓位占用、区域持续出现、滞留检测等规则型算法。",
        "",
        "`python run_pipeline.py --input sample_input.json --output output.json`",
        "`python run_pipeline.py --input sample_input.jsonl --output output.json`",
        "`python run_pipeline.py --input ./input_frames --output output.json`",
        "",
        "### 端到端视频 / 摄像头 / RTSP 推理（推荐现场部署）",
        "",
        "`python run_video.py --source test.mp4 --output annotated.mp4 --events-out events.json`",
        "`python run_video.py --source rtsp://user:pass@ip:554/stream --events-out events.json --show`",
        "",
        "## 输出说明",
        "",
        "- `frame_count`：本次处理的 frame 数量",
        "- `track_states`：最终跟踪状态快照",
        "- `events`：命中的业务事件列表",
        "",
    ])

    if model_manifest:
        lines.append("## 多模型流水线")
        lines.append("")
        lines.append("本方案由多个模型协同工作，权重文件位于 `models/` 下：")
        lines.append("")
        for entry in model_manifest:
            role = entry.get("role", "?")
            step_id = entry.get("step_id", "?")
            model_id = entry.get("model_id", "?")
            source = entry.get("source", "?")
            source_label = {
                "trained": "本次训练",
                "reuse": "复用已有模型",
                "failed": "训练失败",
            }.get(source, source)
            lines.append(f"- **{role}** (`{step_id}`) · 模型 `{model_id}` · 来源：{source_label}")
            for f in entry.get("files") or []:
                lines.append(f"  - `{f}`")
        lines.append("")
        lines.append("每个模型的 `best.pt` 路径已写入 `pipeline.json` 的 `model_pipeline[*].bundle_weight_path`，")
        lines.append("你的推理程序可直接按 step_id 查找对应权重。")
        lines.append("")

    lines.append("## 关联产物")
    lines.append("")
    lines.extend([f"- `{name}` -> `{path}`" for name, path in artifacts.items()])
    return "\n".join(lines)


def _build_entrypoint_script() -> str:
    return "\n".join(
        [
            "import argparse",
            "import json",
            "from pathlib import Path",
            "",
            "from runtime_support import RuntimeSession, normalize_observation_frames",
            "",
            "CONFIG_PATH = Path(__file__).with_name('pipeline.json')",
            "DEFAULT_INPUT_PATH = Path(__file__).with_name('sample_input.json')",
            "DEFAULT_OUTPUT_PATH = Path(__file__).with_name('sample_output.json')",
            "",
            "def _load_json_file(path: Path):",
            "    payload = json.loads(path.read_text(encoding='utf-8'))",
            "    if isinstance(payload, dict):",
            "        return payload.get('observation_frames', [])",
            "    if isinstance(payload, list):",
            "        return payload",
            "    raise ValueError(f'Unsupported JSON payload: {path}')",
            "",
            "def _load_jsonl_file(path: Path):",
            "    frames = []",
            "    for line in path.read_text(encoding='utf-8').splitlines():",
            "        line = line.strip()",
            "        if not line:",
            "            continue",
            "        frames.append(json.loads(line))",
            "    return frames",
            "",
            "def _load_input_frames(path: Path):",
            "    if path.is_dir():",
            "        frames = []",
            "        for child in sorted(path.iterdir(), key=lambda item: item.name):",
            "            suffix = child.suffix.lower()",
            "            if suffix == '.json':",
            "                frames.extend(_load_json_file(child))",
            "            elif suffix == '.jsonl':",
            "                frames.extend(_load_jsonl_file(child))",
            "        return frames",
            "    suffix = path.suffix.lower()",
            "    if suffix == '.json':",
            "        return _load_json_file(path)",
            "    if suffix == '.jsonl':",
            "        return _load_jsonl_file(path)",
            "    raise ValueError(f'Unsupported input path: {path}')",
            "",
            "def main():",
            "    parser = argparse.ArgumentParser(description='Run exported algorithm package')",
            "    parser.add_argument('--input', default=str(DEFAULT_INPUT_PATH), help='path to json/jsonl/directory input')",
            "    parser.add_argument('--output', default=str(DEFAULT_OUTPUT_PATH), help='path to write runtime output json')",
            "    args = parser.parse_args()",
            "",
            "    pipeline = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))",
            "    frames = normalize_observation_frames(_load_input_frames(Path(args.input)))",
            "    session = RuntimeSession(pipeline)",
            "    events = []",
            "    track_states = []",
            "    for frame in frames:",
            "        result = session.process_frame(frame)",
            "        track_states = result.get('track_states', [])",
            "        events.extend(result.get('events', []))",
            "",
            "    output_payload = {",
            "        'metadata': pipeline.get('metadata', {}),",
            "        'frame_count': len(frames),",
            "        'track_states': track_states,",
            "        'events': events,",
            "    }",
            "    Path(args.output).write_text(json.dumps(output_payload, ensure_ascii=False, indent=2), encoding='utf-8')",
            "    print(f\"Generated {len(events)} events -> {args.output}\")",
            "",
            "if __name__ == '__main__':",
            "    main()",
        ]
    )


def _build_video_entrypoint_script() -> str:
    """生成可直接读取本地视频/摄像头/RTSP -> 加载 best.pt -> 驱动 RuntimeSession -> 输出标注视频与事件 JSON 的脚本。"""
    return "\n".join(
        [
            "import argparse",
            "import json",
            "from pathlib import Path",
            "",
            "import cv2",
            "import numpy as np",
            "from ultralytics import YOLO",
            "",
            "from runtime_support import RuntimeSession",
            "",
            "CONFIG_PATH = Path(__file__).with_name('pipeline.json')",
            "",
            "def _find_default_weights(pipeline: dict) -> str:",
            "    base_dir = Path(__file__).resolve().parent",
            "    for step in pipeline.get('model_pipeline', []):",
            "        rel = step.get('bundle_weight_path')",
            "        if rel and (base_dir / rel).exists():",
            "            return str(base_dir / rel)",
            "    for cand in sorted(base_dir.glob('models/**/best.pt')):",
            "        return str(cand)",
            "    direct = base_dir / 'best.pt'",
            "    if direct.exists():",
            "        return str(direct)",
            "    return pipeline.get('training_recommendation', {}).get('recommended_model', 'yolo11s.pt')",
            "",
            "def _draw_overlays(frame, pipeline: dict, events: list):",
            "    h, w = frame.shape[:2]",
            "    for idx, region in enumerate(pipeline.get('regions', []) or []):",
            "        color = [(239, 114, 10), (16, 185, 129), (11, 158, 245), (246, 92, 139)][idx % 4]",
            "        name = str(region.get('name') or region.get('region_id') or 'ROI')",
            "        points = region.get('points')",
            "        if isinstance(points, list) and len(points) >= 3:",
            "            pts = np.array([[int(float(p[0]) * w), int(float(p[1]) * h)] for p in points], dtype=np.int32)",
            "            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)",
            "            cv2.putText(frame, name, (int(pts[0][0]), max(int(pts[0][1]) - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)",
            "        elif region.get('bbox_xywhn') and len(region['bbox_xywhn']) >= 4:",
            "            cx, cy, rw, rh = [float(v) for v in region['bbox_xywhn'][:4]]",
            "            x1, y1 = int((cx - rw / 2) * w), int((cy - rh / 2) * h)",
            "            x2, y2 = int((cx + rw / 2) * w), int((cy + rh / 2) * h)",
            "            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)",
            "            cv2.putText(frame, name, (x1 + 4, max(y1 + 18, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)",
            "    for line in pipeline.get('lines', []) or []:",
            "        pts = line.get('points')",
            "        if isinstance(pts, list) and len(pts) >= 2:",
            "            p1 = (int(float(pts[0][0]) * w), int(float(pts[0][1]) * h))",
            "            p2 = (int(float(pts[1][0]) * w), int(float(pts[1][1]) * h))",
            "            cv2.line(frame, p1, p2, (0, 0, 255), 3)",
            "    if events:",
            "        banner_h = min(28 * len(events) + 12, max(60, h // 4))",
            "        overlay = frame.copy()",
            "        cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 24, 185), -1)",
            "        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)",
            "        for i, ev in enumerate(events[:4]):",
            "            txt = f\"ALERT: {ev.get('event_code')} ({ev.get('class_name') or '-' })\"",
            "            cv2.putText(frame, txt, (12, 22 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)",
            "",
            "def main():",
            "    parser = argparse.ArgumentParser(description='End-to-end video inference + rule engine runner')",
            "    parser.add_argument('--source', required=True, help='video path, RTSP url, or webcam index (e.g. 0)')",
            "    parser.add_argument('--weights', default='', help='path to best.pt (auto-detected if omitted)')",
            "    parser.add_argument('--output', default='', help='optional annotated output video path (.mp4)')",
            "    parser.add_argument('--events-out', default='events.json', help='output JSON path for triggered rule events')",
            "    parser.add_argument('--conf', type=float, default=0.25)",
            "    parser.add_argument('--iou', type=float, default=0.45)",
            "    parser.add_argument('--frame-step', type=int, default=1, help='process every N-th frame')",
            "    parser.add_argument('--show', action='store_true', help='display live preview window')",
            "    args = parser.parse_args()",
            "",
            "    pipeline = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))",
            "    weights_path = args.weights or _find_default_weights(pipeline)",
            "    print(f'Loading YOLO weights: {weights_path}')",
            "    model = YOLO(weights_path)",
            "    session = RuntimeSession(pipeline)",
            "",
            "    source = int(args.source) if args.source.isdigit() else args.source",
            "    cap = cv2.VideoCapture(source)",
            "    if not cap.isOpened():",
            "        raise RuntimeError(f'Cannot open video source: {args.source}')",
            "",
            "    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0",
            "    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))",
            "    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))",
            "    writer = None",
            "    if args.output:",
            "        fourcc = cv2.VideoWriter_fourcc(*'mp4v')",
            "        writer = cv2.VideoWriter(args.output, fourcc, fps / max(1, args.frame_step), (width, height))",
            "",
            "    all_events = []",
            "    frame_idx = 0",
            "    processed = 0",
            "    try:",
            "        while True:",
            "            ret, frame = cap.read()",
            "            if not ret:",
            "                break",
            "            frame_idx += 1",
            "            if args.frame_step > 1 and (frame_idx - 1) % args.frame_step != 0:",
            "                continue",
            "            processed += 1",
            "            ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC) or ((frame_idx / fps) * 1000))",
            "            h, w = frame.shape[:2]",
            "            detections = []",
            "            preds = model.predict(source=frame, conf=args.conf, iou=args.iou, verbose=False)",
            "            for r in preds:",
            "                if r.boxes is None:",
            "                    continue",
            "                for box in r.boxes:",
            "                    cls_id = int(box.cls[0])",
            "                    conf_val = float(box.conf[0])",
            "                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)",
            "                    label = model.names.get(cls_id, f'class_{cls_id}') if isinstance(model.names, dict) else str(cls_id)",
            "                    detections.append({",
            "                        'class_name': label,",
            "                        'confidence': round(conf_val, 4),",
            "                        'bbox_xywhn': [round(((x1 + x2) / 2.0) / w, 4), round(((y1 + y2) / 2.0) / h, 4), round(max(x2 - x1, 1) / w, 4), round(max(y2 - y1, 1) / h, 4)],",
            "                    })",
            "                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)",
            "                    cv2.putText(frame, f'{label} {conf_val:.2f}', (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)",
            "            res = session.process_frame({'frame_index': processed, 'timestamp_ms': ts_ms, 'detections': detections})",
            "            frame_events = res.get('events', [])",
            "            if frame_events:",
            "                all_events.extend(frame_events)",
            "                for ev in frame_events:",
            "                    print(f'[ALERT {ts_ms/1000:.1f}s] {ev.get(\"event_code\")} -> {ev.get(\"payload\")}')",
            "            _draw_overlays(frame, pipeline, frame_events)",
            "            if writer is not None:",
            "                writer.write(frame)",
            "            if args.show:",
            "                cv2.imshow('CV Auto Trainer Runtime', frame)",
            "                if cv2.waitKey(1) & 0xFF == ord('q'):",
            "                    break",
            "    finally:",
            "        cap.release()",
            "        if writer is not None:",
            "            writer.release()",
            "        if args.show:",
            "            cv2.destroyAllWindows()",
            "",
            "    Path(args.events_out).write_text(json.dumps({'frame_count': processed, 'events': all_events}, ensure_ascii=False, indent=2), encoding='utf-8')",
            "    print(f'Done: processed {processed} frames, triggered {len(all_events)} events -> {args.events_out}')",
            "",
            "if __name__ == '__main__':",
            "    main()",
        ]
    )


def _build_serve_runtime_script() -> str:
    return "\n".join(
        [
            "from pipeline.edge_runtime_server import main",
            "",
            "if __name__ == '__main__':",
            "    main()",
        ]
    )


def _build_integration_api_doc(task_id: str, pipeline_config: Dict[str, Any]) -> str:
    rules = pipeline_config.get("rules", []) or []
    regions = pipeline_config.get("regions", []) or []
    signal_cfg = {**build_default_signal_config(), **(pipeline_config.get("signal_config") or {})}
    summary = (pipeline_config.get("metadata") or {}).get("summary") or f"视觉算法服务 ({task_id})"

    event_rows = []
    for r in rules:
        event_rows.append(
            f"| `{r.get('event_code', '-')}` | `{r.get('rule_type', '-')}` | {r.get('description_zh') or r.get('name') or '-'} | `triggered` / `recovered` |"
        )
    if not event_rows:
        event_rows.append("| `custom_event_detected` | `region_presence_duration` | 业务规则事件 | `triggered` / `recovered` |")
    event_rows.append("| `camera_offline` | `system` | RTSP 视频流中断/摄像头离线 | `triggered` |")
    event_rows.append("| `system_heartbeat` | `heartbeat` | 服务在线健康心跳 | `heartbeat` |")

    sample_code = rules[0].get("event_code", "missing_wheel_chock") if rules else "missing_wheel_chock"
    sample_cls = rules[0].get("target_class", "tire") if rules else "tire"
    sample_region = regions[0].get("region_id", "primary_region") if regions else "primary_region"
    mb_mappings = (signal_cfg.get("modbus_tcp") or {}).get("mappings") or []

    lines = [
        f"# 外部系统接口对接说明书（任务 `{task_id}`）",
        "",
        f"> **算法简介**：{summary}",
        "",
        "本文档随算法工程包自动生成，可直接交给发油控制系统、安防平台、MES 或 PLC/DCS 集成开发人员使用。",
        "",
        "---",
        "",
        "## 1. 快速启动边缘视觉微服务",
        "",
        "```bash",
        "pip install -r requirements_runtime.txt",
        "# 单路 RTSP 摄像头或本地视频启动（默认监听 8080 端口）",
        "python serve_runtime.py --source rtsp://user:pass@192.168.1.10:554/stream --camera-id bay_01 --port 8080",
        "# 多路鹤位共享同一模型权重",
        "python serve_runtime.py --cameras cameras.example.json --port 8080",
        "```",
        "",
        "---",
        "",
        "## 2. 本算法输出的事件码清单（`event_code`）",
        "",
        "| `event_code` | 算子类型 | 业务含义 | `state` 取值 |",
        "| :--- | :--- | :--- | :--- |",
        *event_rows,
        "",
        "> **联锁安全说明**：`state = \"triggered\"` 表示违规/事件触发（外部系统执行报警、禁止发油或停泵）；`state = \"recovered\"` 表示现场已整改恢复合规（外部系统可据此自动解除联锁）。",
        "",
        "---",
        "",
        "## 3. 对接方式一：HTTP Webhook 主动推送（推荐）",
        "",
        "当规则触发或恢复时，视觉服务会向 `pipeline.json -> signal_config.webhook.url` 发送 `POST` 请求（`Content-Type: application/json`，若配置了 `secret` 则附带 `X-Signature-256` HMAC 签名）：",
        "",
        "```json",
        json.dumps(
            {
                "event_id": "evt_9a8b7c6d5e4f",
                "task_id": task_id,
                "camera_id": signal_cfg.get("camera_id", "cam_01"),
                "event_code": sample_code,
                "state": "triggered",
                "severity": "alert",
                "timestamp_ms": 1733904000000,
                "timestamp_iso": "2026-12-11T08:00:00+00:00",
                "region_id": sample_region,
                "class_name": sample_cls,
                "payload": {"duration_seconds": 3},
                "snapshot_base64": "<可选告警抓拍图 Base64>",
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        "### 接收端 Python (FastAPI) 示例",
        "```python",
        "from fastapi import FastAPI, Request",
        "",
        "app = FastAPI()",
        "",
        "@app.post('/vision/webhook')",
        "async def on_vision_event(req: Request):",
        "    data = await req.json()",
        "    if data['state'] == 'triggered':",
        "        print('触发告警/联锁:', data['camera_id'], data['event_code'])",
        "    elif data['state'] == 'recovered':",
        "        print('恢复合规/解除限制:', data['camera_id'], data['event_code'])",
        "    return {'ok': True}",
        "```",
        "",
        "---",
        "",
        "## 4. 对接方式二：REST API 实时状态拉取与画面嵌入",
        "",
        "- **发油前实时合规查验**：`GET http://<边缘IP>:8080/status` → 返回 `{\"compliant\": true/false, \"active_alerts\": [...]}`",
        "- **服务与摄像头探活**：`GET http://<边缘IP>:8080/health` → 返回各路摄像头在线状态、FPS 与难例收集数量",
        "- **实时叠加画面流（大屏直接嵌入）**：`<img src=\"http://<边缘IP>:8080/stream.mjpeg?camera_id=bay_01\" />`",
        "- **单张抓拍图同步判定**：`curl -X POST -F \"file=@test.jpg\" http://<边缘IP>:8080/infer/image`",
        "- **热更新规则（无需重启）**：`curl -X POST http://<边缘IP>:8080/reload-rules`",
        "",
        "---",
        "",
        "## 5. 对接方式三：MQTT & Modbus TCP（PLC / 声光报警器直连）",
        "",
        f"- **MQTT 主题**：`{(signal_cfg.get('mqtt') or {}).get('topic_prefix', 'cv_auto_trainer')}/<camera_id>/events` 与 `/heartbeat`",
        f"- **Modbus TCP**：目标 `{(signal_cfg.get('modbus_tcp') or {}).get('host', '127.0.0.1')}:{(signal_cfg.get('modbus_tcp') or {}).get('port', 502)}`（支持零依赖 FC05 写线圈 / FC06 写寄存器）",
    ]
    if mb_mappings:
        lines.append("")
        lines.append("| `event_code` | 类型 | 寄存器/线圈地址 | 触发写入值 | 恢复写入值 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for m in mb_mappings:
            lines.append(
                f"| `{m.get('event_code')}` | `{m.get('function', 'coil')}` | `{m.get('address', 0)}` | `{m.get('trigger_value', 1)}` | `{m.get('recover_value', 0)}` |"
            )

    hs = signal_cfg.get("hard_samples") or {}
    lines.extend([
        "",
        "---",
        "",
        "## 6. 现场难例自动回流闭环（模型越用越准）",
        "",
        f"运行时会自动将置信度落在 `{hs.get('min_conf', 0.25)} ~ {hs.get('max_conf', 0.45)}` 的低置信度帧及告警原图保存到 `{hs.get('output_dir', 'hard_samples')}/`。",
        "现场运行一段时间后，打开 CV Auto Trainer 顶部 **「我的任务」** → 找到当前项目 → 点击 **「回流难例增量微调」**，直接拖入 `hard_samples/` 文件夹即可用留存权重自动预标注并微调出下一版本模型。",
        "",
    ])
    return "\n".join(lines)


def _build_cameras_example(pipeline_config: Dict[str, Any]) -> str:
    sample = [
        {
            "camera_id": "bay_01",
            "source": "rtsp://admin:password@192.168.1.101:554/stream1",
            "regions": pipeline_config.get("regions", []),
            "lines": pipeline_config.get("lines", []),
        },
        {
            "camera_id": "bay_02",
            "source": "rtsp://admin:password@192.168.1.102:554/stream1",
            "regions": pipeline_config.get("regions", []),
            "lines": pipeline_config.get("lines", []),
        },
    ]
    return json.dumps(sample, ensure_ascii=False, indent=2)


def _build_runtime_requirements() -> str:
    return "\n".join([
        "ultralytics>=8.3.0",
        "opencv-python-headless>=4.9.0",
        "numpy>=1.24.0",
        "fastapi>=0.110.0",
        "uvicorn[standard]>=0.29.0",
        "python-multipart>=0.0.9",
        "# 可选：如需启用 MQTT 推送请取消注释",
        "# paho-mqtt>=2.0.0",
    ])


def _build_runtime_dockerfile() -> str:
    return "\n".join([
        "FROM python:3.11-slim",
        "WORKDIR /app",
        "RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*",
        "COPY requirements_runtime.txt .",
        "RUN pip install --no-cache-dir -r requirements_runtime.txt",
        "COPY . .",
        "EXPOSE 8080",
        "CMD [\"python\", \"serve_runtime.py\", \"--host\", \"0.0.0.0\", \"--port\", \"8080\"]",
    ])


def build_algorithm_bundle_zip(bundle_dir: Path, zip_path: Path) -> Path:
    """将整个算法工程包目录压缩为单个可直接拷去现场解压运行的 .zip。"""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(bundle_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.resolve() == zip_path.resolve():
                continue
            zf.write(file_path, arcname=file_path.relative_to(bundle_dir).as_posix())
    return zip_path


def export_algorithm_package(
    task_id: str,
    pipeline_config: Dict,
    artifacts: Dict,
    output_dir: Path,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = output_dir / "pipeline.json"
    manifest_path = output_dir / "manifest.json"
    readme_path = output_dir / "README.md"
    integration_doc_path = output_dir / "INTEGRATION_API.md"
    entrypoint_path = output_dir / "run_pipeline.py"
    video_entrypoint_path = output_dir / "run_video.py"
    serve_runtime_path = output_dir / "serve_runtime.py"
    cameras_example_path = output_dir / "cameras.example.json"
    requirements_path = output_dir / "requirements_runtime.txt"
    dockerfile_path = output_dir / "Dockerfile.runtime"
    start_sh_path = output_dir / "start_runtime.sh"
    start_bat_path = output_dir / "start_runtime.bat"
    sample_input_path = output_dir / "sample_input.json"
    sample_output_path = output_dir / "sample_output.json"

    # 处理多模型权重：复制到 bundle/models/<step_id>/ 并更新 pipeline_config
    pipeline_config, multi_model_files, model_manifest = _process_multi_model_artifacts(
        artifacts=artifacts,
        pipeline_config=pipeline_config,
        output_dir=output_dir,
    )

    # 单模型产物 best.pt 同步打入 bundle/models/best.pt，确保解压即跑
    single_model_files: List[str] = []
    if not multi_model_files and artifacts and artifacts.get("best.pt"):
        src_best = Path(str(artifacts["best.pt"]))
        if src_best.exists() and src_best.is_file():
            models_dir = output_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            dst_best = models_dir / "best.pt"
            try:
                if src_best.resolve() != dst_best.resolve():
                    shutil.copyfile(src_best, dst_best)
                single_model_files.append("models/best.pt")
            except OSError:
                pass

    # 外部清单仅展示公开 artifacts（剥离内部 __multi_model__ 等内部键）
    public_artifacts = {
        k: v for k, v in artifacts.items()
        if not (isinstance(k, str) and k.startswith("__"))
    }

    sample_frames = _build_sample_frames(pipeline_config)
    sample_output = _run_sample_output(pipeline_config, sample_frames)
    bundled_runtime_files = _copy_runtime_modules(output_dir)

    pipeline_path.write_text(json.dumps(pipeline_config, ensure_ascii=False, indent=2), encoding="utf-8")
    sample_input_path.write_text(
        json.dumps({"observation_frames": sample_frames}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    sample_output_path.write_text(json.dumps(sample_output, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "task_id": task_id,
        "bundle_version": "v1",
        "artifacts": public_artifacts,
        "model_pipeline": model_manifest,
        "files": [
            "pipeline.json",
            "manifest.json",
            "README.md",
            "INTEGRATION_API.md",
            "run_pipeline.py",
            "run_video.py",
            "serve_runtime.py",
            "cameras.example.json",
            "requirements_runtime.txt",
            "Dockerfile.runtime",
            "start_runtime.sh",
            "start_runtime.bat",
            "sample_input.json",
            "sample_output.json",
        ]
        + bundled_runtime_files
        + multi_model_files
        + single_model_files,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path.write_text(_build_readme(task_id, public_artifacts, model_manifest) + "\n", encoding="utf-8")
    integration_doc_path.write_text(_build_integration_api_doc(task_id, pipeline_config) + "\n", encoding="utf-8")
    entrypoint_path.write_text(_build_entrypoint_script() + "\n", encoding="utf-8")
    video_entrypoint_path.write_text(_build_video_entrypoint_script() + "\n", encoding="utf-8")
    serve_runtime_path.write_text(_build_serve_runtime_script() + "\n", encoding="utf-8")
    cameras_example_path.write_text(_build_cameras_example(pipeline_config) + "\n", encoding="utf-8")
    requirements_path.write_text(_build_runtime_requirements() + "\n", encoding="utf-8")
    dockerfile_path.write_text(_build_runtime_dockerfile() + "\n", encoding="utf-8")
    start_sh_path.write_bytes(b"#!/usr/bin/env bash\nset -e\npython3 serve_runtime.py \"$@\"\n")
    start_bat_path.write_text("@echo off\r\npython serve_runtime.py %*\r\n", encoding="utf-8")

    return {
        "bundle_dir": str(output_dir),
        "pipeline_path": str(pipeline_path),
        "manifest_path": str(manifest_path),
        "readme_path": str(readme_path),
        "integration_doc_path": str(integration_doc_path),
        "entrypoint_path": str(entrypoint_path),
        "video_entrypoint_path": str(video_entrypoint_path),
        "serve_runtime_path": str(serve_runtime_path),
        "sample_input_path": str(sample_input_path),
        "sample_output_path": str(sample_output_path),
        "runtime_support_path": str(output_dir / "runtime_support.py"),
    }
