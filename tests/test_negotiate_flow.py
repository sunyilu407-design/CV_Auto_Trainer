"""回归测试：需求录入透传到需求协商首轮 + 用户确认后流式接口自动收敛并生成检测配置。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from models.database import get_db  # noqa: E402
from models.db import Base  # noqa: E402
from routers import negotiate as negotiate_router  # noqa: E402
from routers import tasks as tasks_router  # noqa: E402
from routers.auth import require_auth  # noqa: E402
from services.conversation_agent import ConversationResponse  # noqa: E402
from services.negotiation_orchestrator import (  # noqa: E402
    is_assistant_locking_plan,
    is_user_confirming_generation,
)


def _parse_sse_done(raw_text: str) -> dict:
    done_payload = None
    for block in raw_text.split("\n\n"):
        data_lines = [line[6:] for line in block.splitlines() if line.startswith("data: ")]
        if not data_lines:
            continue
        payload = json.loads("\n".join(data_lines))
        if payload.get("type") == "done":
            done_payload = payload
    assert done_payload is not None, f"No SSE done event found in: {raw_text[:400]}"
    return done_payload


def test_confirmation_keyword_helpers():
    assert is_user_confirming_generation("可以，按照这个配置生成方案即可") is True
    assert is_user_confirming_generation("按这个方案生成") is True
    assert is_user_confirming_generation("ok") is True
    assert is_user_confirming_generation("三角木未放，三角木和车辆，24小时都跑") is False
    assert is_user_confirming_generation("__INIT__") is False

    assert is_assistant_locking_plan("好的，配置已锁定，我这就按「油罐车轮胎 + 三角木」方案生成") is True
    assert is_assistant_locking_plan("请问是否需要划定区域？") is False


def test_negotiate_stream_receives_user_description_and_auto_converges(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'negotiate_test.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    test_app = FastAPI()
    test_app.include_router(tasks_router.router)
    test_app.include_router(negotiate_router.router)
    test_app.dependency_overrides[get_db] = override_get_db
    test_app.dependency_overrides[require_auth] = lambda: {"user_id": 1, "username": "admin", "role": "admin"}

    fake_settings = SimpleNamespace(
        vlm_provider="openai",
        vlm_base_url="https://api.openai.com/v1",
        vlm_api_key_encrypted="dummy-encrypted",
        vlm_api_format="openai",
        vlm_model="gpt-4o",
        vlm_temperature=0.7,
        vlm_top_p=0.9,
        reasoning_enabled=False,
        reasoning_provider="deepseek",
        reasoning_base_url="",
        reasoning_api_key_encrypted="",
        reasoning_model="",
    )

    desc = "油库发油台车辆停稳3秒后检查轮胎前后是否放置三角木，未放三角木触发告警"
    captured_opening_desc = {}
    agent_b_calls = []

    def fake_generate_opening(self, initial_understanding, user_description, sample_images_base64=None):
        captured_opening_desc["value"] = user_description
        return ConversationResponse(
            reply="收到你的油库三角木识别需求！👁️ 模型看：油罐车轮胎 + 三角木；⚙️ 规则算：停稳 3 秒后检查前后两侧三角木。",
            intent_update={
                "targets": [
                    {"name": "油罐车轮胎", "description": "油罐车车轮"},
                    {"name": "三角木", "description": "轮胎前后防溜三角木"},
                ],
                "structured_rules": [{"rule_type": "co_occurrence_absence", "spatial_relation": "flanking_both_sides"}],
            },
            should_regenerate=True,
            converged=False,
            suggested_options=["全画面检测，不划区域", "按此配置直接生成方案"],
        )

    def fake_stream_chat(self, *args, **kwargs):
        # 模拟真实场景：用户说“可以，按照这个配置生成方案即可”，
        # 但 LLM 未填 intent_update 且 converged=False，只在文案里说“配置已锁定”
        reply = "好的，配置已锁定，我这就按「油罐车轮胎 + 三角木」方案生成。"
        yield reply
        yield {
            "type": "done",
            "response": ConversationResponse(
                reply=reply,
                intent_update=None,
                should_regenerate=False,
                converged=False,
                missing=[],
            ),
        }

    def fake_generate_config(self, intent_summary, conversation_context):
        agent_b_calls.append({"intent": intent_summary, "context": conversation_context})
        return {
            "classes": [
                {"class_name": "wheel", "display_name_zh": "油罐车轮胎", "prompt": "truck wheel"},
                {"class_name": "wheel_chock", "display_name_zh": "三角木", "prompt": "wheel chock"},
            ],
            "detection_rules": {"conf_threshold": 0.25, "iou_threshold": 0.45},
            "vocab": {},
            "algorithm_hints": {
                "scenario_type": "oil_depot_wheel_chock",
                "events": [{"name_zh": "三角木未放置告警"}],
            },
        }

    with TestClient(test_app) as client:
        created = client.post(
            "/api/tasks",
            json={"name": "negotiate-regression-test", "user_description": desc},
        )
        assert created.status_code == 200
        task_id = created.json()["id"]

        with (
            patch.object(negotiate_router, "get_settings", return_value=fake_settings),
            patch.object(negotiate_router, "decrypt_value", return_value="sk-test-dummy"),
            patch("services.conversation_agent.ConversationAgent.generate_opening", fake_generate_opening),
            patch("services.conversation_agent.ConversationAgent.stream_chat", fake_stream_chat),
            patch("services.config_generator_agent.ConfigGeneratorAgent.generate_config", fake_generate_config),
        ):
            # 1) 首轮 __INIT__：必须把阶段一录入的 user_description 传给 Agent A，而不是空的“请帮我分析需求”
            r1 = client.post(
                "/api/negotiate/chat/stream",
                json={"task_id": task_id, "message": "__INIT__", "include_initial": True},
            )
            assert r1.status_code == 200
            done1 = _parse_sse_done(r1.text)
            assert captured_opening_desc["value"] == desc
            assert len(done1["updated_config"]["classes"]) == 2
            conv_id = done1["conversation_id"]

            # 2) 后续轮次：用户回复“可以，按照这个配置生成方案即可”，即使 Agent A 漏置 converged/intent_update，
            #    也必须自动收敛并调用 Agent B 生成最终配置，直接点亮右侧“确认，进入方案规划”按钮！
            r2 = client.post(
                "/api/negotiate/chat/stream",
                json={
                    "task_id": task_id,
                    "message": "可以，按照这个配置生成方案即可",
                    "conversation_id": conv_id,
                },
            )
            assert r2.status_code == 200
            done2 = _parse_sse_done(r2.text)
            assert done2["convergence"]["converged"] is True
            assert done2["convergence"]["missing"] == []
            assert done2["updated_config"] is not None
            assert len(done2["updated_config"]["classes"]) == 2
            assert len(agent_b_calls) >= 2
            assert desc in agent_b_calls[-1]["context"]

            # 3a) VLM 方案预演模式（默认 preview_mode="vlm"）：调用 VLM 看图按规则推演并绘制定位框
            from PIL import Image
            upload_dir = tmp_path / "uploads" / task_id / "images"
            upload_dir.mkdir(parents=True, exist_ok=True)
            img_file = upload_dir / "sample1.jpg"
            Image.new("RGB", (320, 240), color=(40, 50, 60)).save(img_file, format="JPEG")

            def fake_vlm_preview(self, image_base64, image_name, classes, algorithm_hints=None, user_description=""):
                return {
                    "scene_summary_zh": "油库发油台现场，可见白色油罐车与后轮",
                    "detections": [
                        {
                            "class_name": "wheel",
                            "label_zh": "油罐车轮胎",
                            "bbox_xyxy_norm": [0.2, 0.5, 0.45, 0.85],
                            "confidence": 0.94,
                            "reason_zh": "油罐车后部双排轮胎",
                        }
                    ],
                    "rule_verdict": "trigger_alert",
                    "rule_verdict_label_zh": "预计触发告警：轮胎前后未放置三角木",
                    "rule_analysis_zh": "检出油罐车轮胎但前后未见三角木，停稳持续3秒后将触发告警。",
                    "scheme_risk_zh": "",
                }

            with (
                patch("services.path_utils.get_upload_root", return_value=tmp_path / "uploads"),
                patch("services.vlm_adapter.VLMAdapter.preview_plan_with_vlm", fake_vlm_preview),
            ):
                pv = client.post(
                    "/api/negotiate/preview",
                    json={"task_id": task_id, "conversation_id": conv_id},
                )
                assert pv.status_code == 200
                pv_data = pv.json()["data"]
                assert pv_data["preview_mode"] == "vlm"
                assert pv_data["total_detections"] == 1
                assert pv_data["results"][0]["rule_verdict"] == "trigger_alert"
                assert "三角木" in pv_data["results"][0]["rule_analysis_zh"]

            # 3b) 本地基础模型试检模式（preview_mode="detector"）：即使 vocab={} 也能从 classes 推导并调用 Worker /detection-preview
            class _FakeResp:
                status_code = 200
                def json(self):
                    return {
                        "engine_used": "yolo_world",
                        "results": [
                            {
                                "image_name": "sample1.jpg",
                                "image_base64": "ZmFrZQ==",
                                "detections": [
                                    {"class_name": "wheel", "confidence": 0.88, "accepted": True},
                                    {"class_name": "wheel_chock", "confidence": 0.76, "accepted": True},
                                ],
                            }
                        ]
                    }

            with (
                patch("services.path_utils.get_upload_root", return_value=tmp_path / "uploads"),
                patch.object(negotiate_router.httpx, "post", return_value=_FakeResp()) as mock_worker_post,
            ):
                p = client.post(
                    "/api/negotiate/preview",
                    json={"task_id": task_id, "conversation_id": conv_id, "preview_mode": "detector"},
                )
                assert p.status_code == 200
                pdata = p.json()["data"]
                assert pdata["preview_mode"] == "detector"
                assert pdata["total_images"] == 1
                assert pdata["total_detections"] == 2
                assert pdata["results"][0]["detection_count"] == 2
                sent_classes = mock_worker_post.call_args.kwargs["json"]["classes"]
                assert len(sent_classes) == 2
                assert sent_classes[0]["class_name"] == "wheel"

        # 4) 开启严格外键约束（模拟 PostgreSQL），删除已有协商记录的任务必须返回 200 而非 500
        from sqlalchemy import event
        @event.listens_for(engine, "connect")
        def _enable_fk(dbapi_conn, _conn_record):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        engine.dispose()
        del_resp = client.delete(f"/api/tasks/{task_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["code"] == 0


def test_resolve_runtime_data_yaml_fixes_relative_dot_and_empty_val(tmp_path):
    """验证便携式 data.yaml (path: .) 会被解析为绝对数据集路径，且 val 为空时自动回退 train。"""
    import yaml

    worker_dir = ROOT / "worker"
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))
    from pipeline.local_trainer import resolve_runtime_data_yaml

    ds_dir = tmp_path / "seed_dataset"
    (ds_dir / "images" / "train").mkdir(parents=True)
    (ds_dir / "images" / "val").mkdir(parents=True)
    (ds_dir / "images" / "train" / "a.jpg").write_bytes(b"jpg")

    data_yaml = ds_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": ".", "train": "images/train", "val": "images/val", "nc": 1, "names": ["wheel_chock"]}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "seed_training_output"
    resolved = resolve_runtime_data_yaml(data_yaml, out_dir)
    loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    assert Path(loaded["path"]).resolve() == ds_dir.resolve()
    assert loaded["val"] == "images/train"
    # 原始 data.yaml 仍保留 path: .（不破坏跨机便携性）
    orig = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert orig["path"] == "."


def test_vlm_preview_json_repair_and_box_normalization(tmp_path):
    """验证 VLM 预演对截断 JSON、尾逗号、未闭合数组、中文类名和多种坐标系的容错恢复能力。"""
    from PIL import Image
    from services.vlm_adapter import VLMAdapter
    from routers.negotiate import _draw_vlm_preview_boxes, _resolve_vlm_class_name

    # 1) 模拟图2：推理模型 max_tokens 截断在 "detections 处，必须干净抢救 scene_summary_zh，绝不泄漏原始花括号
    truncated_raw = (
        '<think>先观察图片，这是发油岛画面。</think>\n'
        '{ "scene_summary_zh": "真实油库发油岛区域的斜俯拍画面：一辆油罐车停在发油岛内。", "detections'
    )
    parsed, repaired = VLMAdapter._parse_vlm_preview_json(truncated_raw)
    assert parsed is not None and repaired is True
    assert parsed["scene_summary_zh"].startswith("真实油库发油岛")
    assert "{" not in parsed["scene_summary_zh"]

    # 2) 模拟图1：JSON 带尾逗号且第 2 个检测对象中途截断 -> 必须抢救出完整第 1 个检测框与规则结论
    half_broken_raw = """```json
    {
      "scene_summary_zh": "油罐车停在发油台内",
      "rule_verdict": "trigger_alert",
      "rule_verdict_label_zh": "预计触发告警",
      "rule_analysis_zh": "轮胎前后未见三角木",
      "detections": [
        {
          "class_name": "油罐车轮胎",
          "label_zh": "轮胎",
          "bbox_xyxy_norm": [310, 480, 520, 790],
          "confidence": 0.92,
        },
        {
          "class_name": "vehicle",
          "bbox_xyxy_norm": [100, 200
    ```"""
    parsed2, repaired2 = VLMAdapter._parse_vlm_preview_json(half_broken_raw)
    assert parsed2 is not None and repaired2 is True
    assert parsed2["rule_verdict"] == "trigger_alert"
    assert len(parsed2["detections"]) == 1
    assert parsed2["detections"][0]["bbox_xyxy_norm"] == [310, 480, 520, 790]

    # 3) 中文/别名类名归一化映射
    configured = [
        {"class_name": "wheel_chock", "display_name_zh": "三角木", "prompt": "wheel chock"},
        {"class_name": "truck_tire", "display_name_zh": "轮胎", "prompt": "truck tire"},
        {"class_name": "vehicle", "display_name_zh": "车辆", "prompt": "tanker truck", "prompt_aliases": ["oil tanker"]},
    ]
    assert _resolve_vlm_class_name("油罐车轮胎", "轮胎", configured) == "truck_tire"
    assert _resolve_vlm_class_name("oil tanker", "", configured) == "vehicle"
    assert _resolve_vlm_class_name("三角木", "三角木", configured) == "wheel_chock"

    # 4) 0~1、0~1000、box_2d (ymin,xmin,ymax,xmax) 与像素坐标混合画框测试
    img_path = tmp_path / "bay.png"
    Image.new("RGB", (1920, 1080), color=(30, 40, 50)).save(img_path, format="PNG")
    b64, drawn_n = _draw_vlm_preview_boxes(
        img_path,
        [
            {"class_name": "truck_tire", "bbox_xyxy_norm": [0.2, 0.4, 0.5, 0.8], "confidence": 0.9},
            {"class_name": "vehicle", "bbox_xyxy_norm": [100, 150, 800, 900], "confidence": 0.88},
            {"class_name": "wheel_chock", "box_2d": [500, 300, 620, 420], "confidence": 0.85},
            {"class_name": "vehicle", "bbox": [120, 100, 1600, 950], "confidence": 0.8},
        ],
        {"truck_tire": "轮胎", "vehicle": "车辆", "wheel_chock": "三角木"},
        sent_size=(1024, 576),
    )
    assert len(b64) > 100
    assert drawn_n == 4


def test_worker_detection_preview_filter_and_nms_chinese_filename(tmp_path):
    """回归验证 Worker /detection-preview 正确调用 filter_boxes + nms 且支持中文文件名。"""
    import asyncio
    from PIL import Image

    worker_dir = ROOT / "worker"
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))

    # 明确按路径加载 worker/main.py 避免与 backend/main.py 同名模块冲突
    import importlib.util
    spec = importlib.util.spec_from_file_location("worker_main_mod", worker_dir / "main.py")
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True)
    cn_img = img_dir / "未标记3.png"
    Image.new("RGB", (640, 480), color=(60, 70, 80)).save(cn_img, format="PNG")

    def fake_run_detection(image_dir, classes, output_raw_dir, **kwargs):
        from pathlib import Path as _P
        files = list(_P(image_dir).glob("*.png"))
        assert len(files) == 1
        return {
            str(files[0]): [
                {"class_idx": 0, "class_name": "truck", "prompt": "truck", "bbox_xywhn": [0.5, 0.5, 0.4, 0.4], "conf": 0.72},
                # 高度重叠的重复框，应被 nms 去重
                {"class_idx": 0, "class_name": "truck", "prompt": "truck", "bbox_xywhn": [0.51, 0.5, 0.4, 0.4], "conf": 0.45},
                # 低于阈值的废框，不应被计入 accepted
                {"class_idx": 1, "class_name": "wheel_chock", "prompt": "wheel chock", "bbox_xywhn": [0.2, 0.8, 0.1, 0.1], "conf": 0.06},
            ]
        }

    with patch("pipeline.yoloe_detector.run_yoloe_detection", fake_run_detection):
        res = asyncio.run(
            worker_mod.detection_preview(
                {
                    "image_dir": str(img_dir),
                    "classes": [
                        {"class_name": "truck", "prompt": "truck"},
                        {"class_name": "wheel_chock", "prompt": "wheel chock"},
                    ],
                    "conf_threshold": 0.25,
                    "iou_threshold": 0.45,
                    # 即使历史请求残留旧值 yolo_world，也必须自动映射并执行 yoloe
                    "engine_preference": "yolo_world",
                    "show_rejected": False,
                }
            )
        )

    assert res["engine_used"] == "yoloe"
    assert res["total_images"] == 1
    assert res["accepted_box_count"] == 1
    assert res["per_class_counts"]["truck"] == 1
    assert res["per_class_counts"]["wheel_chock"] == 0
    assert res["missing_classes"] == ["wheel_chock"]
    assert len(res["results"]) == 1
    assert res["results"][0]["image_name"] == "未标记3.png"
    assert res["results"][0]["detection_count"] == 1
    assert res["results"][0]["low_conf_filtered_count"] == 1


def test_yoloe_visual_prompts_unified_vlm_and_rfdetr_converter(tmp_path):
    """验证 YOLOE 视觉参考框转换、统一 VLM 检测/质检、内部 VLM 本地配置接口与 RF-DETR COCO 转换。"""
    import yaml
    from PIL import Image

    worker_dir = ROOT / "worker"
    if str(worker_dir) not in sys.path:
        sys.path.insert(0, str(worker_dir))

    # 1) YOLOE 视觉参考框（0~100% 前端坐标 → 像素 xyxy）
    from pipeline.yoloe_detector import _normalize_visual_prompts
    img_dir = tmp_path / "vp_imgs"
    img_dir.mkdir()
    img1 = img_dir / "未标记3.png"
    Image.new("RGB", (1000, 500), color=(20, 30, 40)).save(img1, format="PNG")
    classes = [
        {"class_name": "wheel_chock", "display_name_zh": "三角木", "prompt": "wheel chock"},
        {"class_name": "truck", "display_name_zh": "车辆", "prompt": "truck"},
    ]
    grouped = _normalize_visual_prompts(
        [{"image_name": "未标记3.png", "class_name": "wheel_chock", "x": 10, "y": 20, "width": 15, "height": 30}],
        classes,
        [img1],
    )
    assert str(img1) in grouped
    assert grouped[str(img1)][0]["class_idx"] == 0
    assert grouped[str(img1)][0]["bbox_xyxy_px"] == [100.0, 100.0, 250.0, 250.0]

    # 2) 统一 VLM 自动打标 + 五维度质检（支持 0~1000 坐标与单图批量编号质检）
    from pipeline.vlm_api_engine import run_vlm_api_detection, run_vlm_api_quality_check
    raw_dir = tmp_path / "vlm_raw"
    fake_cfg = {
        "configured": True,
        "provider": "local_ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key": "",
        "api_format": "openai",
        "model": "qwen2.5vl:7b",
    }

    with patch(
        "pipeline.vlm_api_engine._call_unified_vlm",
        return_value='{"detections":[{"class_name":"三角木","label_zh":"三角木","bbox_xyxy_norm":[100,200,300,400],"confidence":0.91}]}',
    ):
        det_map = run_vlm_api_detection(
            image_dir=str(img_dir),
            classes=classes,
            output_raw_dir=str(raw_dir),
            conf_threshold=0.25,
            vlm_config=fake_cfg,
        )
    assert len(det_map[str(img1)]) == 1
    assert det_map[str(img1)][0]["class_name"] == "wheel_chock"

    with patch(
        "pipeline.vlm_api_engine._call_unified_vlm",
        return_value='{"scores":[{"id":1,"category_match":0.95,"completeness":0.9,"clarity":0.9,"boundary_tightness":0.88,"non_occlusion":0.9,"passed":true,"reason":"pass"}]}',
    ):
        passed_map, qc_stats = run_vlm_api_quality_check(
            raw_boxes_path=str(raw_dir / "raw_boxes.json"),
            min_confidence=0.5,
            vlm_config=fake_cfg,
        )
    assert qc_stats["passed_boxes"] == 1
    assert qc_stats["rejected_boxes"] == 0
    assert len(passed_map[str(img1)]) == 1

    # 3) RF-DETR YOLO → COCO 数据集自动转换与 LocalTrainer 路由
    from pipeline.rfdetr_trainer import convert_yolo_dataset_to_rfdetr_coco, is_rfdetr_model
    assert is_rfdetr_model("rfdetr-small") is True
    assert is_rfdetr_model("yolo26s-seg.pt") is False

    ds = tmp_path / "yolo_ds"
    (ds / "images" / "train").mkdir(parents=True)
    (ds / "labels" / "train").mkdir(parents=True)
    Image.new("RGB", (400, 200), color=(10, 20, 30)).save(ds / "images" / "train" / "a.jpg", format="JPEG")
    (ds / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    data_yaml = ds / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump({"path": str(ds), "train": "images/train", "val": "images/train", "nc": 1, "names": ["wheel_chock"]}),
        encoding="utf-8",
    )
    coco_dir = convert_yolo_dataset_to_rfdetr_coco(data_yaml, tmp_path / "rfdetr_coco")
    train_ann = json.loads((coco_dir / "train" / "_annotations.coco.json").read_text(encoding="utf-8"))
    assert len(train_ann["images"]) == 1
    assert len(train_ann["annotations"]) == 1
    assert train_ann["annotations"][0]["bbox"] == [150.0, 50.0, 100.0, 100.0]


def test_stage2_negotiated_single_target_not_hijacked_by_hardcoded_templates():
    """回归验证：阶段 2 协商只检测三角木（全画面、持续 3s、冷却 60s）时，阶段 3 能力草案绝不被硬编码劫持成轮胎成对停稳规则。"""
    from services.algorithm_planner import build_algorithm_plan

    plan = build_algorithm_plan(
        user_description="识别三角木",
        vlm_result={
            "classes": [
                {
                    "class_name": "wheel_chock",
                    "display_name_zh": "三角木",
                    "prompt": "wheel chock",
                }
            ]
        },
        algorithm_hints={
            "scenario_type": "custom_event_monitoring",
            "regions": [{"name": "full_frame", "purpose": "全画面检测，不做区域限定"}],
            "events": [{"name_zh": "检测到三角木", "trigger": "全画面连续3秒检测到三角木"}],
            "structured_rules": [
                {
                    "rule_type": "presence_duration",
                    "target_class": "wheel_chock",
                    "spatial_relation": "anywhere_in_frame",
                    "duration_seconds": 3,
                    "cooldown_seconds": 60,
                },
                {
                    "rule_type": "cooldown",
                    "target_class": "wheel_chock",
                    "cooldown_seconds": 60,
                },
            ],
        },
    )
    assert [t["class_name"] for t in plan["targets"]] == ["wheel_chock"]
    assert plan["regions"] == []
    assert len(plan["rules"]) == 1
    rule = plan["rules"][0]
    assert rule["rule_type"] == "region_presence_duration"
    assert rule["target_class"] == "wheel_chock"
    assert rule["duration_seconds"] == 3
    assert rule["cooldown_seconds"] == 60
    assert rule["name"] == "检测到三角木"
    assert "轮胎" not in plan["summary_zh"]
    assert "flanking_both_sides" not in str(plan["rules"])


def test_auth_register_and_change_password(tmp_path):
    """验证自助注册、重名校验、修改密码、旧 Token 失效与新密码登录闭环。"""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from models.db import Base
    from models.database import get_db
    from routers.auth import router as auth_router

    db_path = tmp_path / "auth_test.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)

    app = FastAPI()
    app.include_router(auth_router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    # 1) 注册新账号
    r1 = client.post("/api/auth/register", json={"username": "tester01", "password": "password123"})
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["code"] == 0
    old_token = body1["data"]["token"]
    assert body1["data"]["role"] == "user"

    # 2) 重名注册被拒绝
    r_dup = client.post("/api/auth/register", json={"username": "tester01", "password": "password456"})
    assert r_dup.json()["code"] == 409

    # 3) 错误旧密码修改被拒绝
    r_bad = client.post(
        "/api/auth/change-password",
        json={"old_password": "wrong", "new_password": "newpassword123"},
        headers={"Authorization": f"Bearer {old_token}"},
    )
    assert r_bad.json()["code"] == 400

    # 4) 正确修改密码 → 返回新 token，且旧 token 立即失效
    r_ok = client.post(
        "/api/auth/change-password",
        json={"old_password": "password123", "new_password": "newpassword123"},
        headers={"Authorization": f"Bearer {old_token}"},
    )
    assert r_ok.json()["code"] == 0
    new_token = r_ok.json()["data"]["token"]
    assert new_token != old_token

    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {old_token}"}).status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_token}"}).status_code == 200

    # 5) 用新密码登录成功，旧密码失败
    assert client.post("/api/auth/login", json={"username": "tester01", "password": "password123"}).json()["code"] == 401
    assert client.post("/api/auth/login", json={"username": "tester01", "password": "newpassword123"}).json()["code"] == 0





