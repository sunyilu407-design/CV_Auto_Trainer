"""R1-R3 规则引擎 v2、油库高频场景（仓位识别 & 三角木识别）、AST 安全沙箱与 API 完整测试。"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = str(PROJECT_ROOT / "worker")
BACKEND_DIR = str(PROJECT_ROOT / "backend")
for p in (WORKER_DIR, BACKEND_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from pipeline.event_engine import evaluate_pipeline_events, validate_custom_rule_code  # noqa: E402
from pipeline.package_exporter import export_algorithm_package  # noqa: E402
from pipeline.runtime_session import RuntimeSession  # noqa: E402
from services.algorithm_planner import build_algorithm_plan  # noqa: E402
from services.pipeline_compiler import compile_algorithm_pipeline  # noqa: E402
from services.rule_operators import SUPPORTED_RULE_TYPES, build_operator_prompt_block, describe_rule_zh  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 油库高频场景一：车辆停稳后轮胎前后三角木识别
# ---------------------------------------------------------------------------

def test_oil_depot_wheel_chock_full_lifecycle():
    """模拟：油罐车进站行驶中（不误报）-> 停稳3秒无三角木（告警）-> 只放单侧三角木（仍缺另一侧）-> 前后两侧放齐（合规）。"""
    plan = build_algorithm_plan(
        user_description="油库发油台识别车辆停稳后轮胎前后是否放置三角木，缺失持续2秒告警",
        vlm_result=None,
    )
    assert plan["scenario_type"] == "safety_compliance"
    assert len(plan["implementation_steps_zh"]) == 4
    compiled = compile_algorithm_pipeline(plan)
    assert compiled["rule_engine_version"] == "v2"
    rule = compiled["rules"][0]
    assert rule["rule_type"] == "co_occurrence_absence"
    assert rule["spatial_relation"] == "flanking_both_sides"
    assert rule["require_stationary"] is True

    # 调整冷却方便验证单侧缺失再触发
    rule["stationary_seconds"] = 3
    rule["duration_seconds"] = 2
    rule["duration_ms"] = 2000
    rule["cooldown_seconds"] = 5
    rule["min_consecutive_frames"] = 1

    session = RuntimeSession(compiled)

    # 阶段 A：车辆正在驶入（每帧中心位移 0.08 > 0.025），无三角木 -> 绝不误报
    moving_frames = [
        {"frame_index": 1, "timestamp_ms": 0, "detections": [{"class_name": "tire", "bbox_xywhn": [0.20, 0.70, 0.10, 0.12]}]},
        {"frame_index": 2, "timestamp_ms": 2000, "detections": [{"class_name": "tire", "bbox_xywhn": [0.30, 0.70, 0.10, 0.12]}]},
        {"frame_index": 3, "timestamp_ms": 4000, "detections": [{"class_name": "tire", "bbox_xywhn": [0.40, 0.70, 0.10, 0.12]}]},
        {"frame_index": 4, "timestamp_ms": 6000, "detections": [{"class_name": "tire", "bbox_xywhn": [0.50, 0.70, 0.10, 0.12]}]},
    ]
    for f in moving_frames:
        res = session.process_frame(f)
        assert res["events"] == [], f"行驶中不应误报: {res['events']}"

    # 阶段 B：车辆在 x=0.50 停稳（6s -> 9s 达到 3s 停稳阈值），此时无三角木 -> 9s 开始计时，11s 触发缺失告警
    stopped_no_chock = [
        {"frame_index": 5, "timestamp_ms": 7500, "detections": [{"class_name": "tire", "bbox_xywhn": [0.50, 0.70, 0.10, 0.12]}]},
        {"frame_index": 6, "timestamp_ms": 9000, "detections": [{"class_name": "tire", "bbox_xywhn": [0.505, 0.70, 0.10, 0.12]}]},
        {"frame_index": 7, "timestamp_ms": 11500, "detections": [{"class_name": "tire", "bbox_xywhn": [0.502, 0.70, 0.10, 0.12]}]},
    ]
    collected = []
    for f in stopped_no_chock:
        collected.extend(session.process_frame(f)["events"])
    assert len(collected) == 1
    ev = collected[0]
    assert ev["event_code"] == "missing_wheel_chock"
    assert ev["payload"]["has_side_a"] is False
    assert ev["payload"]["has_side_b"] is False
    assert set(ev["payload"]["missing_sides"]) == {"front_or_left", "back_or_right"}

    # 阶段 C：只在左侧放了 1 块三角木，右侧仍缺，且仍在 5s 冷却内 -> 13s 不重复刷屏；17s 冷却到期后再报且指出缺 back_or_right
    one_side_in_cooldown = session.process_frame({
        "frame_index": 8,
        "timestamp_ms": 13000,
        "detections": [
            {"class_name": "tire", "bbox_xywhn": [0.50, 0.70, 0.10, 0.12]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.42, 0.75, 0.05, 0.05]},
        ],
    })
    assert one_side_in_cooldown["events"] == []

    one_side_after_cooldown = session.process_frame({
        "frame_index": 9,
        "timestamp_ms": 17000,
        "detections": [
            {"class_name": "tire", "bbox_xywhn": [0.50, 0.70, 0.10, 0.12]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.42, 0.75, 0.05, 0.05]},
        ],
    })
    assert len(one_side_after_cooldown["events"]) == 1
    assert one_side_after_cooldown["events"][0]["payload"]["has_side_a"] is True
    assert one_side_after_cooldown["events"][0]["payload"]["has_side_b"] is False
    assert one_side_after_cooldown["events"][0]["payload"]["missing_sides"] == ["back_or_right"]

    # 阶段 D：前后两侧均放齐三角木 -> 合规，不触发告警
    both_sides = session.process_frame({
        "frame_index": 10,
        "timestamp_ms": 23000,
        "detections": [
            {"class_name": "tire", "bbox_xywhn": [0.50, 0.70, 0.10, 0.12]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.42, 0.75, 0.05, 0.05]},
            {"class_name": "wheel_chock", "bbox_xywhn": [0.58, 0.75, 0.05, 0.05]},
        ],
    })
    assert both_sides["events"] == []


# ---------------------------------------------------------------------------
# 2. 油库高频场景二：发油仓位识别（加油枪插入对应仓口 + 多边形 ROI + OCR 编号核对）
# ---------------------------------------------------------------------------

def test_oil_depot_nozzle_compartment_and_ocr():
    plan = build_algorithm_plan(
        user_description="油库发油台识别加油枪是否正常插入油罐车仓位，持续2秒确认，并核对仓位编号",
        vlm_result=None,
    )
    assert len(plan["implementation_steps_zh"]) == 4
    rule_types = [r["rule_type"] for r in plan["rules"]]
    assert "co_occurrence_absence" in rule_types
    assert "ocr_or_code_match" in rule_types

    # 精确配置白名单仓位号与发油台多边形区域
    plan["regions"] = [
        {
            "region_id": "bay_1",
            "name": "1号发油台",
            "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        }
    ]
    for r in plan["rules"]:
        r["region_id"] = "bay_1"
        r["min_consecutive_frames"] = 1
        if r["rule_type"] == "ocr_or_code_match":
            r["match_mode"] = "whitelist"
            r["values"] = ["1#仓", "2#仓"]
            r["alert_on_mismatch"] = True

    compiled = compile_algorithm_pipeline(plan)
    assert any(step["engine"] == "easyocr" for step in compiled.get("ocr_steps", []))
    session = RuntimeSession(compiled)

    # 帧 1-2：加油枪正常插入 1#仓（重叠 2.5s，仓号 1#仓在白名单内）-> 触发 nozzle_inserted_confirmed，无 OCR 异常
    f1 = session.process_frame({
        "frame_index": 1,
        "timestamp_ms": 0,
        "detections": [
            {"class_name": "fuel_nozzle", "bbox_xywhn": [0.50, 0.48, 0.12, 0.16]},
            {"class_name": "tank_compartment", "bbox_xywhn": [0.50, 0.52, 0.18, 0.14], "ocr_text": "1#仓"},
        ],
    })
    f2 = session.process_frame({
        "frame_index": 2,
        "timestamp_ms": 2500,
        "detections": [
            {"class_name": "fuel_nozzle", "bbox_xywhn": [0.50, 0.48, 0.12, 0.16]},
            {"class_name": "tank_compartment", "bbox_xywhn": [0.50, 0.52, 0.18, 0.14], "ocr_text": "1#仓"},
        ],
    })
    codes = [e["event_code"] for e in f1["events"] + f2["events"]]
    assert "nozzle_inserted_confirmed" in codes
    assert "compartment_code_mismatch" not in codes
    assert "nozzle_not_inserted_alert" not in codes

    # 帧 3-4：加油枪偏移未插入仓口 + 仓位号误插到了不在白名单的 9#仓 -> 同时报脱枪告警 + 仓位号不匹配
    f3 = session.process_frame({
        "frame_index": 3,
        "timestamp_ms": 4000,
        "detections": [
            {"class_name": "fuel_nozzle", "bbox_xywhn": [0.28, 0.30, 0.10, 0.14]},
            {"class_name": "tank_compartment", "bbox_xywhn": [0.60, 0.55, 0.16, 0.14], "ocr_text": "9#仓"},
        ],
    })
    f4 = session.process_frame({
        "frame_index": 4,
        "timestamp_ms": 7000,
        "detections": [
            {"class_name": "fuel_nozzle", "bbox_xywhn": [0.28, 0.30, 0.10, 0.14]},
            {"class_name": "tank_compartment", "bbox_xywhn": [0.60, 0.55, 0.16, 0.14], "ocr_text": "9#仓"},
        ],
    })
    codes_2 = [e["event_code"] for e in f3["events"] + f4["events"]]
    assert "nozzle_not_inserted_alert" in codes_2
    assert "compartment_code_mismatch" in codes_2


# ---------------------------------------------------------------------------
# 3. 多边形 ROI、拌线双向计数、超员/离岗、安全距离、停稳、时段控制
# ---------------------------------------------------------------------------

def test_polygon_roi_non_rectangular_accuracy():
    """三角形多边形 ROI：右上角 (0.75, 0.25) 在外接矩形内但不在三角形内，不应误触发。"""
    pipeline = compile_algorithm_pipeline({
        "targets": [{"class_name": "person", "prompt": "person"}],
        "regions": [{
            "region_id": "tri_zone",
            "name": "三角禁区",
            "points": [[0.1, 0.1], [0.1, 0.9], [0.9, 0.9]],
        }],
        "rules": [{
            "rule_id": "r_enter",
            "rule_type": "region_enter",
            "event_code": "entered_tri",
            "target_class": "person",
            "region_id": "tri_zone",
        }],
    })
    session = RuntimeSession(pipeline)
    # 右上角在多边形外部
    r1 = session.process_frame({
        "frame_index": 1, "timestamp_ms": 0,
        "detections": [{"class_name": "person", "bbox_xywhn": [0.75, 0.25, 0.08, 0.12]}],
    })
    assert r1["events"] == []
    # 左下角在三角形内部
    r2 = session.process_frame({
        "frame_index": 2, "timestamp_ms": 1000,
        "detections": [{"class_name": "person", "bbox_xywhn": [0.25, 0.75, 0.08, 0.12]}],
    })
    assert len(r2["events"]) == 1
    assert r2["events"][0]["event_code"] == "entered_tri"


def test_line_crossing_bidirectional_counting():
    pipeline = compile_algorithm_pipeline({
        "targets": [{"class_name": "person", "prompt": "person"}],
        "lines": [{"line_id": "gate", "name": "通道拌线", "points": [[0.5, 0.1], [0.5, 0.9]]}],
        "rules": [{
            "rule_id": "r_line",
            "rule_type": "line_crossing",
            "event_code": "gate_crossed",
            "target_class": "person",
            "line_id": "gate",
            "direction": "both",
        }],
    })
    session = RuntimeSession(pipeline)
    session.process_frame({"frame_index": 1, "timestamp_ms": 0, "detections": [{"class_name": "person", "bbox_xywhn": [0.35, 0.5, 0.08, 0.12]}]})
    # 从左向右跨越
    res_cross_1 = session.process_frame({"frame_index": 2, "timestamp_ms": 1000, "detections": [{"class_name": "person", "bbox_xywhn": [0.65, 0.5, 0.08, 0.12]}]})
    assert len(res_cross_1["events"]) == 1
    assert res_cross_1["events"][0]["payload"]["total_count"] == 1
    dir1 = res_cross_1["events"][0]["payload"]["direction"]
    # 再从右向左跨回
    res_cross_2 = session.process_frame({"frame_index": 3, "timestamp_ms": 2000, "detections": [{"class_name": "person", "bbox_xywhn": [0.35, 0.5, 0.08, 0.12]}]})
    assert len(res_cross_2["events"]) == 1
    assert res_cross_2["events"][0]["payload"]["total_count"] == 2
    assert res_cross_2["events"][0]["payload"]["direction"] != dir1


def test_region_count_overcrowding_and_absence():
    pipeline = compile_algorithm_pipeline({
        "targets": [{"class_name": "person", "prompt": "person"}],
        "regions": [{"region_id": "post", "name": "值班岗", "bbox_xywhn": [0.5, 0.5, 0.6, 0.6]}],
        "rules": [
            {
                "rule_id": "r_over",
                "rule_type": "region_count_threshold",
                "event_code": "overcrowded",
                "target_class": "person",
                "region_id": "post",
                "operator": ">=",
                "threshold": 2,
                "duration_seconds": 2,
            },
            {
                "rule_id": "r_absent",
                "rule_type": "region_count_threshold",
                "event_code": "post_absent",
                "target_class": "person",
                "region_id": "post",
                "operator": "==",
                "threshold": 0,
                "duration_seconds": 3,
            },
        ],
    })
    session = RuntimeSession(pipeline)
    # 2 人持续 2.5s -> 超员
    session.process_frame({"frame_index": 1, "timestamp_ms": 0, "detections": [
        {"class_name": "person", "bbox_xywhn": [0.4, 0.5, 0.1, 0.2]},
        {"class_name": "person", "bbox_xywhn": [0.6, 0.5, 0.1, 0.2]},
    ]})
    r2 = session.process_frame({"frame_index": 2, "timestamp_ms": 2500, "detections": [
        {"class_name": "person", "bbox_xywhn": [0.4, 0.5, 0.1, 0.2]},
        {"class_name": "person", "bbox_xywhn": [0.6, 0.5, 0.1, 0.2]},
    ]})
    assert [e["event_code"] for e in r2["events"]] == ["overcrowded"]

    # 无人持续 3.5s -> 离岗
    session.process_frame({"frame_index": 3, "timestamp_ms": 3000, "detections": []})
    r4 = session.process_frame({"frame_index": 4, "timestamp_ms": 6500, "detections": []})
    assert [e["event_code"] for e in r4["events"]] == ["post_absent"]


def test_object_proximity_stationary_and_active_hours():
    pipeline = compile_algorithm_pipeline({
        "targets": [
            {"class_name": "person", "prompt": "person"},
            {"class_name": "forklift", "prompt": "forklift"},
        ],
        "rules": [
            {
                "rule_id": "r_prox",
                "rule_type": "object_proximity",
                "event_code": "person_near_forklift",
                "target_class": "person",
                "secondary_class": "forklift",
                "max_distance_norm": 0.15,
                "duration_seconds": 1,
                "active_hours": ["22:00", "06:00"],
            },
            {
                "rule_id": "r_stat",
                "rule_type": "object_stationary",
                "event_code": "forklift_parked",
                "target_class": "forklift",
                "duration_seconds": 2,
            },
        ],
    })
    session = RuntimeSession(pipeline)
    # 白天 14:00 -> active_hours 过滤掉 r_prox，但 r_stat 正常计数
    session.process_frame({
        "frame_index": 1, "timestamp_ms": 0, "clock_hhmm": "14:00",
        "detections": [
            {"class_name": "person", "bbox_xywhn": [0.50, 0.50, 0.08, 0.16]},
            {"class_name": "forklift", "bbox_xywhn": [0.55, 0.50, 0.16, 0.16]},
        ],
    })
    day_res = session.process_frame({
        "frame_index": 2, "timestamp_ms": 2500, "clock_hhmm": "14:00",
        "detections": [
            {"class_name": "person", "bbox_xywhn": [0.50, 0.50, 0.08, 0.16]},
            {"class_name": "forklift", "bbox_xywhn": [0.55, 0.50, 0.16, 0.16]},
        ],
    })
    day_codes = [e["event_code"] for e in day_res["events"]]
    assert "forklift_parked" in day_codes
    assert "person_near_forklift" not in day_codes

    # 夜间 23:30 -> 跨零点生效，触发人车过近
    session.process_frame({
        "frame_index": 3, "timestamp_ms": 3000, "clock_hhmm": "23:30",
        "detections": [
            {"class_name": "person", "bbox_xywhn": [0.50, 0.50, 0.08, 0.16]},
            {"class_name": "forklift", "bbox_xywhn": [0.55, 0.50, 0.16, 0.16]},
        ],
    })
    night_res = session.process_frame({
        "frame_index": 4, "timestamp_ms": 4500, "clock_hhmm": "23:30",
        "detections": [
            {"class_name": "person", "bbox_xywhn": [0.50, 0.50, 0.08, 0.16]},
            {"class_name": "forklift", "bbox_xywhn": [0.55, 0.50, 0.16, 0.16]},
        ],
    })
    assert "person_near_forklift" in [e["event_code"] for e in night_res["events"]]


# ---------------------------------------------------------------------------
# 4. 自定义 Python 规则 AST 安全沙箱
# ---------------------------------------------------------------------------

def test_custom_python_rule_execution_and_security():
    valid_code = (
        "def evaluate_custom(tracks, regions, frame_meta):\n"
        "    out = []\n"
        "    for t in tracks:\n"
        "        if t.get('class_name') == 'tank_compartment' and t.get('confidence', 0) > 0.8:\n"
        "            out.append({'track_id': t.get('track_id'), 'class_name': 'tank_compartment', 'payload': {'ok': True}})\n"
        "    return out\n"
    )
    ok, err = validate_custom_rule_code(valid_code)
    assert ok, err

    pipeline = compile_algorithm_pipeline({
        "targets": [{"class_name": "tank_compartment", "prompt": "tank compartment"}],
        "rules": [{
            "rule_id": "r_custom",
            "rule_type": "custom_python_rule",
            "event_code": "custom_compartment_ok",
            "code": valid_code,
        }],
    })
    session = RuntimeSession(pipeline)
    res = session.process_frame({
        "frame_index": 1, "timestamp_ms": 0,
        "detections": [{"class_name": "tank_compartment", "bbox_xywhn": [0.5, 0.5, 0.2, 0.2], "confidence": 0.95}],
    })
    assert len(res["events"]) == 1
    assert res["events"][0]["event_code"] == "custom_compartment_ok"
    assert res["events"][0]["payload"]["ok"] is True

    # 严格拦截恶意逃逸
    malicious_samples = [
        "import os\ndef evaluate_custom(tracks, regions, frame_meta):\n    return []\n",
        "def evaluate_custom(tracks, regions, frame_meta):\n    return open('/etc/passwd').read()\n",
        "def evaluate_custom(tracks, regions, frame_meta):\n    return ().__class__.__mro__\n",
        "def evaluate_custom(tracks, regions, frame_meta):\n    return eval('1+1')\n",
        "def evaluate_custom(tracks, regions, frame_meta):\n    return __import__('subprocess')\n",
    ]
    for bad in malicious_samples:
        ok, err = validate_custom_rule_code(bad)
        assert not ok, f"恶意代码必须被拦截: {bad}"


# ---------------------------------------------------------------------------
# 5. 算子注册表、大白话描述与工程包导出验证
# ---------------------------------------------------------------------------

def test_operator_registry_and_package_export():
    assert len(SUPPORTED_RULE_TYPES) == 11
    prompt_block = build_operator_prompt_block()
    assert "flanking_both_sides" in prompt_block
    assert "custom_python_rule" in prompt_block

    desc = describe_rule_zh(
        {
            "rule_type": "co_occurrence_absence",
            "name": "缺少三角木告警",
            "target_class": "tire",
            "required_class": "wheel_chock",
            "spatial_relation": "flanking_both_sides",
            "trigger_when": "absent",
            "require_stationary": True,
            "stationary_seconds": 3,
            "duration_seconds": 3,
            "cooldown_seconds": 30,
        },
        target_labels={"tire": "轮胎", "wheel_chock": "三角木"},
    )
    assert "停稳" in desc and "三角木" in desc and "冷却 30 秒" in desc

    plan = build_algorithm_plan("油库识别车辆停稳后轮胎前后是否放置三角木", None)
    compiled = compile_algorithm_pipeline(plan)
    with tempfile.TemporaryDirectory() as tmpdir:
        exported = export_algorithm_package("test_oil_task", compiled, {}, Path(tmpdir))
        assert Path(exported["pipeline_path"]).exists()
        assert (Path(tmpdir) / "pipeline" / "event_engine.py").exists()
        assert "flanking_both_sides" in (Path(tmpdir) / "pipeline" / "event_engine.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 6. FastAPI 接口测试：GET /rule-operators & PUT /plan/{task_id}/rules
# ---------------------------------------------------------------------------

def test_algorithm_rules_api_endpoints(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from models.database import get_db
    from models.db import Base, Task
    from routers.algorithm import router as algo_router
    from routers.auth import require_auth

    db_file = tmp_path / "rules_api.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def _override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app = FastAPI()
    app.include_router(algo_router)
    app.dependency_overrides[require_auth] = lambda: {"user_id": 1, "username": "tester", "role": "user"}
    app.dependency_overrides[get_db] = _override_get_db

    db = TestingSessionLocal()
    try:
        plan = build_algorithm_plan("油库车辆停稳后检测轮胎前后三角木", None)
        task = Task(
            id="task-oil-rules",
            name="油库三角木规则测试",
            owner_user_id=1,
            algorithm_plan=plan,
            algorithm_plan_status="draft",
        )
        db.add(task)
        db.commit()
    finally:
        db.close()

    client = TestClient(app)

    # 1. GET /api/algorithm/rule-operators
    r_ops = client.get("/api/algorithm/rule-operators")
    assert r_ops.status_code == 200
    ops = r_ops.json()["data"]["operators"]
    assert len(ops) == 11
    assert any(o["rule_type"] == "co_occurrence_absence" for o in ops)

    # 2. PUT /api/algorithm/plan/{task_id}/rules（合法更新多边形 + 拌线 + 规则）
    r_put = client.put(
        "/api/algorithm/plan/task-oil-rules/rules",
        json={
            "regions": [
                {"region_id": "bay_poly", "name": "发油台1号位", "points": [[0.1, 0.2], [0.9, 0.2], [0.9, 0.9], [0.1, 0.9]]}
            ],
            "lines": [
                {"line_id": "entry_line", "name": "进站线", "points": [[0.2, 0.5], [0.8, 0.5]]}
            ],
            "rules": [
                {
                    "rule_id": "rule_chock_1",
                    "rule_type": "co_occurrence_absence",
                    "event_code": "missing_wheel_chock",
                    "name": "停稳缺三角木",
                    "target_class": "tire",
                    "required_class": "wheel_chock",
                    "spatial_relation": "flanking_both_sides",
                    "trigger_when": "absent",
                    "region_id": "bay_poly",
                    "require_stationary": True,
                    "stationary_seconds": 4,
                    "duration_seconds": 3,
                    "cooldown_seconds": 25,
                }
            ],
        },
    )
    assert r_put.status_code == 200, r_put.text
    data = r_put.json()["data"]
    assert data["pipeline_config"]["rules"][0]["stationary_seconds"] == 4
    assert data["pipeline_config"]["regions"][0]["shape"] == "polygon"
    assert len(data["pipeline_config"]["lines"]) == 1
    assert len(data["algorithm_plan"]["implementation_steps_zh"]) == 4

    # 3. PUT 非法自定义脚本必须返回 400
    r_bad = client.put(
        "/api/algorithm/plan/task-oil-rules/rules",
        json={
            "rules": [
                {
                    "rule_id": "bad_custom",
                    "rule_type": "custom_python_rule",
                    "event_code": "hack",
                    "code": "import os\ndef evaluate_custom(t, r, m): return []",
                }
            ]
        },
    )
    assert r_bad.status_code == 400

    # 4. POST /api/algorithm/recommend-preset
    r_preset = client.post(
        "/api/algorithm/recommend-preset",
        json={
            "user_description": "油库车辆停稳后检测轮胎前后是否有三角木",
            "device_profile_id": "embedded_high",
            "gpu_info": {"device": "cuda", "name": "RTX 4090", "totalMemoryGB": 24},
            "image_count": 120,
        },
    )
    assert r_preset.status_code == 200
    rec = r_preset.json()["data"]["recommendations"]
    assert rec["detection_engine"]["value"] == "yoloe"
    assert rec["vqa_quality_check"]["enabled"] is True
    assert rec["vqa_quality_check"]["engine"] == "vlm_api"
    assert rec["sam2_seg_enabled"]["value"] is False
    assert rec["base_model"]["value"] == "yolo26s.pt"


def test_preset_recommender_scenarios_and_run_video_syntax():
    from services.preset_recommender import recommend_system_preset

    # CPU 无显卡：使用 YOLOE-26 且默认跳过 VQA
    cpu_preset = recommend_system_preset(
        user_description="走廊人员闯入监测",
        device_profile_id="laptop_cpu",
        gpu_info={"device": "cpu", "totalMemoryGB": 0},
        image_count=30,
    )
    assert cpu_preset["recommendations"]["detection_engine"]["value"] == "yoloe"
    assert cpu_preset["recommendations"]["vqa_quality_check"]["enabled"] is False
    assert cpu_preset["recommendations"]["base_model"]["value"] == "yolo26n.pt"

    # 分割场景 + GPU：自动开启 SAM 2.1 并选 yolo26s-seg 底座
    seg_preset = recommend_system_preset(
        user_description="油库地面油污泄漏面积分割识别",
        device_profile_id="desktop_gpu",
        gpu_info={"device": "cuda", "totalMemoryGB": 24},
        image_count=100,
    )
    assert seg_preset["recommendations"]["sam2_seg_enabled"]["value"] is True
    assert seg_preset["recommendations"]["base_model"]["value"] == "yolo26s-seg.pt"

    # 已导入人工标注：跳过打标与 VQA
    pre_preset = recommend_system_preset(
        user_description="加油枪仓位识别",
        device_profile_id="embedded_low",
        gpu_info={"device": "cuda", "totalMemoryGB": 8},
        image_count=200,
        has_pre_annotations=True,
    )
    assert pre_preset["recommendations"]["labeling_route"]["value"] == "skip_pre_annotated"
    assert pre_preset["recommendations"]["vqa_quality_check"]["enabled"] is False
    assert pre_preset["recommendations"]["base_model"]["value"] == "yolo26n.pt"

    # 校验导出的 run_video.py Python 语法完整有效
    plan = build_algorithm_plan("油库识别车辆停稳后轮胎前后是否放置三角木", None)
    compiled = compile_algorithm_pipeline(plan)
    with tempfile.TemporaryDirectory() as tmpdir:
        exported = export_algorithm_package("test_video_pkg", compiled, {}, Path(tmpdir))
        video_script = Path(exported["video_entrypoint_path"])
        assert video_script.exists()
        compile(video_script.read_text(encoding="utf-8"), str(video_script), "exec")

