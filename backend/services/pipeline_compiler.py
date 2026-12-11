from __future__ import annotations

from typing import Any, Dict, List

from services.rule_operators import SUPPORTED_RULE_TYPES, describe_rule_zh


def _recommended_model(targets: List[Dict[str, Any]], plan: Dict[str, Any] | None = None) -> str:
    # 优先从 VLM model_pipeline 获取
    plan = plan or {}
    for step in plan.get("model_pipeline", []):
        if step.get("role") in ("primary_detector", "secondary_detector"):
            model_id = step.get("recommended_model_id")
            if model_id:
                return model_id
    if len(targets) >= 4:
        return "yolo11m.pt"
    return "yolo11s.pt"


def _build_detectors(targets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    target_classes = [target["class_name"] for target in targets if target.get("class_name")]
    return [
        {
            "detector_id": "primary_detector",
            "detector_type": "yolo",
            "target_classes": target_classes,
            "prompt_bindings": {
                target["class_name"]: target.get("prompt", target["class_name"])
                for target in targets
                if target.get("class_name")
            },
        }
    ]


def _build_trackers(training_requirements: Dict[str, Any], rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    needs_tracking = bool(training_requirements.get("tracking_required", False))
    if not needs_tracking:
        # 若包含时序/越线/停稳/配对规则，自动启用轻量跟踪
        tracking_rule_types = {
            "region_presence_duration",
            "cross_region_transition",
            "line_crossing",
            "object_stationary",
            "co_occurrence_absence",
            "object_proximity",
        }
        needs_tracking = any(r.get("rule_type") in tracking_rule_types for r in rules)

    if not needs_tracking:
        return []
    return [
        {
            "tracker_id": "primary_tracker",
            "tracker_type": "bytetrack",
            "source_detector_id": "primary_detector",
        }
    ]


def _normalize_regions(regions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """标准化区域列表：若有多边形 points 但缺少 bbox_xywhn，自动计算外接矩形供兼容展示。"""
    normalized: List[Dict[str, Any]] = []
    for idx, region in enumerate(regions or [], start=1):
        item = dict(region)
        item.setdefault("region_id", f"region_{idx}")
        item.setdefault("name", f"区域{idx}")
        points = item.get("points")
        if isinstance(points, list) and len(points) >= 3:
            xs = [float(p[0]) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
            ys = [float(p[1]) for p in points if isinstance(p, (list, tuple)) and len(p) >= 2]
            if xs and ys and not item.get("bbox_xywhn"):
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                item["bbox_xywhn"] = [
                    round((min_x + max_x) / 2, 4),
                    round((min_y + max_y) / 2, 4),
                    round(max(max_x - min_x, 0.01), 4),
                    round(max(max_y - min_y, 0.01), 4),
                ]
            item.setdefault("shape", "polygon")
        else:
            item.setdefault("shape", "rectangle")
        normalized.append(item)
    return normalized


def _normalize_lines(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for idx, line in enumerate(lines or [], start=1):
        item = dict(line)
        item.setdefault("line_id", f"line_{idx}")
        item.setdefault("name", f"拌线{idx}")
        if not item.get("points") or len(item["points"]) < 2:
            item["points"] = [[0.2, 0.5], [0.8, 0.5]]
        normalized.append(item)
    return normalized


def _duration_fields(source: Dict[str, Any]) -> Dict[str, Any]:
    if source.get("duration_ms") is not None:
        ms = int(source.get("duration_ms") or 0)
        return {"duration_seconds": ms // 1000, "duration_ms": ms}
    duration_seconds = int(source.get("duration_seconds", 0) or 0)
    return {
        "duration_seconds": duration_seconds,
        "duration_ms": duration_seconds * 1000,
    }


def _infer_rule_type(event: Dict[str, Any], trigger: Dict[str, Any]) -> str:
    explicit = event.get("rule_type") or event.get("event_type") or trigger.get("rule_type")
    if explicit and str(explicit) in SUPPORTED_RULE_TYPES:
        return str(explicit)
    if trigger.get("line_id") or trigger.get("points"):
        return "line_crossing"
    if trigger.get("required_class") or trigger.get("companion_class"):
        return "co_occurrence_absence"
    if trigger.get("secondary_class") or trigger.get("class_b"):
        return "object_proximity"
    if trigger.get("match_mode") or trigger.get("pattern") or trigger.get("values"):
        return "ocr_or_code_match"
    if trigger.get("operator") and trigger.get("threshold") is not None:
        return "region_count_threshold"
    if trigger.get("code"):
        return "custom_python_rule"
    if trigger.get("from_region_id") and trigger.get("to_region_id"):
        return "cross_region_transition"
    if trigger.get("stationary_only") or trigger.get("max_displacement") is not None:
        return "object_stationary"
    if trigger.get("temporal_constraint_id"):
        return "region_presence_duration"
    if explicit:
        return str(explicit)
    return "region_presence_duration"


def _copy_optional_modifiers(rule: Dict[str, Any], source: Dict[str, Any]) -> None:
    for mod_key in ("min_consecutive_frames", "cooldown_seconds", "active_hours", "name", "description_zh"):
        if source.get(mod_key) is not None and mod_key not in rule:
            rule[mod_key] = source[mod_key]


def _normalize_v2_rule(raw_rule: Dict[str, Any], index: int) -> Dict[str, Any]:
    rule_type = str(raw_rule.get("rule_type") or raw_rule.get("event_type") or "region_presence_duration")
    if rule_type not in SUPPORTED_RULE_TYPES:
        rule_type = _infer_rule_type(raw_rule, raw_rule)

    rule: Dict[str, Any] = {
        "rule_id": raw_rule.get("rule_id") or f"rule_{index}",
        "rule_type": rule_type,
        "event_code": raw_rule.get("event_code") or f"event_{index}",
        "target_class": raw_rule.get("target_class"),
    }
    if raw_rule.get("name"):
        rule["name"] = raw_rule["name"]

    # 透传所有算子专属字段
    allowed_fields = (
        "region_id",
        "companion_region_id",
        "from_region_id",
        "to_region_id",
        "line_id",
        "points",
        "direction",
        "operator",
        "threshold",
        "required_class",
        "companion_class",
        "spatial_relation",
        "trigger_when",
        "min_count",
        "max_distance_norm",
        "min_distance_norm",
        "proximity_mode",
        "min_iou",
        "axis",
        "require_stationary",
        "stationary_seconds",
        "stationary_ms",
        "max_displacement",
        "secondary_class",
        "class_b",
        "match_mode",
        "pattern",
        "values",
        "alert_on_mismatch",
        "alert_on_empty",
        "code",
        "description_zh",
        "min_consecutive_frames",
        "cooldown_seconds",
        "active_hours",
    )
    for key in allowed_fields:
        if raw_rule.get(key) is not None:
            rule[key] = raw_rule[key]

    if raw_rule.get("duration_seconds") is not None or raw_rule.get("duration_ms") is not None:
        rule.update(_duration_fields(raw_rule))
    elif rule_type in {"region_presence_duration", "object_stationary"}:
        rule.update({"duration_seconds": 3, "duration_ms": 3000})

    return rule


def _build_rules(plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    # 优先使用 R1/R2 结构的 plan["rules"]
    raw_rules = plan.get("rules")
    if isinstance(raw_rules, list) and len(raw_rules) > 0:
        return [_normalize_v2_rule(r, idx) for idx, r in enumerate(raw_rules, start=1)]

    # 向后兼容 v1 plan["events"] + plan["temporal_constraints"]
    rules: List[Dict[str, Any]] = []
    temporal_constraints = {
        item["constraint_id"]: item
        for item in plan.get("temporal_constraints", [])
        if item.get("constraint_id")
    }

    for index, event in enumerate(plan.get("events", []), start=1):
        trigger = event.get("trigger", {})
        temporal_constraint = temporal_constraints.get(trigger.get("temporal_constraint_id", ""), {})
        rule_type = _infer_rule_type(event, trigger)
        merged = {**trigger, **event}
        merged["rule_type"] = rule_type
        merged["rule_id"] = event.get("rule_id") or f"rule_{index}"
        merged["event_code"] = event.get("event_code") or f"event_{index}"
        if temporal_constraint and merged.get("duration_seconds") is None and merged.get("duration_ms") is None:
            merged.update(_duration_fields(temporal_constraint))

        rule = _normalize_v2_rule(merged, index)
        _copy_optional_modifiers(rule, trigger)
        _copy_optional_modifiers(rule, event)
        rules.append(rule)
    return rules


def _build_ocr_steps(model_pipeline: List[Dict[str, Any]], rules: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    steps = []
    for step in model_pipeline or []:
        if step.get("role") == "ocr":
            steps.append(
                {
                    "step_id": step.get("step_id", "ocr_step"),
                    "engine": step.get("recommended_model_id", "easyocr"),
                    "languages": step.get("languages", ["ch_sim", "en"]),
                    "target_classes": step.get("target_classes", []),
                }
            )
    if not steps and any(r.get("rule_type") == "ocr_or_code_match" for r in rules):
        ocr_targets = sorted({r.get("target_class") for r in rules if r.get("rule_type") == "ocr_or_code_match" and r.get("target_class")})
        steps.append(
            {
                "step_id": "auto_ocr_step",
                "engine": "easyocr",
                "languages": ["ch_sim", "en"],
                "target_classes": ocr_targets,
            }
        )
    return steps


def compile_algorithm_pipeline(plan: Dict[str, Any]) -> Dict[str, Any]:
    targets = plan.get("targets", [])
    training_requirements = plan.get("training_requirements", {})
    model_pipeline = plan.get("model_pipeline", [])
    training_strategy = plan.get("training_strategy", {})

    regions = _normalize_regions(plan.get("regions", []))
    lines = _normalize_lines(plan.get("lines", []))
    rules = _build_rules(plan)

    regions_by_id = {r["region_id"]: r for r in regions if r.get("region_id")}
    lines_by_id = {ln["line_id"]: ln for ln in lines if ln.get("line_id")}
    target_labels = {
        t.get("class_name"): t.get("label_zh") or t.get("description") or t.get("class_name")
        for t in targets
        if t.get("class_name")
    }

    # 为每条规则补齐可读的中文说明
    for rule in rules:
        if not rule.get("description_zh"):
            rule["description_zh"] = describe_rule_zh(
                rule,
                regions_by_id=regions_by_id,
                lines_by_id=lines_by_id,
                target_labels=target_labels,
            )

    # 确定训练模式
    train_mode = training_strategy.get("train_mode_recommendation", "local")
    if train_mode in ("cloud_ssh", "cloud_autodl"):
        train_mode = "cloud"

    # 确定导出格式
    export_formats = ["onnx"]
    for step in model_pipeline:
        if step.get("role") in ("primary_detector", "secondary_detector"):
            from services.model_registry import get_model_registry
            registry = get_model_registry()
            model = registry.get_model(step.get("recommended_model_id", ""))
            if model:
                export_formats = model.export_formats[:3]
            break

    event_codes = list(
        dict.fromkeys(
            [r.get("event_code") for r in rules if r.get("event_code")]
            + [e.get("event_code") for e in plan.get("events", []) if e.get("event_code")]
        )
    )

    result: Dict[str, Any] = {
        "version": "v1",
        "rule_engine_version": "v2",
        "metadata": {
            "summary": plan.get("summary_zh") or plan.get("summary", ""),
            "scenario_type": plan.get("scenario_type", "custom_event_monitoring"),
            "confidence": plan.get("confidence"),
            "difficulty_level": plan.get("difficulty_level"),
            "implementation_steps_zh": plan.get("implementation_steps_zh") or [],
        },
        "inputs": {
            "runtime_modes": plan.get("runtime_modes", ["offline", "stream"]),
        },
        "detectors": _build_detectors(targets),
        "trackers": _build_trackers(training_requirements, rules),
        "regions": regions,
        "lines": lines,
        "temporal_windows": plan.get("temporal_constraints", []),
        "rules": rules,
        "outputs": [
            {
                "output_id": "primary_event_output",
                "type": "event_stream",
                "event_codes": event_codes,
            }
        ],
        "packaging": {
            "format": "project_bundle",
            "entrypoint": "run_pipeline.py",
            "config_path": "pipeline.json",
        },
        "training_recommendation": {
            "recommended_model": _recommended_model(targets, plan),
            "train_mode": train_mode,
            "export_formats": export_formats,
            "requires_detector_training": training_requirements.get("detector_training_required", False),
        },
    }

    ocr_steps = _build_ocr_steps(model_pipeline, rules)
    if ocr_steps:
        result["ocr_steps"] = ocr_steps

    if model_pipeline:
        result["model_pipeline"] = model_pipeline

    if plan.get("signal_config"):
        result["signal_config"] = plan["signal_config"]

    return result
