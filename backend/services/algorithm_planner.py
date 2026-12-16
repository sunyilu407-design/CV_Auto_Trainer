import re
from typing import Any, Dict, List, Optional


def _unique_non_empty(items: List[str]) -> List[str]:
    unique_items: List[str] = []
    for item in items:
        value = item.strip()
        if value and value not in unique_items:
            unique_items.append(value)
    return unique_items


def _is_oil_nozzle_compartment_scene(user_description: str) -> bool:
    """仅当用户明确同时提到加油枪/鹤管与仓位/插入配对逻辑时才视为插枪仓位配对场景，不再泛化劫持。"""
    return any(tok in user_description for tok in ("加油枪", "鹤管", "油枪", "发油", "插枪")) and any(
        tok in user_description for tok in ("仓位", "仓口", "插入", "插枪", "对位")
    )


def _is_wheel_chock_pairing_scene(user_description: str) -> bool:
    """仅当用户明确要求「轮胎/停稳 + 缺少/未放/前后配对」时才推导成对缺失规则；单纯说「识别三角木」绝不强行加轮胎！"""
    has_chock = any(tok in user_description for tok in ("三角木", "轮挡", "车轮挡块", "止轮器", "wheel_chock"))
    has_pairing_intent = any(
        tok in user_description for tok in ("轮胎", "车轮", "停稳", "前后", "两侧", "未放", "缺少", "是否放置", "有没有放")
    )
    return has_chock and has_pairing_intent


def _is_wheel_chock_scene(user_description: str) -> bool:
    return _is_wheel_chock_pairing_scene(user_description)


def _detect_scenario_type(user_description: str) -> str:
    desc = user_description.lower()
    if _is_wheel_chock_pairing_scene(user_description):
        return "safety_compliance"
    if _is_oil_nozzle_compartment_scene(user_description):
        return "safety_compliance"
    if any(token in user_description for token in ("占位", "占用", "空位", "货位")):
        return "occupancy_monitoring"
    if any(token in user_description for token in ("安全帽", "工帽", "反光衣", "劳保", "静电接地")):
        return "safety_compliance"
    if any(token in user_description for token in ("超员", "离岗", "人数", "计数")):
        return "object_counting"
    if any(token in user_description for token in ("停车", "违停")):
        return "parking_violation"
    if any(token in user_description for token in ("闯入", "进入区域", "越线", "拌线")):
        return "intrusion_monitoring"
    if "滞留" in user_description:
        return "dwell_time_monitoring"
    if "tracking" in desc or "track" in desc:
        return "object_tracking"
    return "custom_event_monitoring"


def _extract_duration_seconds(user_description: str) -> int:
    match = re.search(r"(\d+)\s*秒", user_description)
    if match:
        return max(1, int(match.group(1)))

    minute_match = re.search(r"(\d+)\s*分", user_description)
    if minute_match:
        return max(1, int(minute_match.group(1)) * 60)

    return 3


def _build_event_code(scenario_type: str) -> str:
    mapping = {
        "occupancy_monitoring": "occupancy_detected",
        "parking_violation": "parking_violation_detected",
        "intrusion_monitoring": "intrusion_detected",
        "dwell_time_monitoring": "dwell_timeout_detected",
        "object_tracking": "tracking_event_detected",
    }
    return mapping.get(scenario_type, "custom_event_detected")


def _build_targets(vlm_result: Optional[Dict[str, Any]], user_description: str = "") -> List[Dict[str, Any]]:
    classes = []
    if vlm_result and isinstance(vlm_result.get("classes"), list):
        classes = vlm_result["classes"]

    targets: List[Dict[str, Any]] = []
    for item in classes:
        class_name = item.get("class_name", "target")
        targets.append(
            {
                "class_name": class_name,
                "display_name_zh": item.get("display_name_zh") or class_name,
                "prompt": item.get("prompt", class_name),
                "role": "primary_subject" if not targets else "context_subject",
                "requires_training": True,
            }
        )

    if not targets and user_description:
        if _is_wheel_chock_scene(user_description):
            targets = [
                {
                    "class_name": "tire",
                    "display_name_zh": "油罐车轮胎",
                    "prompt": "truck tire wheel",
                    "role": "primary_subject",
                    "requires_training": True,
                },
                {
                    "class_name": "wheel_chock",
                    "display_name_zh": "三角木",
                    "prompt": "wheel chock wedge block",
                    "role": "context_subject",
                    "requires_training": True,
                },
            ]
        elif _is_oil_nozzle_compartment_scene(user_description):
            targets = [
                {
                    "class_name": "fuel_nozzle",
                    "display_name_zh": "加油枪/鹤管",
                    "prompt": "fuel loading arm nozzle pipe",
                    "role": "primary_subject",
                    "requires_training": True,
                },
                {
                    "class_name": "tank_compartment",
                    "display_name_zh": "油罐车仓口",
                    "prompt": "tanker truck top compartment hatch opening",
                    "role": "context_subject",
                    "requires_training": True,
                },
            ]
    return targets


def _extract_region_labels(user_description: str) -> List[str]:
    labels = re.findall(r"([A-Za-z0-9一二三四五六七八九十甲乙丙丁]+区)", user_description)
    unique_labels: List[str] = []
    for label in labels:
        if label not in unique_labels:
            unique_labels.append(label)
    return unique_labels


def _region_id_from_label(label: str, index: int) -> str:
    latin_match = re.fullmatch(r"([A-Za-z0-9]+)区", label)
    if latin_match:
        return f"zone_{latin_match.group(1).lower()}"
    chinese_map = {
        "一区": "zone_1",
        "二区": "zone_2",
        "三区": "zone_3",
        "四区": "zone_4",
        "五区": "zone_5",
    }
    if label in chinese_map:
        return chinese_map[label]
    return "primary_region" if index == 0 else f"region_{index + 1}"


def _build_regions(user_description: str) -> List[Dict[str, Any]]:
    labels = _extract_region_labels(user_description)
    if not labels:
        return [
            {
                "region_id": "primary_region",
                "name": "主监测区域",
                "source": "user_defined",
                "required": True,
            }
        ]

    return [
        {
            "region_id": _region_id_from_label(label, index),
            "name": label,
            "source": "user_defined",
            "required": True,
        }
        for index, label in enumerate(labels)
        ]


def _build_negotiation_regions(user_description: str, regions: List[Dict[str, Any]]) -> List[str]:
    mentions = re.findall(r"(?:进入|离开|在|从|到)([A-Za-z0-9\u4e00-\u9fff]{1,8}(?:区域|区))", user_description)
    if mentions:
        return _unique_non_empty(mentions)

    named_regions = [
        region.get("name", "")
        for region in regions
        if region.get("name") and region.get("name") != "主监测区域"
    ]
    return _unique_non_empty(named_regions)


def _build_negotiation_objects(
    user_description: str,
    targets: List[Dict[str, Any]],
) -> List[str]:
    lowered = user_description.lower()
    objects: List[str] = []
    keyword_map = [
        (("人员", "员工", "行人", "person"), "人员"),
        (("工帽", "安全帽", "helmet"), "工帽"),
        (("货箱", "货物箱", "cargo_box", "box"), "货箱"),
        (("仓位", "货位", "slot", "rack_slot"), "仓位"),
        (("车辆", "汽车", "卡车", "truck", "car", "vehicle"), "车辆"),
    ]

    for tokens, label in keyword_map:
        if any(token in user_description or token in lowered for token in tokens):
            objects.append(label)

    for target in targets:
        class_name = str(target.get("class_name", "")).strip()
        prompt = str(target.get("prompt", "")).strip()
        if class_name and class_name != "target":
            objects.append(class_name)
        if prompt:
            objects.append(prompt)

    return _unique_non_empty(objects) or ["目标"]


def _build_negotiation_events(
    *,
    user_description: str,
    duration_seconds: int,
    regions: List[str],
    events: List[Dict[str, Any]],
) -> List[str]:
    summaries: List[str] = []
    primary_region = regions[0] if regions else "监测区域"
    secondary_region = regions[1] if len(regions) > 1 else None

    if any(token in user_description for token in ("进入", "闯入", "越线")):
        summaries.append(f"进入{primary_region}")
    if any(token in user_description for token in ("离开", "退出")):
        summaries.append(f"离开{primary_region}")
    if secondary_region and (("从" in user_description and "进入" in user_description) or "跨区" in user_description):
        summaries.append(f"从{primary_region}进入{secondary_region}")
    if any(token in user_description for token in ("持续", "滞留", "停留", "超时", "超过", "占位", "占用")):
        summaries.append(f"在{primary_region}停留{duration_seconds}秒告警")

    if summaries:
        return _unique_non_empty(summaries)

    return _unique_non_empty([str(item.get("name", "")).strip() for item in events]) or ["主事件"]


def _slugify_capability_token(token: str) -> str:
    token_map = {
        "人员": "person",
        "工帽": "helmet",
        "货箱": "cargo_box",
        "仓位": "slot",
        "车辆": "vehicle",
        "危险区域": "danger_zone",
    }
    if token in token_map:
        return token_map[token]

    slug = re.sub(r"[^a-z0-9]+", "_", token.lower()).strip("_")
    return slug or "custom"


def _build_negotiation_summary(
    *,
    user_description: str,
    targets: List[Dict[str, Any]],
    regions: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    duration_seconds: int,
) -> Dict[str, Any]:
    negotiation_regions = _build_negotiation_regions(user_description, regions)
    negotiation_objects = _build_negotiation_objects(user_description, targets)
    negotiation_events = _build_negotiation_events(
        user_description=user_description,
        duration_seconds=duration_seconds,
        regions=negotiation_regions,
        events=events,
    )

    return {
        "scenario_label": user_description,
        "objects": negotiation_objects,
        "regions": negotiation_regions,
        "duration_seconds": duration_seconds,
        "events": negotiation_events,
    }


def _build_capabilities(
    *,
    user_description: str,
    targets: List[Dict[str, Any]],
    negotiation_summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    capabilities: List[Dict[str, Any]] = []
    objects = negotiation_summary.get("objects", [])
    regions = negotiation_summary.get("regions", [])
    primary_object = next((item for item in objects if item not in {"工帽"}), None)
    primary_region = regions[0] if regions else "监测区域"

    if primary_object:
        capabilities.append(
            {
                "capability_id": f"detect_{_slugify_capability_token(primary_object)}",
                "label": f"识别{primary_object}",
                "trainable": True,
                "kind": "detection",
            }
        )
    elif targets:
        primary_target = targets[0].get("class_name", "target")
        capabilities.append(
            {
                "capability_id": f"detect_{_slugify_capability_token(str(primary_target))}",
                "label": f"识别{primary_target}",
                "trainable": True,
                "kind": "detection",
            }
        )

    if any(token in user_description for token in ("工帽", "安全帽")):
        capabilities.append(
            {
                "capability_id": "classify_helmet",
                "label": "判断是否佩戴工帽",
                "trainable": True,
                "kind": "classification",
            }
        )

    rule_label = f"{primary_region}停留规则"
    if any(token in user_description for token in ("进入", "闯入", "越线")) and not any(
        token in user_description for token in ("持续", "滞留", "停留", "超时", "超过", "占位", "占用")
    ):
        rule_label = f"{primary_region}进入告警规则"

    capabilities.append(
        {
            "capability_id": f"rule_{_slugify_capability_token(primary_region)}",
            "label": rule_label,
            "trainable": False,
            "kind": "rule",
        }
    )
    return capabilities


def _presence_event_code(scenario_type: str, region_id: str) -> str:
    if region_id == "primary_region":
        return _build_event_code(scenario_type)
    return f"dwell_{region_id}"


def _should_emit_presence_event(user_description: str, scenario_type: str) -> bool:
    return any(token in user_description for token in ("持续", "滞留", "停留", "超时", "超过", "占位", "占用")) or (
        scenario_type in {"occupancy_monitoring", "dwell_time_monitoring"}
    )


def _build_events(
    *,
    user_description: str,
    scenario_type: str,
    primary_target: str,
    regions: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    first_region_id = regions[0]["region_id"] if regions else "primary_region"
    second_region_id = regions[1]["region_id"] if len(regions) > 1 else None
    events: List[Dict[str, Any]] = []

    if any(token in user_description for token in ("进入", "闯入", "越线")):
        events.append(
            {
                "event_type": "region_enter",
                "event_code": f"entered_{first_region_id}",
                "name": "进入区域事件",
                "trigger": {
                    "target_class": primary_target,
                    "region_id": first_region_id,
                },
            }
        )

    if _should_emit_presence_event(user_description, scenario_type):
        events.append(
            {
                "event_type": "region_presence_duration",
                "event_code": _presence_event_code(scenario_type, first_region_id),
                "name": "持续停留事件",
                "trigger": {
                    "target_class": primary_target,
                    "region_id": first_region_id,
                    "temporal_constraint_id": "primary_duration",
                },
            }
        )

    if any(token in user_description for token in ("离开", "退出")):
        events.append(
            {
                "event_type": "region_exit",
                "event_code": f"left_{first_region_id}",
                "name": "离开区域事件",
                "trigger": {
                    "target_class": primary_target,
                    "region_id": first_region_id,
                },
            }
        )

    if second_region_id and (("从" in user_description and "进入" in user_description) or "跨区" in user_description):
        events.append(
            {
                "event_type": "cross_region_transition",
                "event_code": f"crossed_{first_region_id.split('zone_', 1)[-1]}_to_{second_region_id.split('zone_', 1)[-1]}",
                "name": "跨区域事件",
                "trigger": {
                    "target_class": primary_target,
                    "from_region_id": first_region_id,
                    "to_region_id": second_region_id,
                },
            }
        )

    if not events:
        events.append(
            {
                "event_type": "region_presence_duration",
                "event_code": _build_event_code(scenario_type),
                "name": "主事件",
                "trigger": {
                    "target_class": primary_target,
                    "region_id": first_region_id,
                    "temporal_constraint_id": "primary_duration",
                },
            }
        )

    return events


def _build_v2_rules_and_lines(
    *,
    user_description: str,
    scenario_type: str,
    targets: List[Dict[str, Any]],
    regions: List[Dict[str, Any]],
    events: List[Dict[str, Any]],
    duration_seconds: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """根据业务描述生成 R1 真实可执行的 rules + lines。"""
    rules: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []
    first_region_id = regions[0]["region_id"] if regions else "primary_region"
    target_names = [t.get("class_name", "") for t in targets if t.get("class_name")]
    primary_target = target_names[0] if target_names else "target"

    if _is_wheel_chock_pairing_scene(user_description) and len(target_names) >= 2:
        tire_cls = next((c for c in target_names if any(k in c.lower() for k in ("tire", "wheel", "truck")) and "chock" not in c.lower()), "")
        chock_cls = next((c for c in target_names if any(k in c.lower() for k in ("chock", "wedge", "block"))), "")
        if tire_cls and chock_cls and tire_cls != chock_cls:
            rules.append(
                {
                    "rule_id": "rule_wheel_chock_missing",
                    "rule_type": "co_occurrence_absence",
                    "event_code": "missing_wheel_chock",
                    "name": "车辆停稳后轮胎前后缺少三角木告警",
                    "target_class": tire_cls,
                    "required_class": chock_cls,
                    "spatial_relation": "flanking_both_sides",
                    "trigger_when": "absent",
                    "min_count": 2,
                    "max_distance_norm": 0.25,
                    "require_stationary": True,
                    "stationary_seconds": max(3, duration_seconds),
                    "duration_seconds": duration_seconds,
                    "cooldown_seconds": 30,
                    "min_consecutive_frames": 2,
                }
            )
            return rules, lines

    if _is_oil_nozzle_compartment_scene(user_description) and len(target_names) >= 2:
        nozzle_cls = next((c for c in target_names if any(k in c.lower() for k in ("nozzle", "arm", "gun", "pipe"))), "")
        comp_cls = next((c for c in target_names if any(k in c.lower() for k in ("compart", "hatch", "tank", "slot"))), "")
        if nozzle_cls and comp_cls and nozzle_cls != comp_cls:
            rules.append(
                {
                    "rule_id": "rule_nozzle_inserted",
                    "rule_type": "co_occurrence_absence",
                    "event_code": "nozzle_inserted_confirmed",
                    "name": "加油枪正常插入仓位确认",
                    "target_class": nozzle_cls,
                    "required_class": comp_cls,
                    "spatial_relation": "overlap",
                    "trigger_when": "present",
                    "min_count": 1,
                    "min_iou": 0.02,
                    "duration_seconds": duration_seconds,
                    "cooldown_seconds": 15,
                    "min_consecutive_frames": 2,
                }
            )
            rules.append(
                {
                    "rule_id": "rule_nozzle_not_inserted",
                    "rule_type": "co_occurrence_absence",
                    "event_code": "nozzle_not_inserted_alert",
                    "name": "加油枪未正常插入仓位告警",
                    "target_class": nozzle_cls,
                    "required_class": comp_cls,
                    "spatial_relation": "overlap",
                    "trigger_when": "absent",
                    "min_count": 1,
                    "min_iou": 0.02,
                    "duration_seconds": max(2, duration_seconds),
                    "cooldown_seconds": 30,
                    "min_consecutive_frames": 2,
                }
            )
            if any(tok in user_description for tok in ("编号", "仓号", "车牌", "编码", "OCR", "ocr")):
                rules.append(
                    {
                        "rule_id": "rule_compartment_code_check",
                        "rule_type": "ocr_or_code_match",
                        "event_code": "compartment_code_mismatch",
                        "name": "仓位编号/编码核对",
                        "target_class": comp_cls,
                        "match_mode": "regex",
                        "pattern": r"^[A-Z0-9#\-]{1,12}$",
                        "alert_on_mismatch": True,
                        "cooldown_seconds": 20,
                    }
                )
            return rules, lines

    if any(tok in user_description for tok in ("安全帽", "工帽")) and any(tok in user_description for tok in ("未戴", "未佩戴", "没戴", "缺少")):
        person_cls = next((c for c in target_names if any(k in c.lower() for k in ("person", "worker"))), primary_target)
        helmet_cls = next((c for c in target_names if any(k in c.lower() for k in ("helmet", "hat"))), "hard_hat")
        rules.append(
            {
                "rule_id": "rule_missing_helmet",
                "rule_type": "co_occurrence_absence",
                "event_code": "missing_hard_hat",
                "name": "未佩戴安全帽告警",
                "target_class": person_cls,
                "required_class": helmet_cls,
                "spatial_relation": "above",
                "trigger_when": "absent",
                "region_id": first_region_id if regions else None,
                "duration_seconds": duration_seconds,
                "cooldown_seconds": 30,
            }
        )

    if any(tok in user_description for tok in ("拌线", "越线", "跨线")):
        lines.append({"line_id": "line_1", "name": "警戒拌线", "points": [[0.2, 0.5], [0.8, 0.5]]})
        rules.append(
            {
                "rule_id": "rule_line_crossing",
                "rule_type": "line_crossing",
                "event_code": "line_crossed",
                "name": "越线检测与计数",
                "target_class": primary_target,
                "line_id": "line_1",
                "direction": "both",
                "cooldown_seconds": 5,
            }
        )

    if any(tok in user_description for tok in ("离岗", "无人")):
        rules.append(
            {
                "rule_id": "rule_absence_post",
                "rule_type": "region_count_threshold",
                "event_code": "post_absent_alert",
                "name": "岗位离岗告警",
                "target_class": primary_target,
                "region_id": first_region_id,
                "operator": "==",
                "threshold": 0,
                "duration_seconds": duration_seconds,
                "cooldown_seconds": 30,
            }
        )
    elif any(tok in user_description for tok in ("超员", "人数超过")):
        num_match = re.search(r"(\d+)\s*(?:人|个|辆)", user_description)
        threshold = int(num_match.group(1)) if num_match else 3
        rules.append(
            {
                "rule_id": "rule_overcrowding",
                "rule_type": "region_count_threshold",
                "event_code": "overcrowding_alert",
                "name": f"区域超员告警（≥{threshold}）",
                "target_class": primary_target,
                "region_id": first_region_id,
                "operator": ">=",
                "threshold": threshold,
                "duration_seconds": duration_seconds,
                "cooldown_seconds": 30,
            }
        )

    if any(tok in user_description for tok in ("安全距离", "距离过近", "人车距离")):
        sec_cls = target_names[1] if len(target_names) > 1 else "vehicle"
        rules.append(
            {
                "rule_id": "rule_proximity",
                "rule_type": "object_proximity",
                "event_code": "proximity_violation",
                "name": "安全距离过近告警",
                "target_class": primary_target,
                "secondary_class": sec_cls,
                "max_distance_norm": 0.18,
                "duration_seconds": duration_seconds,
                "cooldown_seconds": 15,
            }
        )

    if any(tok in user_description for tok in ("停稳", "静止")) and not rules:
        rules.append(
            {
                "rule_id": "rule_stationary",
                "rule_type": "object_stationary",
                "event_code": "object_stationary_confirmed",
                "name": "目标停稳确认",
                "target_class": primary_target,
                "region_id": first_region_id,
                "duration_seconds": duration_seconds,
            }
        )

    if any(tok in user_description for tok in ("车牌", "编码", "编号", "读数", "OCR", "ocr")) and not any(
        r.get("rule_type") == "ocr_or_code_match" for r in rules
    ):
        rules.append(
            {
                "rule_id": "rule_ocr_match",
                "rule_type": "ocr_or_code_match",
                "event_code": "code_check_alert",
                "name": "文字/编号校验",
                "target_class": primary_target,
                "match_mode": "regex",
                "pattern": r"^[A-Za-z0-9\u4e00-\u9fff\-]{2,16}$",
                "alert_on_mismatch": True,
                "cooldown_seconds": 15,
            }
        )

    # 若未命中专属高阶规则，则把传统 events 直接转换为标准 rules
    if not rules:
        for idx, ev in enumerate(events, start=1):
            trig = ev.get("trigger", {})
            rtype = ev.get("event_type", "region_presence_duration")
            rule: Dict[str, Any] = {
                "rule_id": f"rule_{idx}",
                "rule_type": rtype,
                "event_code": ev.get("event_code", f"event_{idx}"),
                "name": ev.get("name", f"规则{idx}"),
                "target_class": trig.get("target_class", primary_target),
            }
            if rtype in {"region_enter", "region_exit", "region_presence_duration"}:
                rule["region_id"] = trig.get("region_id", first_region_id)
            if rtype == "region_presence_duration":
                rule["duration_seconds"] = duration_seconds
            if rtype == "cross_region_transition":
                rule["from_region_id"] = trig.get("from_region_id")
                rule["to_region_id"] = trig.get("to_region_id")
            rules.append(rule)

    return rules, lines


def _build_implementation_steps_zh(
    targets: List[Dict[str, Any]],
    regions: List[Dict[str, Any]],
    lines: List[Dict[str, Any]],
    rules: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    from services.rule_operators import describe_rule_zh

    target_labels = [t.get("display_name_zh") or t.get("class_name", "目标") for t in targets]
    step1 = f"视觉模型实时识别画面中的「{'、'.join(target_labels) or '业务目标'}」并输出目标框与置信度。"

    geom_parts = []
    if regions:
        geom_parts.append("划定监测区域：" + "、".join(r.get("name") or r.get("region_id", "") for r in regions))
    if lines:
        geom_parts.append("设置虚拟拌线：" + "、".join(ln.get("name") or ln.get("line_id", "") for ln in lines))
    step2 = "；".join(geom_parts) if geom_parts else "默认作用于全画面，可在下方画布中随时框选多边形监测区或拌线。"

    regions_by_id = {r.get("region_id"): r for r in regions if r.get("region_id")}
    lines_by_id = {ln.get("line_id"): ln for ln in lines if ln.get("line_id")}
    tmap = {t.get("class_name"): t.get("display_name_zh") or t.get("class_name") for t in targets if t.get("class_name")}
    rule_sentences = [
        describe_rule_zh(r, regions_by_id=regions_by_id, lines_by_id=lines_by_id, target_labels=tmap)
        for r in rules
    ]
    step3 = "；".join(rule_sentences) if rule_sentences else "按目标出现状态直接触发业务事件。"

    cooldowns = [int(r.get("cooldown_seconds") or 0) for r in rules if r.get("cooldown_seconds")]
    debounces = [int(r.get("min_consecutive_frames") or 1) for r in rules if int(r.get("min_consecutive_frames") or 1) > 1]
    out_notes = []
    if debounces:
        out_notes.append(f"连续 {max(debounces)} 帧命中防抖")
    if cooldowns:
        out_notes.append(f"告警冷却 {max(cooldowns)} 秒防刷屏")
    step4 = (
        f"经{'、'.join(out_notes)}后，输出结构化事件 JSON（含抓拍坐标、状态详情与时间戳），支持离线回放与实时流部署。"
        if out_notes
        else "命中规则后立即输出结构化事件 JSON（含坐标与业务负载），支持离线与实时视频流运行。"
    )

    return [
        {"step": "1", "title": "视觉模型检测", "detail": step1},
        {"step": "2", "title": "区域/拌线定位", "detail": step2},
        {"step": "3", "title": "规则与代码计算", "detail": step3},
        {"step": "4", "title": "防抖与告警输出", "detail": step4},
    ]


def _hints_request_full_frame(algorithm_hints: Optional[Dict[str, Any]]) -> bool:
    """判断阶段 2 协商是否明确要求“全画面检测、不做区域限定”。"""
    if not isinstance(algorithm_hints, dict):
        return False
    regions = algorithm_hints.get("regions") or []
    for r in regions:
        if isinstance(r, dict):
            text = " ".join(str(r.get(k) or "") for k in ("region_id", "name", "label", "purpose")).lower()
            if any(tok in text for tok in ("full_frame", "anywhere", "全画面", "不做区域", "无区域")):
                return True
    for r in (algorithm_hints.get("structured_rules") or []):
        if isinstance(r, dict):
            rel = str(r.get("spatial_relation") or "").lower()
            if rel in ("anywhere_in_frame", "full_frame"):
                return True
    return False


def _build_rules_from_algorithm_hints(
    algorithm_hints: Optional[Dict[str, Any]],
    targets: List[Dict[str, Any]],
    regions: List[Dict[str, Any]],
    default_duration: int,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    严格将阶段 2 需求协商确认的 `algorithm_hints.structured_rules` 翻译为标准 V2 可执行规则，
    确保“阶段 2 协商什么，阶段 3 能力草案就忠实展示并编译什么”，不再被硬编码关键词劫持。
    """
    if not isinstance(algorithm_hints, dict):
        return [], []
    raw_rules = algorithm_hints.get("structured_rules") or []
    if not isinstance(raw_rules, list) or not raw_rules:
        return [], []

    target_names = [t.get("class_name", "") for t in targets if t.get("class_name")]
    primary_target = target_names[0] if target_names else "target"
    first_region_id = regions[0]["region_id"] if regions else None
    hint_events = algorithm_hints.get("events") or []
    default_event_name = ""
    if hint_events and isinstance(hint_events[0], dict):
        default_event_name = str(hint_events[0].get("name_zh") or hint_events[0].get("name") or "").strip()

    # 先提取独立的修饰型规则（cooldown / stationary_guard）以便合并到主规则
    global_cooldown: Optional[int] = None
    global_stationary_sec: Optional[int] = None
    main_items: List[Dict[str, Any]] = []
    for item in raw_rules:
        if not isinstance(item, dict):
            continue
        rt = str(item.get("rule_type") or "").strip().lower()
        if rt == "cooldown":
            if item.get("cooldown_seconds") is not None:
                global_cooldown = int(item["cooldown_seconds"])
            continue
        if rt in ("stationary_guard", "stationary_check") and len(raw_rules) > 1:
            if item.get("stationary_seconds") is not None or item.get("duration_seconds") is not None:
                global_stationary_sec = int(item.get("stationary_seconds") or item.get("duration_seconds") or 3)
            continue
        main_items.append(item)

    if not main_items:
        main_items = [r for r in raw_rules if isinstance(r, dict)]

    op_alias = {
        "presence_duration": "region_presence_duration",
        "region_presence_duration": "region_presence_duration",
        "presence_check": "co_occurrence_absence",
        "co_occurrence_absence": "co_occurrence_absence",
        "missing_object": "co_occurrence_absence",
        "stationary_guard": "object_stationary",
        "stationary_check": "object_stationary",
        "object_stationary": "object_stationary",
        "region_enter": "region_enter",
        "region_exit": "region_exit",
        "line_crossing": "line_crossing",
        "region_count_threshold": "region_count_threshold",
        "object_proximity": "object_proximity",
        "ocr_or_code_match": "ocr_or_code_match",
        "custom_python_rule": "custom_python_rule",
    }

    rules: List[Dict[str, Any]] = []
    lines: List[Dict[str, Any]] = []
    for idx, item in enumerate(main_items, start=1):
        raw_rt = str(item.get("rule_type") or "region_presence_duration").strip().lower()
        rtype = op_alias.get(raw_rt, "region_presence_duration")

        t_cls = str(item.get("target_class") or primary_target).strip()
        if target_names and t_cls not in target_names:
            t_cls = primary_target

        req_cls = str(item.get("required_class") or "").strip()
        if rtype == "co_occurrence_absence" and (not req_cls or req_cls == t_cls or (target_names and req_cls not in target_names)):
            rtype = "region_presence_duration"
            req_cls = ""

        dur = int(item.get("duration_seconds") if item.get("duration_seconds") is not None else default_duration)
        cd = int(
            item.get("cooldown_seconds")
            if item.get("cooldown_seconds") is not None
            else (global_cooldown if global_cooldown is not None else 30)
        )
        rule_name = str(item.get("name") or (default_event_name if idx == 1 and default_event_name else f"规则{idx}")).strip()
        event_code = str(item.get("event_code") or f"event_{t_cls}_{idx}").strip()

        rule: Dict[str, Any] = {
            "rule_id": str(item.get("rule_id") or f"rule_negotiated_{idx}"),
            "rule_type": rtype,
            "event_code": event_code,
            "name": rule_name,
            "target_class": t_cls,
            "duration_seconds": dur,
            "cooldown_seconds": cd,
            "min_consecutive_frames": int(item.get("min_consecutive_frames") or 2),
        }

        if rtype in ("region_presence_duration", "region_enter", "region_exit", "region_count_threshold"):
            rule["region_id"] = item.get("region_id") if item.get("region_id") is not None else first_region_id
        if rtype == "co_occurrence_absence":
            rule["required_class"] = req_cls
            rel = str(item.get("spatial_relation") or "near").strip()
            rule["spatial_relation"] = rel if rel in ("overlap", "inside", "above", "near", "flanking_both_sides") else "near"
            rule["trigger_when"] = str(item.get("trigger_when") or "absent").strip()
            if item.get("require_stationary") or global_stationary_sec is not None:
                rule["require_stationary"] = True
                rule["stationary_seconds"] = int(item.get("stationary_seconds") or global_stationary_sec or 3)
            if first_region_id:
                rule["region_id"] = first_region_id
        elif rtype == "line_crossing":
            line_id = str(item.get("line_id") or f"line_{idx}")
            rule["line_id"] = line_id
            rule["direction"] = str(item.get("direction") or "both")
            lines.append({"line_id": line_id, "name": rule_name or "警戒拌线", "points": [[0.2, 0.5], [0.8, 0.5]]})
        elif rtype == "region_count_threshold":
            rule["operator"] = str(item.get("operator") or ">=")
            rule["threshold"] = int(item.get("threshold") if item.get("threshold") is not None else 1)
        elif rtype == "object_proximity":
            rule["secondary_class"] = str(item.get("secondary_class") or (target_names[1] if len(target_names) > 1 else t_cls))
            rule["max_distance_norm"] = float(item.get("max_distance_norm") or 0.2)
        elif rtype == "ocr_or_code_match":
            rule["match_mode"] = str(item.get("match_mode") or "regex")
            rule["pattern"] = str(item.get("pattern") or r"^[A-Za-z0-9\u4e00-\u9fff\-]{2,16}$")

        rules.append(rule)

    return rules, lines


def build_algorithm_plan(
    user_description: str,
    vlm_result: Optional[Dict[str, Any]],
    algorithm_hints: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    scenario_type = (
        str(algorithm_hints.get("scenario_type") or "").strip()
        if isinstance(algorithm_hints, dict)
        else ""
    ) or _detect_scenario_type(user_description)
    duration_seconds = _extract_duration_seconds(user_description)
    targets = _build_targets(vlm_result, user_description)
    primary_target = targets[0]["class_name"] if targets else "target"

    if _hints_request_full_frame(algorithm_hints):
        regions: List[Dict[str, Any]] = []
    elif isinstance(algorithm_hints, dict) and algorithm_hints.get("regions"):
        regions = []
        for idx, r in enumerate(algorithm_hints["regions"], start=1):
            if not isinstance(r, dict):
                continue
            rlabel = str(r.get("label") or r.get("name") or f"监测区域{idx}").strip()
            regions.append({
                "region_id": str(r.get("region_id") or f"zone_{idx}"),
                "name": rlabel,
                "label": rlabel,
                "source": "negotiated",
                "purpose_zh": str(r.get("purpose") or ""),
            })
    else:
        regions = _build_regions(user_description)

    events = _build_events(
        user_description=user_description,
        scenario_type=scenario_type,
        primary_target=primary_target,
        regions=regions,
    )

    hint_rules, hint_lines = _build_rules_from_algorithm_hints(
        algorithm_hints=algorithm_hints,
        targets=targets,
        regions=regions,
        default_duration=duration_seconds,
    )
    if hint_rules:
        rules, lines = hint_rules, hint_lines
        if rules[0].get("duration_seconds") is not None:
            duration_seconds = int(rules[0]["duration_seconds"])
        events = [
            {
                "event_type": r["rule_type"],
                "event_code": r["event_code"],
                "name": r["name"],
                "trigger": {
                    "target_class": r.get("target_class", primary_target),
                    "region_id": r.get("region_id") or "full_frame",
                    "temporal_constraint_id": "primary_duration",
                },
            }
            for r in rules
        ]
    else:
        rules, lines = _build_v2_rules_and_lines(
            user_description=user_description,
            scenario_type=scenario_type,
            targets=targets,
            regions=regions,
            events=events,
            duration_seconds=duration_seconds,
        )

    negotiation_summary = _build_negotiation_summary(
        user_description=user_description,
        targets=targets,
        regions=regions,
        events=events,
        duration_seconds=duration_seconds,
    )
    capabilities = _build_capabilities(
        user_description=user_description,
        targets=targets,
        negotiation_summary=negotiation_summary,
    )
    implementation_steps_zh = _build_implementation_steps_zh(targets, regions, lines, rules)

    return {
        "summary": f"基于 {primary_target} 的 {scenario_type} 算法草案",
        "summary_zh": implementation_steps_zh[2]["detail"] if implementation_steps_zh else f"基于 {primary_target} 的视觉规则算法方案",
        "scenario_type": scenario_type,
        "negotiation_summary": negotiation_summary,
        "capabilities": capabilities,
        "implementation_steps_zh": implementation_steps_zh,
        "runtime_modes": ["offline", "stream"],
        "targets": targets,
        "regions": regions,
        "lines": lines,
        "rules": rules,
        "temporal_constraints": [
            {
                "constraint_id": "primary_duration",
                "type": "sustain",
                "duration_seconds": duration_seconds,
            }
        ],
        "events": events,
        "training_requirements": {
            "detector_training_required": bool(targets),
            "tracking_required": True,
            "rule_engine_required": True,
        },
        "confidence": 0.72 if targets else 0.45,
    }
