"""
R1 规则算子注册表 — 单一真实来源（Single Source of Truth）。

同时被以下模块引用：
- `vlm_algorithm_planner.py`：把真实可编译/可执行的算子列表注入 VLM Prompt，防止模型幻觉出无法落地的规则；
- `pipeline_compiler.py`：严格编译并校验每条规则参数，不再把未知规则静默回退成 region_presence_duration；
- `routers/algorithm.py` & 前端 `AlgorithmPlan.tsx`：向前端暴露算子元信息、中文参数标签、自然语言规则描述生成。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SPATIAL_RELATION_LABELS: Dict[str, str] = {
    "overlap": "重叠/插入",
    "inside": "位于内部",
    "above": "位于上方（如安全帽在头部上方）",
    "near": "邻近（距离小于阈值）",
    "flanking_both_sides": "前后/左右两侧成对放置（如轮胎前后三角木）",
}

COMPARISON_OPERATOR_LABELS: Dict[str, str] = {
    ">=": "大于等于",
    ">": "大于",
    "<=": "小于等于",
    "<": "小于",
    "==": "等于",
}

OCR_MATCH_MODE_LABELS: Dict[str, str] = {
    "regex": "正则匹配",
    "whitelist": "白名单校验",
    "blacklist": "黑名单拦截",
    "equals": "精确等于",
    "contains": "包含关键字",
}

DIRECTION_LABELS: Dict[str, str] = {
    "in": "正向进入/跨入",
    "out": "反向离开/跨出",
    "both": "双向任意跨越",
}


RULE_OPERATORS: Dict[str, Dict[str, Any]] = {
    "region_enter": {
        "rule_type": "region_enter",
        "label_zh": "进入区域告警",
        "category": "区域与越界",
        "description_zh": "目标进入指定矩形或多边形区域（ROI）时立即触发。",
        "params": ["target_class", "region_id"],
        "defaults": {},
    },
    "region_exit": {
        "rule_type": "region_exit",
        "label_zh": "离开区域告警",
        "category": "区域与越界",
        "description_zh": "目标离开指定矩形或多边形区域（ROI）时触发。",
        "params": ["target_class", "region_id"],
        "defaults": {},
    },
    "region_presence_duration": {
        "rule_type": "region_presence_duration",
        "label_zh": "区域持续停留/占用",
        "category": "区域与越界",
        "description_zh": "目标在指定区域内持续停留达到阈值秒数后触发（可选要求目标处于静止停稳状态）。",
        "params": ["target_class", "region_id", "duration_seconds", "require_stationary"],
        "defaults": {"duration_seconds": 5, "require_stationary": False},
    },
    "cross_region_transition": {
        "rule_type": "cross_region_transition",
        "label_zh": "跨区域转移",
        "category": "区域与越界",
        "description_zh": "同一目标从起始区域移动进入目标区域时触发。",
        "params": ["target_class", "from_region_id", "to_region_id"],
        "defaults": {},
    },
    "line_crossing": {
        "rule_type": "line_crossing",
        "label_zh": "越线检测与双向计数",
        "category": "区域与越界",
        "description_zh": "目标轨迹跨越指定虚拟拌线时触发，并累计正向/反向计数。",
        "params": ["target_class", "line_id", "direction"],
        "defaults": {"direction": "both"},
    },
    "region_count_threshold": {
        "rule_type": "region_count_threshold",
        "label_zh": "区域数量超限/离岗检测",
        "category": "计数与在岗",
        "description_zh": "统计区域内（或全画面）某类目标数量，满足比较条件并持续指定秒数后触发（如 >=5 超员、==0 离岗）。",
        "params": ["target_class", "region_id", "operator", "threshold", "duration_seconds"],
        "defaults": {"operator": ">=", "threshold": 1, "duration_seconds": 3},
    },
    "co_occurrence_absence": {
        "rule_type": "co_occurrence_absence",
        "label_zh": "目标配对/缺失检测（穿戴/插枪/三角木）",
        "category": "配对与合规",
        "description_zh": (
            "以主体目标为基准（可选要求先停稳或在某区域内），检查周围是否存在指定伴随目标及空间关系"
            "（overlap 重叠/插入、inside 内部、above 上方、near 邻近、flanking_both_sides 两侧成对放置），"
            "可选择缺失时告警（absent）或到位时确认（present）。"
        ),
        "params": [
            "target_class",
            "required_class",
            "spatial_relation",
            "trigger_when",
            "min_count",
            "max_distance_norm",
            "min_iou",
            "require_stationary",
            "stationary_seconds",
            "duration_seconds",
            "region_id",
            "companion_region_id",
        ],
        "defaults": {
            "spatial_relation": "near",
            "trigger_when": "absent",
            "min_count": 1,
            "max_distance_norm": 0.25,
            "min_iou": 0.02,
            "require_stationary": False,
            "stationary_seconds": 3,
            "duration_seconds": 2,
        },
    },
    "object_stationary": {
        "rule_type": "object_stationary",
        "label_zh": "目标停稳/静止判定",
        "category": "状态与时序",
        "description_zh": "目标中心点连续多秒位移小于阈值时触发（用于车辆停稳、违停、人员静止滞留等）。",
        "params": ["target_class", "region_id", "duration_seconds", "max_displacement"],
        "defaults": {"duration_seconds": 3, "max_displacement": 0.025},
    },
    "object_proximity": {
        "rule_type": "object_proximity",
        "label_zh": "两类目标安全距离检测",
        "category": "配对与合规",
        "description_zh": "两类目标中心距离过近（或过远）并持续指定秒数时触发（如人车安全距离）。",
        "params": ["target_class", "secondary_class", "max_distance_norm", "duration_seconds", "region_id"],
        "defaults": {"max_distance_norm": 0.18, "duration_seconds": 2},
    },
    "ocr_or_code_match": {
        "rule_type": "ocr_or_code_match",
        "label_zh": "文字/编号/编码校验（OCR）",
        "category": "编码与字符",
        "description_zh": "对检测框内的 OCR 文字或编码执行正则、白名单、黑名单或精确比对（如仓位号、车牌号、油品编码）。",
        "params": ["target_class", "match_mode", "pattern", "values", "alert_on_mismatch", "region_id"],
        "defaults": {"match_mode": "regex", "pattern": "", "values": [], "alert_on_mismatch": True},
    },
    "custom_python_rule": {
        "rule_type": "custom_python_rule",
        "label_zh": "自定义 Python 规则脚本（沙箱）",
        "category": "自定义代码",
        "description_zh": "当标准算子无法覆盖复杂逻辑时，使用受限 AST 安全沙箱执行 evaluate_custom(tracks, regions, frame_meta)。",
        "params": ["code", "description_zh"],
        "defaults": {
            "code": (
                "def evaluate_custom(tracks, regions, frame_meta):\n"
                "    # 返回命中的事件列表，每项为 {\"track_id\": ..., \"class_name\": ..., \"payload\": {...}}\n"
                "    events = []\n"
                "    return events\n"
            ),
        },
    },
}

SUPPORTED_RULE_TYPES = frozenset(RULE_OPERATORS.keys())

GLOBAL_RULE_MODIFIERS = {
    "min_consecutive_frames": {"label_zh": "连续命中帧数（防抖）", "default": 1},
    "cooldown_seconds": {"label_zh": "告警冷却时间（秒）", "default": 0},
    "active_hours": {"label_zh": "生效时段（如 22:00-06:00）", "default": None},
}


def list_rule_operators() -> List[Dict[str, Any]]:
    """返回给前端/API 的规则算子目录。"""
    return [dict(item) for item in RULE_OPERATORS.values()]


def _region_label(region_id: Optional[str], regions_by_id: Dict[str, Dict[str, Any]]) -> str:
    if not region_id:
        return "全画面"
    region = regions_by_id.get(region_id)
    if region and region.get("name"):
        return f"「{region['name']}」"
    return f"「{region_id}」"


def _line_label(line_id: Optional[str], lines_by_id: Dict[str, Dict[str, Any]]) -> str:
    if not line_id:
        return "「拌线」"
    line = lines_by_id.get(line_id)
    if line and line.get("name"):
        return f"「{line['name']}」"
    return f"「{line_id}」"


def describe_rule_zh(
    rule: Dict[str, Any],
    regions_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    lines_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    target_labels: Optional[Dict[str, str]] = None,
) -> str:
    """把一条编译后的规则转成一句业务人员一眼看懂的大白话。"""
    regions_by_id = regions_by_id or {}
    lines_by_id = lines_by_id or {}
    target_labels = target_labels or {}

    def _cls(name: Optional[str]) -> str:
        if not name:
            return "任意目标"
        zh = target_labels.get(name)
        return f"{zh}({name})" if zh and zh != name else name

    rule_type = rule.get("rule_type", "")
    target = _cls(rule.get("target_class"))
    event_label = rule.get("name") or rule.get("event_code") or "业务事件"
    region_text = _region_label(rule.get("region_id"), regions_by_id)
    duration = int(rule.get("duration_seconds") or (int(rule.get("duration_ms") or 0) // 1000))

    if rule_type == "region_enter":
        body = f"当「{target}」进入{region_text} → 触发「{event_label}」"
    elif rule_type == "region_exit":
        body = f"当「{target}」离开{region_text} → 触发「{event_label}」"
    elif rule_type == "region_presence_duration":
        stationary_txt = "并保持停稳" if rule.get("require_stationary") else ""
        body = f"当「{target}」在{region_text}内停留{stationary_txt}达到 {duration} 秒 → 触发「{event_label}」"
    elif rule_type == "cross_region_transition":
        from_txt = _region_label(rule.get("from_region_id"), regions_by_id)
        to_txt = _region_label(rule.get("to_region_id"), regions_by_id)
        body = f"当「{target}」从{from_txt}移动进入{to_txt} → 触发「{event_label}」"
    elif rule_type == "line_crossing":
        line_txt = _line_label(rule.get("line_id"), lines_by_id)
        dir_txt = DIRECTION_LABELS.get(str(rule.get("direction", "both")), "双向跨越")
        body = f"当「{target}」{dir_txt}{line_txt} → 触发「{event_label}」并计数"
    elif rule_type == "region_count_threshold":
        op = COMPARISON_OPERATOR_LABELS.get(str(rule.get("operator", ">=")), str(rule.get("operator", ">=")))
        threshold = rule.get("threshold", 1)
        dur_txt = f"且持续 {duration} 秒" if duration > 0 else ""
        body = f"当{region_text}内「{target}」数量{op} {threshold} 个{dur_txt} → 触发「{event_label}」"
    elif rule_type == "co_occurrence_absence":
        req = _cls(rule.get("required_class") or rule.get("companion_class"))
        rel_key = str(rule.get("spatial_relation", "near"))
        rel_txt = SPATIAL_RELATION_LABELS.get(rel_key, rel_key)
        trigger_when = str(rule.get("trigger_when", "absent"))
        stat_txt = (
            f"停稳超过 {int(rule.get('stationary_seconds', 3))} 秒后，"
            if rule.get("require_stationary")
            else ""
        )
        scope_txt = f"在{region_text}内" if rule.get("region_id") else ""
        if trigger_when == "present":
            cond = f"检测到「{req}」满足「{rel_txt}」"
        else:
            cond = f"缺少满足「{rel_txt}」的「{req}」"
        min_cnt = int(rule.get("min_count", 1) or 1)
        if min_cnt > 1 and rel_key != "flanking_both_sides":
            cond += f"（要求至少 {min_cnt} 个）"
        dur_txt = f"持续 {duration} 秒" if duration > 0 else ""
        body = f"当{scope_txt}「{target}」{stat_txt}{cond}{dur_txt} → 触发「{event_label}」"
    elif rule_type == "object_stationary":
        scope_txt = f"在{region_text}内" if rule.get("region_id") else ""
        body = f"当{scope_txt}「{target}」保持静止停稳超过 {duration} 秒 → 触发「{event_label}」"
    elif rule_type == "object_proximity":
        sec = _cls(rule.get("secondary_class") or rule.get("class_b"))
        dist = rule.get("max_distance_norm", 0.18)
        dur_txt = f"持续 {duration} 秒" if duration > 0 else ""
        body = f"当「{target}」与「{sec}」归一化距离 ≤ {dist} {dur_txt} → 触发「{event_label}」"
    elif rule_type == "ocr_or_code_match":
        mode_key = str(rule.get("match_mode", "regex"))
        mode_txt = OCR_MATCH_MODE_LABELS.get(mode_key, mode_key)
        expect = rule.get("pattern") or ", ".join(str(v) for v in (rule.get("values") or [])) or "指定规则"
        action = "不匹配时告警" if rule.get("alert_on_mismatch", True) else "命中时触发"
        body = f"识别「{target}」文字/编号，按{mode_txt}（{expect}）校验，{action}「{event_label}」"
    elif rule_type == "custom_python_rule":
        desc = rule.get("description_zh") or "执行自定义 Python 沙箱规则脚本"
        body = f"自定义规则：{desc} → 触发「{event_label}」"
    else:
        body = f"规则 {rule_type or 'unknown'}（目标 {target}）→ 触发「{event_label}」"

    modifiers: List[str] = []
    min_frames = int(rule.get("min_consecutive_frames") or 1)
    if min_frames > 1:
        modifiers.append(f"连续 {min_frames} 帧防抖")
    cooldown = int(rule.get("cooldown_seconds") or 0)
    if cooldown > 0:
        modifiers.append(f"冷却 {cooldown} 秒")
    active_hours = rule.get("active_hours")
    if isinstance(active_hours, (list, tuple)) and len(active_hours) == 2:
        modifiers.append(f"时段 {active_hours[0]}-{active_hours[1]}")
    elif isinstance(active_hours, dict) and active_hours.get("start") and active_hours.get("end"):
        modifiers.append(f"时段 {active_hours['start']}-{active_hours['end']}")

    if modifiers:
        body += f"（{'，'.join(modifiers)}）"
    return body


def build_operator_prompt_block() -> str:
    """生成给 VLM 方案规划器的精简算子清单，确保 VLM 只输出系统真实可编译执行的规则。"""
    lines = [
        "## 系统真实可执行的规则算子清单（rules[*] 的 rule_type 必须严格从以下 11 种选择）",
        "1. `region_enter`: 目标进入指定 ROI 区域（支持矩形 bbox_xywhn 或多边形 points）。参数: target_class, region_id",
        "2. `region_exit`: 目标离开指定 ROI 区域。参数: target_class, region_id",
        "3. `region_presence_duration`: 目标在区域内持续停留 N 秒（可选 require_stationary=true）。参数: target_class, region_id, duration_seconds, require_stationary",
        "4. `cross_region_transition`: 目标从区域 A 转移至区域 B。参数: target_class, from_region_id, to_region_id",
        "5. `line_crossing`: 目标轨迹跨越虚拟拌线并计数。参数: target_class, line_id, direction('in'|'out'|'both')",
        "6. `region_count_threshold`: 区域内目标数量超限或离岗。参数: target_class, region_id(可选), operator('>='|'>'|'<='|'<'|'=='), threshold, duration_seconds",
        "7. `co_occurrence_absence`: 目标配对/存在/缺失检测（安全帽/反光衣、加油枪插入仓位、停稳后轮胎前后三角木）。"
        "参数: target_class(主体), required_class(伴随物), spatial_relation('overlap'|'inside'|'above'|'near'|'flanking_both_sides'), "
        "trigger_when('absent'|'present'), min_count, max_distance_norm, require_stationary, stationary_seconds, duration_seconds, region_id(可选)",
        "8. `object_stationary`: 目标保持静止/停稳超过 N 秒。参数: target_class, region_id(可选), duration_seconds, max_displacement(默认0.025)",
        "9. `object_proximity`: 两类目标中心距离过近（人车安全距离等）。参数: target_class, secondary_class, max_distance_norm, duration_seconds, region_id(可选)",
        "10. `ocr_or_code_match`: OCR 文字/仓位号/车牌/编码正则或白/黑名单校验。参数: target_class, match_mode('regex'|'whitelist'|'blacklist'|'equals'|'contains'), pattern, values, alert_on_mismatch, region_id(可选)",
        "11. `custom_python_rule`: 仅当以上 10 种算子无法表达时使用受限 Python 沙箱函数 `def evaluate_custom(tracks, regions, frame_meta): ...`。参数: code, description_zh",
        "所有规则均支持可选全局修饰参数: `min_consecutive_frames`(连续帧防抖,默认1), `cooldown_seconds`(告警冷却秒数,默认0), `active_hours`(['22:00','06:00'],可选)。",
    ]
    return "\n".join(lines)
