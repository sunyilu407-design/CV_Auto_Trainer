from __future__ import annotations

import ast
import datetime
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 基础几何与区域判定（支持矩形 bbox_xywhn 与任意多边形 points）
# ---------------------------------------------------------------------------

def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _point_in_polygon(px: float, py: float, points: Sequence[Sequence[Any]]) -> bool:
    """射线法判定归一化坐标点是否在多边形内。"""
    n = len(points)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = _to_float(points[i][0]), _to_float(points[i][1])
        xj, yj = _to_float(points[j][0]), _to_float(points[j][1])
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _center_in_region(track: Optional[Dict[str, Any]], region: Dict[str, Any]) -> bool:
    if not track:
        return False

    bbox = track.get("bbox_xywhn")
    points = region.get("points")
    if bbox and len(bbox) >= 2 and isinstance(points, (list, tuple)) and len(points) >= 3:
        return _point_in_polygon(_to_float(bbox[0]), _to_float(bbox[1]), points)

    region_bbox = region.get("bbox_xywhn")
    if not bbox or len(bbox) < 2 or not region_bbox or len(region_bbox) < 4:
        return track.get("region_id") == region.get("region_id")

    cx, cy = _to_float(bbox[0]), _to_float(bbox[1])
    rcx, rcy, rw, rh = [_to_float(v) for v in region_bbox[:4]]
    return (rcx - rw / 2) <= cx <= (rcx + rw / 2) and (rcy - rh / 2) <= cy <= (rcy + rh / 2)


def _regions_for_track(track: Optional[Dict[str, Any]], regions: Dict[str, Dict[str, Any]]) -> Set[str]:
    if not track:
        return set()

    declared_regions = track.get("regions_inside")
    if declared_regions is not None:
        return {region_id for region_id in declared_regions if region_id}

    if regions:
        return {
            region_id
            for region_id, region in regions.items()
            if _center_in_region(track, region)
        }

    region_id = track.get("region_id")
    return {region_id} if region_id else set()


def _bbox_bounds(bbox: Optional[Sequence[Any]]) -> Optional[Tuple[float, float, float, float]]:
    if not bbox or len(bbox) < 4:
        return None
    cx, cy, w, h = [_to_float(v) for v in bbox[:4]]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _bbox_center(bbox: Optional[Sequence[Any]]) -> Tuple[float, float]:
    if not bbox or len(bbox) < 2:
        return 0.0, 0.0
    return _to_float(bbox[0]), _to_float(bbox[1])


def _center_distance(a_bbox: Optional[Sequence[Any]], b_bbox: Optional[Sequence[Any]]) -> float:
    ax, ay = _bbox_center(a_bbox)
    bx, by = _bbox_center(b_bbox)
    return math.hypot(ax - bx, ay - by)


def _bbox_intersection_and_iou(
    a_bbox: Optional[Sequence[Any]],
    b_bbox: Optional[Sequence[Any]],
) -> Tuple[float, float, float, float]:
    """返回 (inter_area, iou, a_area, b_area)。"""
    ab = _bbox_bounds(a_bbox)
    bb = _bbox_bounds(b_bbox)
    if not ab or not bb:
        return 0.0, 0.0, 0.0, 0.0
    ax1, ay1, ax2, ay2 = ab
    bx1, by1, bx2, by2 = bb
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    a_area = max((ax2 - ax1) * (ay2 - ay1), 0.0)
    b_area = max((bx2 - bx1) * (by2 - by1), 0.0)
    union = max(a_area + b_area - inter_area, 1e-9)
    return inter_area, inter_area / union, a_area, b_area


def _point_in_bbox(px: float, py: float, bbox: Optional[Sequence[Any]]) -> bool:
    bounds = _bbox_bounds(bbox)
    if not bounds:
        return False
    x1, y1, x2, y2 = bounds
    return x1 <= px <= x2 and y1 <= py <= y2


def _cross_2d(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def _segment_crosses_line(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> Optional[str]:
    """判定轨迹线段 p1->p2 是否跨越有向拌线 a->b，返回 'in' / 'out' / None。"""
    p1x, p1y = p1
    p2x, p2y = p2
    ax, ay = a
    bx, by = b

    # 起点与终点几乎重合时不触发
    if math.hypot(p2x - p1x, p2y - p1y) < 1e-6:
        return None

    c1 = _cross_2d(ax, ay, bx, by, p1x, p1y)
    c2 = _cross_2d(ax, ay, bx, by, p2x, p2y)
    # 两点在直线同一侧且都不在直线上 -> 未跨越
    if (c1 > 0 and c2 > 0) or (c1 < 0 and c2 < 0) or (c1 == 0 and c2 == 0):
        return None

    # 同时检查拌线端点是否在轨迹线段两侧（确保交点落在线段范围内）
    d1 = _cross_2d(p1x, p1y, p2x, p2y, ax, ay)
    d2 = _cross_2d(p1x, p1y, p2x, p2y, bx, by)
    if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
        return None

    # 叉积由负到非负记为 'in'，由正到非正记为 'out'
    if c1 < 0 and c2 >= 0:
        return "in"
    if c1 > 0 and c2 <= 0:
        return "out"
    if c1 == 0 and c2 > 0:
        return "in"
    if c1 == 0 and c2 < 0:
        return "out"
    return None


# ---------------------------------------------------------------------------
# 时间窗、防抖、冷却、停稳状态辅助
# ---------------------------------------------------------------------------

def _duration_ms(rule: Dict[str, Any], key_prefix: str = "duration") -> int:
    ms_key = f"{key_prefix}_ms"
    sec_key = f"{key_prefix}_seconds"
    if ms_key in rule and rule.get(ms_key) is not None:
        return int(rule.get(ms_key, 0))
    if sec_key in rule and rule.get(sec_key) is not None:
        return int(_to_float(rule.get(sec_key, 0)) * 1000)
    return 0


def _region_presence_ms(track: Optional[Dict[str, Any]], region_id: Optional[str]) -> int:
    if not track or not region_id:
        return 0

    entered_region_at = dict(track.get("entered_region_at", {}))
    timestamp_ms = int(track.get("timestamp_ms", 0))
    if region_id in entered_region_at:
        return max(timestamp_ms - int(entered_region_at[region_id]), 0)

    if region_id in _regions_for_track(track, {}):
        if "present_duration_ms" in track:
            return int(track.get("present_duration_ms", 0))
        if "present_duration_seconds" in track:
            return int(_to_float(track.get("present_duration_seconds", 0)) * 1000)
    return 0


def _track_stationary_ms(track: Optional[Dict[str, Any]]) -> int:
    if not track:
        return 0
    if "stationary_duration_ms" in track and track.get("stationary_duration_ms") is not None:
        return max(int(track.get("stationary_duration_ms", 0)), 0)
    if "stationary_since_ms" in track and track.get("stationary_since_ms") is not None:
        return max(int(track.get("timestamp_ms", 0)) - int(track.get("stationary_since_ms", 0)), 0)
    return 0


def _parse_hhmm(value: str) -> Optional[int]:
    try:
        parts = str(value).strip().split(":")
        if len(parts) != 2:
            return None
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h <= 23 and 0 <= m <= 59:
            return h * 60 + m
    except (TypeError, ValueError):
        return None
    return None


def _is_within_active_hours(rule: Dict[str, Any], frame_meta: Optional[Dict[str, Any]]) -> bool:
    active_hours = rule.get("active_hours")
    if not active_hours:
        return True

    if isinstance(active_hours, dict):
        start_str, end_str = active_hours.get("start"), active_hours.get("end")
    elif isinstance(active_hours, (list, tuple)) and len(active_hours) == 2:
        start_str, end_str = active_hours[0], active_hours[1]
    else:
        return True

    start_min = _parse_hhmm(start_str)
    end_min = _parse_hhmm(end_str)
    if start_min is None or end_min is None:
        return True

    clock_str = (frame_meta or {}).get("clock_hhmm")
    if clock_str:
        now_min = _parse_hhmm(clock_str)
    else:
        now = datetime.datetime.now()
        now_min = now.hour * 60 + now.minute

    if now_min is None:
        return True
    if start_min <= end_min:
        return start_min <= now_min <= end_min
    # 跨零点（如 22:00 - 06:00）
    return now_min >= start_min or now_min <= end_min


def _check_sustained_and_cooldown(
    engine_state: Optional[Dict[str, Any]],
    rule: Dict[str, Any],
    entity_key: str,
    condition_met: bool,
    timestamp_ms: int,
    required_duration_ms: int = 0,
    emit_recovery: bool = False,
) -> Tuple[Optional[str], int]:
    """
    统一处理持续时长、连续帧防抖（min_consecutive_frames）、冷却时间（cooldown_seconds）
    以及状态恢复检测（active=True -> condition_met=False 时发出 'recover' 信号解除外部系统告警/联锁）。
    返回 (action, elapsed_ms)，其中 action 为 'trigger' | 'recover' | None。
    """
    min_frames = max(int(rule.get("min_consecutive_frames") or 1), 1)
    cooldown_ms = max(int(_to_float(rule.get("cooldown_seconds") or 0) * 1000), 0)

    if engine_state is None:
        # 无状态单帧调用（兼容旧单元测试）
        if not condition_met:
            return None, 0
        return ("trigger" if (required_duration_ms <= 0 and min_frames <= 1) else None), 0

    rule_id = str(rule.get("rule_id") or rule.get("event_code") or "rule")
    store = engine_state.setdefault("conditions", {})
    active_alerts = engine_state.setdefault("active_alerts", {})
    key = f"{rule_id}::{entity_key}"
    entry = store.get(key)

    if not condition_met:
        was_active = bool(entry and entry.get("active"))
        if entry:
            entry["active"] = False
            entry["condition_since_ms"] = None
            entry["consecutive_frames"] = 0
        active_alerts.pop(key, None)
        if was_active and emit_recovery:
            return "recover", 0
        return None, 0

    if entry is None:
        entry = {
            "condition_since_ms": timestamp_ms,
            "consecutive_frames": 1,
            "active": False,
            "last_triggered_ms": None,
        }
        store[key] = entry
    else:
        if entry.get("condition_since_ms") is None:
            entry["condition_since_ms"] = timestamp_ms
            entry["consecutive_frames"] = 1
        else:
            entry["consecutive_frames"] = int(entry.get("consecutive_frames", 0)) + 1

    elapsed_ms = max(timestamp_ms - int(entry["condition_since_ms"]), 0)
    if elapsed_ms < required_duration_ms:
        return None, elapsed_ms
    if int(entry["consecutive_frames"]) < min_frames:
        return None, elapsed_ms

    last_triggered_ms = entry.get("last_triggered_ms")
    if entry.get("active"):
        # 本轮持续事件已经触发过：若配置了冷却时间且冷却期已过，则允许再次告警；否则去重
        if cooldown_ms > 0 and last_triggered_ms is not None and (timestamp_ms - int(last_triggered_ms)) >= cooldown_ms:
            entry["last_triggered_ms"] = timestamp_ms
            return "trigger", elapsed_ms
        return None, elapsed_ms

    # 新一轮满足条件：仍需校验冷却时间
    if cooldown_ms > 0 and last_triggered_ms is not None and (timestamp_ms - int(last_triggered_ms)) < cooldown_ms:
        return None, elapsed_ms

    entry["active"] = True
    entry["last_triggered_ms"] = timestamp_ms
    return "trigger", elapsed_ms


def _check_instant_cooldown(
    engine_state: Optional[Dict[str, Any]],
    rule: Dict[str, Any],
    entity_key: str,
    timestamp_ms: int,
) -> bool:
    """瞬时事件（入区、出区、跨区、越线）的冷却去重检查。"""
    cooldown_ms = max(int(_to_float(rule.get("cooldown_seconds") or 0) * 1000), 0)
    if engine_state is None or cooldown_ms <= 0:
        return True
    rule_id = str(rule.get("rule_id") or rule.get("event_code") or "rule")
    store = engine_state.setdefault("instant_cooldowns", {})
    key = f"{rule_id}::{entity_key}"
    last_ts = store.get(key)
    if last_ts is not None and (timestamp_ms - int(last_ts)) < cooldown_ms:
        return False
    store[key] = timestamp_ms
    return True


# ---------------------------------------------------------------------------
# 空间关系匹配（支持 overlap / inside / above / near / flanking_both_sides）
# ---------------------------------------------------------------------------

def _match_spatial_pair(
    subject_bbox: Optional[Sequence[Any]],
    companion_bbox: Optional[Sequence[Any]],
    relation: str,
    max_distance_norm: float = 0.25,
    min_iou: float = 0.02,
) -> bool:
    if not subject_bbox or not companion_bbox or len(subject_bbox) < 4 or len(companion_bbox) < 4:
        return False

    sx, sy, sw, sh = [_to_float(v) for v in subject_bbox[:4]]
    cx, cy, cw, ch = [_to_float(v) for v in companion_bbox[:4]]

    if relation == "overlap":
        inter_area, iou, _, _ = _bbox_intersection_and_iou(subject_bbox, companion_bbox)
        return iou >= min_iou or (inter_area > 0 and min_iou <= 0)

    if relation == "inside":
        if _point_in_bbox(sx, sy, companion_bbox) or _point_in_bbox(cx, cy, subject_bbox):
            return True
        inter_area, _, a_area, b_area = _bbox_intersection_and_iou(subject_bbox, companion_bbox)
        min_area = min(a_area, b_area)
        return min_area > 1e-9 and (inter_area / min_area) >= 0.25

    if relation == "above":
        # 伴随目标（如安全帽）位于主体（如人/头）上方或顶部区域
        horiz_ok = abs(cx - sx) <= max(sw * 0.85, max_distance_norm * 0.6)
        vert_ok = (cy <= sy + sh * 0.15) and ((sy - cy) <= max(sh * 1.25, max_distance_norm))
        return horiz_ok and vert_ok

    # 默认 near
    return _center_distance(subject_bbox, companion_bbox) <= max_distance_norm


def _evaluate_flanking_both_sides(
    subject_bbox: Optional[Sequence[Any]],
    companion_tracks: List[Dict[str, Any]],
    max_distance_norm: float = 0.25,
    axis: str = "horizontal",
) -> Dict[str, Any]:
    """
    两侧成对放置判定（专为油库「轮胎前后三角木」等对称防护装置设计）。
    在主体目标左右/前后两侧检查是否各有至少 1 个伴随目标在允许距离内。
    """
    if not subject_bbox or len(subject_bbox) < 4:
        return {"satisfied": False, "matched_count": 0, "has_side_a": False, "has_side_b": False, "missing_sides": ["front_or_left", "back_or_right"]}

    sx, sy, sw, sh = [_to_float(v) for v in subject_bbox[:4]]
    side_a_tracks: List[str] = []
    side_b_tracks: List[str] = []

    for comp in companion_tracks:
        cbbox = comp.get("bbox_xywhn")
        if not cbbox or len(cbbox) < 4:
            continue
        cx, cy = _to_float(cbbox[0]), _to_float(cbbox[1])
        dist = math.hypot(cx - sx, cy - sy)
        if dist > max_distance_norm:
            continue
        if axis == "vertical":
            if abs(cx - sx) > max(sw * 1.5, max_distance_norm):
                continue
            if cy < sy:
                side_a_tracks.append(str(comp.get("track_id", "")))
            elif cy > sy:
                side_b_tracks.append(str(comp.get("track_id", "")))
        else:
            # 水平方向（摄像头侧拍油罐车轮胎：三角木分别在轮胎左前与右后底部）
            if abs(cy - sy) > max(sh * 1.35, max_distance_norm * 0.85):
                continue
            if cx < sx:
                side_a_tracks.append(str(comp.get("track_id", "")))
            elif cx > sx:
                side_b_tracks.append(str(comp.get("track_id", "")))

    has_a = len(side_a_tracks) > 0
    has_b = len(side_b_tracks) > 0
    missing: List[str] = []
    if not has_a:
        missing.append("top" if axis == "vertical" else "front_or_left")
    if not has_b:
        missing.append("bottom" if axis == "vertical" else "back_or_right")

    return {
        "satisfied": has_a and has_b,
        "matched_count": len(side_a_tracks) + len(side_b_tracks),
        "has_side_a": has_a,
        "has_side_b": has_b,
        "missing_sides": missing,
    }


# ---------------------------------------------------------------------------
# 自定义 Python 规则 AST 安全沙箱
# ---------------------------------------------------------------------------

_BANNED_AST_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
    ast.Delete,
)

_BANNED_NAMES = frozenset({
    "__import__",
    "exec",
    "eval",
    "compile",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "breakpoint",
    "input",
    "memoryview",
    "type",
    "object",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "help",
    "exit",
    "quit",
})

_SAFE_BUILTINS: Dict[str, Any] = {
    "len": len,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "enumerate": enumerate,
    "zip": zip,
    "range": range,
    "any": any,
    "all": all,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "isinstance": isinstance,
    "True": True,
    "False": False,
    "None": None,
}

_SAFE_MATH: Dict[str, Any] = {
    "hypot": math.hypot,
    "sqrt": math.sqrt,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "atan2": math.atan2,
    "degrees": math.degrees,
}


def validate_custom_rule_code(code: str) -> Tuple[bool, str]:
    """严格 AST 安全校验：禁止 import、下划线属性逃逸、文件/系统/动态执行调用。"""
    if not code or not code.strip():
        return False, "自定义规则代码不能为空"
    if len(code) > 12000:
        return False, "自定义规则代码长度不能超过 12000 字符"
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"Python 语法错误（第 {exc.lineno} 行）: {exc.msg}"

    has_entry_fn = False
    for node in ast.walk(tree):
        if isinstance(node, _BANNED_AST_NODES):
            return False, f"安全沙箱禁止使用语句类型: {type(node).__name__}"
        if isinstance(node, ast.FunctionDef) and node.name == "evaluate_custom":
            has_entry_fn = True
        if isinstance(node, ast.Attribute) and str(node.attr).startswith("_"):
            return False, f"安全沙箱禁止访问下划线属性: .{node.attr}"
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _BANNED_NAMES:
                return False, f"安全沙箱禁止使用标识符: {node.id}"

    if not has_entry_fn:
        return False, "自定义规则必须定义入口函数 `def evaluate_custom(tracks, regions, frame_meta):`"
    return True, ""


def _compile_custom_rule(code: str, engine_state: Optional[Dict[str, Any]]):
    cache = engine_state.setdefault("_custom_rule_cache", {}) if engine_state is not None else {}
    if code in cache:
        return cache[code]

    ok, err = validate_custom_rule_code(code)
    if not ok:
        raise ValueError(err)

    namespace: Dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "math": _SAFE_MATH,
        "hypot": math.hypot,
        "sqrt": math.sqrt,
    }
    compiled = compile(code, "<custom_python_rule>", "exec")
    exec(compiled, namespace, namespace)  # noqa: S102 (AST-validated restricted sandbox)
    fn = namespace.get("evaluate_custom")
    if not callable(fn):
        raise ValueError("evaluate_custom 必须是可调用函数")
    if engine_state is not None:
        cache[code] = fn
    return fn


# ---------------------------------------------------------------------------
# 事件构造与比较辅助
# ---------------------------------------------------------------------------

def _base_event(
    rule: Dict[str, Any],
    track: Optional[Dict[str, Any]],
    frame_index: int,
    timestamp_ms: int,
    region_id: Optional[str],
    payload: Optional[Dict[str, Any]] = None,
    state: str = "triggered",
) -> Dict[str, Any]:
    return {
        "event_code": rule.get("event_code"),
        "rule_id": rule.get("rule_id"),
        "rule_type": rule.get("rule_type"),
        "state": state,
        "track_id": track.get("track_id") if track else None,
        "class_name": (track.get("class_name") if track else rule.get("target_class")),
        "frame_index": frame_index,
        "timestamp_ms": timestamp_ms,
        "region_id": region_id,
        "bbox_xywhn": track.get("bbox_xywhn") if track else None,
        "payload": payload or {},
    }


def _record_active_alert(
    engine_state: Optional[Dict[str, Any]],
    rule: Dict[str, Any],
    entity_key: str,
    event: Dict[str, Any],
) -> None:
    if engine_state is None:
        return
    rule_id = str(rule.get("rule_id") or rule.get("event_code") or "rule")
    key = f"{rule_id}::{entity_key}"
    active_alerts = engine_state.setdefault("active_alerts", {})
    if event.get("state") == "recovered":
        active_alerts.pop(key, None)
    else:
        active_alerts[key] = {
            "event_code": event.get("event_code"),
            "rule_id": event.get("rule_id"),
            "rule_type": event.get("rule_type"),
            "track_id": event.get("track_id"),
            "class_name": event.get("class_name"),
            "region_id": event.get("region_id"),
            "timestamp_ms": event.get("timestamp_ms"),
            "payload": event.get("payload") or {},
        }


def _compare_count(count: int, operator: str, threshold: int) -> bool:
    if operator == ">=":
        return count >= threshold
    if operator == ">":
        return count > threshold
    if operator == "<=":
        return count <= threshold
    if operator == "<":
        return count < threshold
    if operator == "==":
        return count == threshold
    return count >= threshold


def _match_ocr_text(text: str, match_mode: str, pattern: str, values: List[str]) -> bool:
    if match_mode == "regex":
        if not pattern:
            return True
        try:
            return re.search(pattern, text) is not None
        except re.error:
            return False
    if match_mode == "whitelist":
        normalized = {str(v).strip().upper() for v in values if str(v).strip()}
        return text.strip().upper() in normalized
    if match_mode == "blacklist":
        normalized = {str(v).strip().upper() for v in values if str(v).strip()}
        return text.strip().upper() in normalized
    if match_mode == "equals":
        return text.strip().upper() == str(pattern).strip().upper()
    if match_mode == "contains":
        return str(pattern).strip().upper() in text.strip().upper()
    return False


# ---------------------------------------------------------------------------
# 主入口：evaluate_pipeline_events (v2, 完全向后兼容 v1)
# ---------------------------------------------------------------------------

def evaluate_pipeline_events(
    pipeline_config: Dict[str, Any],
    track_states: List[Dict[str, Any]],
    previous_tracks: Optional[List[Dict[str, Any]]] = None,
    engine_state: Optional[Dict[str, Any]] = None,
    frame_meta: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    rules = pipeline_config.get("rules", [])
    regions = {
        region.get("region_id"): region
        for region in pipeline_config.get("regions", [])
        if region.get("region_id")
    }
    lines = {
        line.get("line_id"): line
        for line in pipeline_config.get("lines", [])
        if line.get("line_id")
    }

    active_tracks = [t for t in track_states if int(t.get("lost_frames", 0)) == 0]
    current_by_id = {
        track.get("track_id"): track
        for track in track_states
        if track.get("track_id")
    }
    previous_by_id = {
        track.get("track_id"): track
        for track in (previous_tracks or [])
        if track.get("track_id")
    }

    default_frame_index = int(
        (frame_meta or {}).get(
            "frame_index",
            max([int(t.get("frame_index", 0)) for t in track_states] + [0]),
        )
    )
    default_timestamp_ms = int(
        (frame_meta or {}).get(
            "timestamp_ms",
            max([int(t.get("timestamp_ms", 0)) for t in track_states] + [0]),
        )
    )

    global_emit_recovery = bool((pipeline_config.get("signal_config") or {}).get("emit_recovery", False))

    for rule in rules:
        if not _is_within_active_hours(rule, frame_meta):
            continue

        rule_type = rule.get("rule_type")
        rule_id = rule.get("rule_id")
        target_class = rule.get("target_class")
        emit_recovery = bool(rule.get("emit_recovery", global_emit_recovery))

        # ------------------------------------------------------------------
        # 1~4: 区域进出 / 区域持续停留 / 跨区转移（支持多边形 ROI + 停稳 + 冷却）
        # ------------------------------------------------------------------
        if rule_type in {"region_enter", "region_exit", "region_presence_duration", "cross_region_transition"}:
            for track_id in set(current_by_id.keys()) | set(previous_by_id.keys()):
                current_track = current_by_id.get(track_id)
                previous_track = previous_by_id.get(track_id)
                anchor_track = current_track or previous_track
                if not anchor_track:
                    continue
                if target_class and anchor_track.get("class_name") != target_class:
                    continue

                current_regions = _regions_for_track(current_track, regions)
                previous_regions = _regions_for_track(previous_track, regions)
                frame_index = int(anchor_track.get("frame_index", default_frame_index))
                timestamp_ms = int(anchor_track.get("timestamp_ms", default_timestamp_ms))

                if rule_type == "region_enter":
                    region_id = rule.get("region_id")
                    if current_track and region_id in current_regions and region_id not in previous_regions:
                        if _check_instant_cooldown(engine_state, rule, str(track_id), timestamp_ms):
                            event = _base_event(rule, current_track, frame_index, timestamp_ms, region_id)
                            current_track.setdefault("last_event_frame", {})[rule_id] = frame_index
                            events.append(event)

                elif rule_type == "region_exit":
                    region_id = rule.get("region_id")
                    if previous_track and region_id in previous_regions and region_id not in current_regions:
                        base_track = current_track or previous_track
                        if _check_instant_cooldown(engine_state, rule, str(track_id), timestamp_ms):
                            event = _base_event(rule, base_track, frame_index, timestamp_ms, region_id)
                            if current_track:
                                current_track.setdefault("last_event_frame", {})[rule_id] = frame_index
                            events.append(event)

                elif rule_type == "region_presence_duration":
                    region_id = rule.get("region_id")
                    if not current_track or region_id not in current_regions:
                        continue
                    if rule.get("require_stationary"):
                        req_stat_ms = _duration_ms(rule, "stationary") or _duration_ms(rule)
                        if _track_stationary_ms(current_track) < req_stat_ms:
                            continue
                    required_ms = _duration_ms(rule)
                    current_duration_ms = _region_presence_ms(current_track, region_id)
                    previous_duration_ms = (
                        _region_presence_ms(previous_track, region_id) if region_id in previous_regions else 0
                    )
                    if current_duration_ms < required_ms:
                        continue
                    if previous_duration_ms >= required_ms:
                        continue
                    if not _check_instant_cooldown(engine_state, rule, str(track_id), timestamp_ms):
                        continue

                    payload = {
                        "duration_ms": current_duration_ms,
                        "duration_seconds": current_duration_ms // 1000,
                    }
                    event = _base_event(rule, current_track, frame_index, timestamp_ms, region_id, payload=payload)
                    current_track.setdefault("last_event_frame", {})[rule_id] = frame_index
                    events.append(event)

                elif rule_type == "cross_region_transition":
                    from_region_id = rule.get("from_region_id")
                    to_region_id = rule.get("to_region_id")
                    if (
                        current_track
                        and previous_track
                        and from_region_id in previous_regions
                        and to_region_id in current_regions
                        and to_region_id not in previous_regions
                    ):
                        if _check_instant_cooldown(engine_state, rule, str(track_id), timestamp_ms):
                            payload = {
                                "from_region_id": from_region_id,
                                "to_region_id": to_region_id,
                            }
                            event = _base_event(rule, current_track, frame_index, timestamp_ms, to_region_id, payload=payload)
                            current_track.setdefault("last_event_frame", {})[rule_id] = frame_index
                            events.append(event)

        # ------------------------------------------------------------------
        # 5: line_crossing（虚拟拌线越线 + 双向计数）
        # ------------------------------------------------------------------
        elif rule_type == "line_crossing":
            line_id = rule.get("line_id")
            line_def = lines.get(line_id) if line_id else None
            points = rule.get("points") or (line_def.get("points") if line_def else None)
            if not points or len(points) < 2:
                continue
            a = (_to_float(points[0][0]), _to_float(points[0][1]))
            b = (_to_float(points[1][0]), _to_float(points[1][1]))
            wanted_dir = str(rule.get("direction", "both")).lower()

            counts_store = (
                engine_state.setdefault("line_counts", {}).setdefault(str(rule_id), {"in": 0, "out": 0, "total": 0})
                if engine_state is not None
                else {"in": 0, "out": 0, "total": 0}
            )

            for track in active_tracks:
                if target_class and track.get("class_name") != target_class:
                    continue
                tid = track.get("track_id")
                prev = previous_by_id.get(tid)
                prev_bbox = prev.get("bbox_xywhn") if prev else track.get("previous_bbox_xywhn")
                curr_bbox = track.get("bbox_xywhn")
                if not prev_bbox or not curr_bbox:
                    continue
                crossed_dir = _segment_crosses_line(_bbox_center(prev_bbox), _bbox_center(curr_bbox), a, b)
                if not crossed_dir:
                    continue
                if wanted_dir in {"in", "out"} and crossed_dir != wanted_dir:
                    continue

                frame_index = int(track.get("frame_index", default_frame_index))
                timestamp_ms = int(track.get("timestamp_ms", default_timestamp_ms))
                if not _check_instant_cooldown(engine_state, rule, f"{tid}:{crossed_dir}", timestamp_ms):
                    continue

                counts_store[crossed_dir] = int(counts_store.get(crossed_dir, 0)) + 1
                counts_store["total"] = int(counts_store.get("total", 0)) + 1
                payload = {
                    "line_id": line_id,
                    "direction": crossed_dir,
                    "in_count": counts_store["in"],
                    "out_count": counts_store["out"],
                    "total_count": counts_store["total"],
                }
                event = _base_event(rule, track, frame_index, timestamp_ms, None, payload=payload)
                track.setdefault("last_event_frame", {})[rule_id] = frame_index
                events.append(event)

        # ------------------------------------------------------------------
        # 6: region_count_threshold（区域数量超限 / 离岗检测）
        # ------------------------------------------------------------------
        elif rule_type == "region_count_threshold":
            region_id = rule.get("region_id")
            operator = str(rule.get("operator", ">="))
            threshold = int(rule.get("threshold", 1))
            required_ms = _duration_ms(rule)

            matched_tracks = []
            for track in active_tracks:
                if target_class and track.get("class_name") != target_class:
                    continue
                if region_id and region_id not in _regions_for_track(track, regions):
                    continue
                matched_tracks.append(track)

            count = len(matched_tracks)
            condition_met = _compare_count(count, operator, threshold)
            entity_key = f"region:{region_id or 'all'}"
            action, elapsed_ms = _check_sustained_and_cooldown(
                engine_state=engine_state,
                rule=rule,
                entity_key=entity_key,
                condition_met=condition_met,
                timestamp_ms=default_timestamp_ms,
                required_duration_ms=required_ms,
                emit_recovery=emit_recovery,
            )
            if action:
                anchor_track = matched_tracks[0] if matched_tracks else None
                payload = {
                    "count": count,
                    "operator": operator,
                    "threshold": threshold,
                    "duration_ms": elapsed_ms,
                    "duration_seconds": elapsed_ms // 1000,
                    "track_ids": [t.get("track_id") for t in matched_tracks],
                }
                ev_state = "recovered" if action == "recover" else "triggered"
                event = _base_event(rule, anchor_track, default_frame_index, default_timestamp_ms, region_id, payload=payload, state=ev_state)
                if not event["bbox_xywhn"] and region_id and region_id in regions:
                    event["bbox_xywhn"] = regions[region_id].get("bbox_xywhn")
                _record_active_alert(engine_state, rule, entity_key, event)
                events.append(event)

        # ------------------------------------------------------------------
        # 7: co_occurrence_absence（目标配对 / 缺失：安全帽、加油枪插仓位、停稳后轮胎前后三角木）
        # ------------------------------------------------------------------
        elif rule_type == "co_occurrence_absence":
            required_class = rule.get("required_class") or rule.get("companion_class")
            spatial_relation = str(rule.get("spatial_relation", "near")).lower()
            trigger_when = str(rule.get("trigger_when", "absent")).lower()
            min_count = max(int(rule.get("min_count") or 1), 1)
            max_distance_norm = _to_float(rule.get("max_distance_norm", 0.25), 0.25)
            min_iou = _to_float(rule.get("min_iou", 0.02), 0.02)
            region_id = rule.get("region_id")
            companion_region_id = rule.get("companion_region_id")
            require_stationary = bool(rule.get("require_stationary", False))
            stationary_ms = _duration_ms(rule, "stationary") if require_stationary else 0
            if require_stationary and stationary_ms <= 0:
                stationary_ms = 3000
            required_ms = _duration_ms(rule)
            flank_axis = str(rule.get("axis", "horizontal")).lower()

            companion_tracks = [
                t
                for t in active_tracks
                if (not required_class or t.get("class_name") == required_class)
                and (not companion_region_id or companion_region_id in _regions_for_track(t, regions))
            ]

            for subject in active_tracks:
                if target_class and subject.get("class_name") != target_class:
                    continue
                tid = str(subject.get("track_id") or "")
                in_scope = (not region_id) or (region_id in _regions_for_track(subject, regions))
                frame_index = int(subject.get("frame_index", default_frame_index))
                timestamp_ms = int(subject.get("timestamp_ms", default_timestamp_ms))

                if not in_scope:
                    _check_sustained_and_cooldown(engine_state, rule, tid, False, timestamp_ms, required_ms)
                    continue

                if require_stationary and _track_stationary_ms(subject) < stationary_ms:
                    # 车辆/目标尚未停稳，不误报并重置计时
                    _check_sustained_and_cooldown(engine_state, rule, tid, False, timestamp_ms, required_ms)
                    continue

                candidates = [c for c in companion_tracks if c.get("track_id") != subject.get("track_id")]
                extra_payload: Dict[str, Any] = {}

                if spatial_relation == "flanking_both_sides":
                    flank = _evaluate_flanking_both_sides(
                        subject_bbox=subject.get("bbox_xywhn"),
                        companion_tracks=candidates,
                        max_distance_norm=max_distance_norm,
                        axis=flank_axis,
                    )
                    satisfied = flank["satisfied"]
                    matched_count = flank["matched_count"]
                    extra_payload = {
                        "has_side_a": flank["has_side_a"],
                        "has_side_b": flank["has_side_b"],
                        "missing_sides": flank["missing_sides"],
                    }
                else:
                    matched_companions = [
                        c
                        for c in candidates
                        if _match_spatial_pair(
                            subject_bbox=subject.get("bbox_xywhn"),
                            companion_bbox=c.get("bbox_xywhn"),
                            relation=spatial_relation,
                            max_distance_norm=max_distance_norm,
                            min_iou=min_iou,
                        )
                    ]
                    matched_count = len(matched_companions)
                    satisfied = matched_count >= min_count
                    extra_payload = {
                        "companion_track_ids": [c.get("track_id") for c in matched_companions],
                    }

                condition_met = satisfied if trigger_when == "present" else (not satisfied)
                action, elapsed_ms = _check_sustained_and_cooldown(
                    engine_state=engine_state,
                    rule=rule,
                    entity_key=tid,
                    condition_met=condition_met,
                    timestamp_ms=timestamp_ms,
                    required_duration_ms=required_ms,
                    emit_recovery=emit_recovery,
                )
                if action:
                    payload = {
                        "required_class": required_class,
                        "spatial_relation": spatial_relation,
                        "trigger_when": trigger_when,
                        "matched_count": matched_count,
                        "min_count": min_count,
                        "stationary_ms": _track_stationary_ms(subject),
                        "duration_ms": elapsed_ms,
                        "duration_seconds": elapsed_ms // 1000,
                        **extra_payload,
                    }
                    ev_state = "recovered" if action == "recover" else "triggered"
                    event = _base_event(rule, subject, frame_index, timestamp_ms, region_id, payload=payload, state=ev_state)
                    subject.setdefault("last_event_frame", {})[rule_id] = frame_index
                    _record_active_alert(engine_state, rule, tid, event)
                    events.append(event)

        # ------------------------------------------------------------------
        # 8: object_stationary（目标停稳 / 静止判定）
        # ------------------------------------------------------------------
        elif rule_type == "object_stationary":
            region_id = rule.get("region_id")
            required_ms = _duration_ms(rule)
            max_disp = _to_float(rule.get("max_displacement", 0.025), 0.025)

            for track in active_tracks:
                if target_class and track.get("class_name") != target_class:
                    continue
                tid = str(track.get("track_id") or "")
                in_scope = (not region_id) or (region_id in _regions_for_track(track, regions))
                frame_index = int(track.get("frame_index", default_frame_index))
                timestamp_ms = int(track.get("timestamp_ms", default_timestamp_ms))
                disp = _to_float(track.get("displacement", 0.0), 0.0)
                stat_ms = _track_stationary_ms(track)
                condition_met = in_scope and (disp <= max_disp) and (stat_ms >= required_ms)

                action, elapsed_ms = _check_sustained_and_cooldown(
                    engine_state=engine_state,
                    rule=rule,
                    entity_key=tid,
                    condition_met=condition_met,
                    timestamp_ms=timestamp_ms,
                    required_duration_ms=0,
                    emit_recovery=emit_recovery,
                )
                if action:
                    payload = {
                        "stationary_ms": stat_ms,
                        "stationary_seconds": stat_ms // 1000,
                        "displacement": disp,
                    }
                    ev_state = "recovered" if action == "recover" else "triggered"
                    event = _base_event(rule, track, frame_index, timestamp_ms, region_id, payload=payload, state=ev_state)
                    track.setdefault("last_event_frame", {})[rule_id] = frame_index
                    _record_active_alert(engine_state, rule, tid, event)
                    events.append(event)

        # ------------------------------------------------------------------
        # 9: object_proximity（两类目标距离过近 / 过远）
        # ------------------------------------------------------------------
        elif rule_type == "object_proximity":
            secondary_class = rule.get("secondary_class") or rule.get("class_b")
            region_id = rule.get("region_id")
            max_dist = _to_float(rule.get("max_distance_norm", 0.18), 0.18)
            min_dist = _to_float(rule.get("min_distance_norm", 0.0), 0.0)
            mode = str(rule.get("proximity_mode", "too_close")).lower()
            required_ms = _duration_ms(rule)

            group_a = [
                t
                for t in active_tracks
                if (not target_class or t.get("class_name") == target_class)
                and (not region_id or region_id in _regions_for_track(t, regions))
            ]
            group_b = [
                t
                for t in active_tracks
                if (not secondary_class or t.get("class_name") == secondary_class)
                and (not region_id or region_id in _regions_for_track(t, regions))
            ]

            seen_pairs: Set[Tuple[str, str]] = set()
            for a in group_a:
                aid = str(a.get("track_id") or "")
                for b in group_b:
                    bid = str(b.get("track_id") or "")
                    if aid == bid:
                        continue
                    pair = (aid, bid) if aid < bid else (bid, aid)
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)

                    dist = _center_distance(a.get("bbox_xywhn"), b.get("bbox_xywhn"))
                    condition_met = (dist >= min_dist) if mode == "too_far" else (dist <= max_dist)
                    frame_index = int(a.get("frame_index", default_frame_index))
                    timestamp_ms = int(a.get("timestamp_ms", default_timestamp_ms))

                    pair_key = f"{pair[0]}|{pair[1]}"
                    action, elapsed_ms = _check_sustained_and_cooldown(
                        engine_state=engine_state,
                        rule=rule,
                        entity_key=pair_key,
                        condition_met=condition_met,
                        timestamp_ms=timestamp_ms,
                        required_duration_ms=required_ms,
                        emit_recovery=emit_recovery,
                    )
                    if action:
                        payload = {
                            "secondary_track_id": bid,
                            "secondary_class": b.get("class_name"),
                            "distance_norm": round(dist, 4),
                            "max_distance_norm": max_dist,
                            "duration_ms": elapsed_ms,
                            "duration_seconds": elapsed_ms // 1000,
                        }
                        ev_state = "recovered" if action == "recover" else "triggered"
                        event = _base_event(rule, a, frame_index, timestamp_ms, region_id, payload=payload, state=ev_state)
                        a.setdefault("last_event_frame", {})[rule_id] = frame_index
                        _record_active_alert(engine_state, rule, pair_key, event)
                        events.append(event)

        # ------------------------------------------------------------------
        # 10: ocr_or_code_match（文字 / 仓位号 / 车牌 / 编码匹配校验）
        # ------------------------------------------------------------------
        elif rule_type == "ocr_or_code_match":
            region_id = rule.get("region_id")
            match_mode = str(rule.get("match_mode", "regex")).lower()
            pattern = str(rule.get("pattern") or "")
            values = [str(v) for v in (rule.get("values") or [])]
            default_alert_on_mismatch = False if match_mode == "blacklist" else True
            alert_on_mismatch = bool(rule.get("alert_on_mismatch", default_alert_on_mismatch))
            alert_on_empty = bool(rule.get("alert_on_empty", False))
            required_ms = _duration_ms(rule)

            for track in active_tracks:
                if target_class and track.get("class_name") != target_class:
                    continue
                if region_id and region_id not in _regions_for_track(track, regions):
                    continue
                tid = str(track.get("track_id") or "")
                raw_text = track.get("ocr_text")
                if raw_text is None:
                    raw_text = track.get("code")
                text = str(raw_text).strip() if raw_text is not None else ""
                frame_index = int(track.get("frame_index", default_frame_index))
                timestamp_ms = int(track.get("timestamp_ms", default_timestamp_ms))

                if not text:
                    if not alert_on_empty:
                        continue
                    matched = False
                else:
                    matched = _match_ocr_text(text, match_mode, pattern, values)

                condition_met = (not matched) if alert_on_mismatch else matched
                ocr_key = f"{tid}:{text}"
                action, elapsed_ms = _check_sustained_and_cooldown(
                    engine_state=engine_state,
                    rule=rule,
                    entity_key=ocr_key,
                    condition_met=condition_met,
                    timestamp_ms=timestamp_ms,
                    required_duration_ms=required_ms,
                    emit_recovery=emit_recovery,
                )
                if action:
                    payload = {
                        "ocr_text": text,
                        "match_mode": match_mode,
                        "matched": matched,
                        "pattern": pattern,
                        "values": values,
                    }
                    ev_state = "recovered" if action == "recover" else "triggered"
                    event = _base_event(rule, track, frame_index, timestamp_ms, region_id, payload=payload, state=ev_state)
                    track.setdefault("last_event_frame", {})[rule_id] = frame_index
                    _record_active_alert(engine_state, rule, ocr_key, event)
                    events.append(event)

        # ------------------------------------------------------------------
        # 11: custom_python_rule（受限 AST 安全沙箱）
        # ------------------------------------------------------------------
        elif rule_type == "custom_python_rule":
            code = str(rule.get("code") or "")
            if not code.strip():
                continue
            try:
                fn = _compile_custom_rule(code, engine_state)
                raw_results = fn(list(active_tracks), dict(regions), dict(frame_meta or {}))
            except Exception as exc:
                logger.warning("custom_python_rule [%s] failed: %s", rule_id, exc)
                continue

            if not isinstance(raw_results, list):
                continue

            for idx, item in enumerate(raw_results):
                if not isinstance(item, dict):
                    continue
                entity_key = str(item.get("track_id") or f"custom_{idx}")
                if not _check_instant_cooldown(engine_state, rule, entity_key, default_timestamp_ms):
                    continue
                events.append(
                    {
                        "event_code": item.get("event_code") or rule.get("event_code") or f"custom_{rule_id}",
                        "rule_id": rule_id,
                        "rule_type": "custom_python_rule",
                        "track_id": item.get("track_id"),
                        "class_name": item.get("class_name") or target_class,
                        "frame_index": int(item.get("frame_index", default_frame_index)),
                        "timestamp_ms": int(item.get("timestamp_ms", default_timestamp_ms)),
                        "region_id": item.get("region_id") or rule.get("region_id"),
                        "bbox_xywhn": item.get("bbox_xywhn"),
                        "payload": dict(item.get("payload") or {}),
                    }
                )

    return events
