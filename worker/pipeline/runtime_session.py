from copy import deepcopy
from typing import Any, Dict, List

from pipeline.event_engine import evaluate_pipeline_events
from pipeline.tracking_runtime import update_track_states


class RuntimeSession:
    """统一离线/流式规则运行时会话（支持 R1 全部规则算子、防抖、冷却、停稳判定与越线计数）。"""

    def __init__(self, pipeline_config: Dict[str, Any]):
        self.pipeline_config = pipeline_config or {}
        self.regions = list(self.pipeline_config.get("regions", []))
        self.track_states: List[Dict[str, Any]] = []
        self.engine_state: Dict[str, Any] = {}
        self.last_frame_index: int = 0
        self.last_timestamp_ms: int = 0

    def get_live_status(self) -> Dict[str, Any]:
        """返回当前实时合规状态与活跃告警列表，供外部发油/安防系统 REST 轮询。"""
        active_alerts = list((self.engine_state.get("active_alerts") or {}).values())
        active_tracks = [t for t in self.track_states if int(t.get("lost_frames", 0)) == 0]
        return {
            "compliant": len(active_alerts) == 0,
            "active_alert_count": len(active_alerts),
            "active_alerts": deepcopy(active_alerts),
            "track_count": len(active_tracks),
            "last_frame_index": self.last_frame_index,
            "last_timestamp_ms": self.last_timestamp_ms,
        }

    def process_frame(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        frame_index = int(frame.get("frame_index", len(self.track_states) + 1))
        timestamp_ms = int(frame.get("timestamp_ms", 0))
        self.last_frame_index = frame_index
        self.last_timestamp_ms = timestamp_ms
        detections = list(frame.get("detections", []))
        frame_meta = dict(frame.get("frame_meta") or {})
        if "clock_hhmm" in frame and "clock_hhmm" not in frame_meta:
            frame_meta["clock_hhmm"] = frame["clock_hhmm"]
        frame_meta.setdefault("frame_index", frame_index)
        frame_meta.setdefault("timestamp_ms", timestamp_ms)

        previous_tracks = deepcopy(self.track_states)

        self.track_states = update_track_states(
            existing_tracks=self.track_states,
            detections=detections,
            frame_index=frame_index,
            timestamp_ms=timestamp_ms,
            regions=self.regions,
        )
        events = evaluate_pipeline_events(
            pipeline_config=self.pipeline_config,
            track_states=self.track_states,
            previous_tracks=previous_tracks,
            engine_state=self.engine_state,
            frame_meta=frame_meta,
        )

        return {
            "frame_index": frame_index,
            "timestamp_ms": timestamp_ms,
            "track_states": deepcopy(self.track_states),
            "events": events,
        }
