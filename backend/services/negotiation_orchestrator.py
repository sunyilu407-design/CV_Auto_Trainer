"""
需求确认编排器 (Negotiation Orchestrator)

协调 Agent A (对话引导) + Agent B (配置生成) 的调用顺序：
1. 从 DB 加载对话历史
2. 调用 Agent A → 获取 reply + intent_update + should_regenerate
3. if should_regenerate → 调用 Agent B → 获取 updated_config
4. 追加本轮消息到历史
5. 返回前端: reply + config + convergence
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from models.db import NegotiationConversation
from services.conversation_agent import ConversationAgent, ConversationResponse
from services.config_generator_agent import ConfigGeneratorAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Convergence Detection Helpers (shared by /chat and /chat/stream)
# ---------------------------------------------------------------------------

FORCE_CONVERGE_KEYWORDS = (
    "直接生成",
    "直接生成配置",
    "生成方案",
    "生成配置",
    "按照这个配置",
    "按这个配置",
    "按照这个方案",
    "按这个方案",
    "按此配置",
    "按此方案",
    "按上面",
    "按上述",
    "按刚才",
    "就按这个",
    "就这么定",
    "跳过追问",
    "不用追问",
    "不需要追问",
    "可以了",
    "没问题",
    "就这样",
    "确认",
    "开始训练",
    "锁定方案",
    "锁定配置",
    "同意",
    "可以，按",
    "可以,按",
    "好的，按",
    "好的,按",
    "行，按",
    "行,按",
    "好，就",
    "行，就",
)

SHORT_CONFIRM_EXACT = {
    "可以", "好的", "好", "行", "ok", "yes", "嗯", "没问题", "确认", "同意", "生成", "就这样",
}

ASSISTANT_LOCK_KEYWORDS = (
    "配置已锁定",
    "方案已锁定",
    "已锁定方案",
    "已锁定配置",
    "我这就按",
    "这就按",
    "这就为你生成",
    "这就为您生成",
    "马上为你生成",
)


def is_user_confirming_generation(message: Optional[str]) -> bool:
    """判断用户本轮消息是否明确表达了确认/按此配置生成方案的意图。"""
    if not message:
        return False
    text = message.strip()
    if not text or text == "__INIT__":
        return False
    lower = text.lower().rstrip("。.!！~～")
    if lower in SHORT_CONFIRM_EXACT:
        return True
    return any(kw in text for kw in FORCE_CONVERGE_KEYWORDS)


def is_assistant_locking_plan(reply: Optional[str]) -> bool:
    """判断 AI 回复本身是否已明确宣称锁定方案/开始生成，防止嘴上说生成但未置 converged。"""
    if not reply:
        return False
    return any(kw in reply for kw in ASSISTANT_LOCK_KEYWORDS)


def has_valid_classes(config: Optional[Dict[str, Any]]) -> bool:
    """判断检测配置中是否已有非空 classes。"""
    if not isinstance(config, dict):
        return False
    classes = config.get("classes")
    return isinstance(classes, list) and len(classes) > 0


# ---------------------------------------------------------------------------
# Response DTO
# ---------------------------------------------------------------------------

class OrchestratorResponse:
    """编排器最终返回给前端的结构"""

    def __init__(
        self,
        conversation_id: str,
        reply: str,
        updated_config: Optional[Dict[str, Any]] = None,
        should_preview: bool = False,
        converged: bool = False,
        missing: Optional[List[str]] = None,
        suggested_options: Optional[List[str]] = None,
    ):
        self.conversation_id = conversation_id
        self.reply = reply
        self.updated_config = updated_config
        self.should_preview = should_preview
        self.converged = converged
        self.missing = missing or []
        self.suggested_options = suggested_options or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "reply": self.reply,
            "updated_config": self.updated_config,
            "should_preview": self.should_preview,
            "suggested_options": self.suggested_options,
            "convergence": {
                "converged": self.converged,
                "missing": self.missing,
            },
        }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class NegotiationOrchestrator:
    """
    编排 Agent A + Agent B 的协作。
    """

    def __init__(
        self,
        vlm_adapter,
        settings_obj=None,
        db: Optional[Session] = None,
    ):
        self.vlm_adapter = vlm_adapter
        self.settings_obj = settings_obj
        self.db = db
        self.agent_a = ConversationAgent(vlm_adapter)
        self.agent_b = ConfigGeneratorAgent.create(settings_obj, vlm_adapter)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def handle_chat(
        self,
        task_id: str,
        message: str,
        conversation_id: Optional[str] = None,
        preview_stats: Optional[Dict[str, Any]] = None,
        sample_images_base64: Optional[List[str]] = None,
        initial_understanding: Optional[Dict[str, Any]] = None,
        user_description: Optional[str] = None,
        is_init_signal: bool = False,
    ) -> OrchestratorResponse:
        """
        处理一轮对话。

        Args:
            task_id: 任务 ID
            message: 用户消息
            conversation_id: 对话 ID（首次为 None，后端创建）
            preview_stats: 预览统计
            sample_images_base64: 样张
            initial_understanding: VLM parse 初始结果（首轮时提供）
        """
        # 1. 加载或创建对话
        conv = self._get_or_create_conversation(task_id, conversation_id)

        # 判断是否首轮
        existing_messages = conv.messages or []
        is_first = len(existing_messages) == 0
        logger.info(
            "handle_chat: task=%s, conv_id=%s, is_first=%s, is_init=%s, msg_count=%d, "
            "has_initial=%s, user_desc=%s",
            task_id, conv.id, is_first, is_init_signal, len(existing_messages),
            bool(initial_understanding),
            (user_description or "")[:60],
        )

        # __INIT__ + 已有对话 + 有用户真实消息：恢复上次状态
        has_user_messages = any(m.get("role") == "user" for m in existing_messages)
        if is_init_signal and has_user_messages:
            last_assistant = next(
                (m for m in reversed(existing_messages) if m.get("role") == "assistant"),
                None,
            )
            reply = last_assistant["content"] if last_assistant else "对话已恢复，请继续。"
            logger.info("__INIT__ on existing conv (%d msgs, has user msgs): restoring", len(existing_messages))
            return OrchestratorResponse(
                conversation_id=conv.id,
                reply=reply,
                updated_config=conv.current_config,
                should_preview=False,
                converged=conv.confirmed or False,
                missing=[],
            )

        # __INIT__ + 旧对话只有 AI 回复（无用户消息）：视为需要重新开始
        if is_init_signal and len(existing_messages) > 0 and not has_user_messages:
            logger.info("__INIT__ on stale conv (%d msgs, no user msgs): resetting to first turn", len(existing_messages))
            conv.messages = []
            existing_messages = []
            is_first = True

        # 当前配置摘要
        config_summary = self._summarize_config(conv.current_config) if conv.current_config else None

        import time as _time

        # 2. 首轮优化：调用 Agent A 生成智能开场白
        #    基于用户已说的内容，智能生成追问（不重复用户已说的）
        if is_first and initial_understanding:
            _t0 = _time.monotonic()
            classes = initial_understanding.get("classes", []) or []
            target_names = [
                c.get("display_name_zh") or c.get("class_name", "")
                for c in classes if c and isinstance(c, dict) and (c.get("display_name_zh") or c.get("class_name"))
            ]
            targets_str = "、".join(target_names) if target_names else "目标"

            # 构建首轮 prompt：用户已说的内容 + 明确要求智能生成
            user_context = (
                f"用户已明确说明的内容：\n"
                f"- 检测目标：{targets_str}\n"
                f"- 用户原始需求：{user_description or '无'}\n\n"
                f"重要：你必须基于以上内容，用简洁自然的方式开场。不要问用户已经说过的问题，"
                f"而是追问用户还没有提到的关键维度（如：告警方式、排除场景、精度要求等）。"
            )

            # 调用 Agent A 生成智能开场白
            agent_a_response = self.agent_a.chat(
                user_message=user_context,
                conversation_history=[],
                initial_understanding=initial_understanding,
                current_config_summary=None,
                preview_stats=None,
                sample_images_base64=sample_images_base64,
                is_first_message=True,
            )
            logger.info(
                "First turn Agent A done in %.1fs: reply_len=%d, should_regen=%s, converged=%s",
                _time.monotonic() - _t0,
                len(agent_a_response.reply),
                agent_a_response.should_regenerate,
                agent_a_response.converged,
            )

            # 生成基础配置，并保留 Agent A 首轮拆解出的结构化规则提示
            updated_config = self._fallback_config_from_vlm(initial_understanding)
            if agent_a_response.intent_update:
                hints = dict(updated_config.get("algorithm_hints") or {})
                for k in ("events", "regions", "structured_rules", "extra_capabilities", "constraints"):
                    if agent_a_response.intent_update.get(k):
                        hints[k] = agent_a_response.intent_update[k]
                if hints:
                    updated_config["algorithm_hints"] = hints
            conv.current_config = updated_config
            conv.algorithm_hints = updated_config.get("algorithm_hints")

        else:
            # 非首轮：调用 Agent A（始终传入 initial_understanding + user_description）
            _t0 = _time.monotonic()
            agent_a_response = self.agent_a.chat(
                user_message=message,
                conversation_history=conv.messages or [],
                initial_understanding=initial_understanding,
                current_config_summary=config_summary,
                preview_stats=preview_stats,
                sample_images_base64=sample_images_base64,
                is_first_message=False,
            )
            logger.info(
                "Agent A done in %.1fs: reply_len=%d, should_regen=%s, converged=%s",
                _time.monotonic() - _t0,
                len(agent_a_response.reply),
                agent_a_response.should_regenerate,
                agent_a_response.converged,
            )

            # 生成/更新配置
            updated_config = None
            if agent_a_response.should_regenerate and agent_a_response.intent_update:
                # 后续轮次：正常使用 Agent A 的 intent_update
                try:
                    context = self._build_conversation_context(conv.messages or [], message)
                    if user_description:
                        context = f"用户原始需求描述：{user_description}\n\n{context}"
                    updated_config = self.agent_b.generate_config(
                        intent_summary=agent_a_response.intent_update,
                        conversation_context=context,
                    )
                    conv.current_config = updated_config
                    conv.algorithm_hints = updated_config.get("algorithm_hints")
                except Exception as exc:
                    logger.warning("Agent B config generation failed: %s", exc)
                    # Agent B 失败时用 VLM parse 兜底，确保前端有配置可展示
                    # 注意：不能用 "not conv.current_config" 做条件，因为首轮已设置过
                    if initial_understanding:
                        updated_config = self._fallback_config_from_vlm(initial_understanding)
                        conv.current_config = updated_config
                        logger.info("Using fallback config from VLM parse after Agent B failure")
                    agent_a_response.reply += "\n\n（配置生成暂时失败，已使用基础配置，不影响继续沟通）"

        # 4. 更新对话历史（__INIT__ 信号不记录为用户消息）
        messages = list(conv.messages or [])
        if message and not is_init_signal:
            messages.append({
                "role": "user",
                "content": message,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        # 强制收敛：用户明确要求按此配置生成，或 AI 已宣称锁定配置时，确保收敛并生成完整配置
        force_converged = is_user_confirming_generation(message) or is_assistant_locking_plan(agent_a_response.reply)
        final_converged = force_converged or agent_a_response.converged

        # 收敛或仍无有效检测类别时，兜底调用 Agent B 生成最终配置
        if final_converged and (updated_config is None or not has_valid_classes(conv.current_config)):
            updated_config = self.generate_or_fallback_config(
                conv=conv,
                intent_update=agent_a_response.intent_update,
                latest_message=message,
                latest_reply=agent_a_response.reply,
                user_description=user_description,
                initial_understanding=initial_understanding,
            )

        messages.append({
            "role": "assistant",
            "content": agent_a_response.reply,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": {
                "should_regenerate": agent_a_response.should_regenerate,
                "should_preview": agent_a_response.should_preview,
                "converged": final_converged,
                "config_updated": updated_config is not None,
                "suggested_options": agent_a_response.suggested_options,
            },
        })
        conv.messages = messages
        conv.confirmed = False  # 有新消息，未确认
        conv.updated_at = datetime.now(timezone.utc)

        # 5. 持久化
        if self.db:
            self.db.add(conv)
            self.db.commit()
            self.db.refresh(conv)

        # 6. 返回
        return OrchestratorResponse(
            conversation_id=conv.id,
            reply=agent_a_response.reply,
            updated_config=updated_config,
            should_preview=agent_a_response.should_preview,
            converged=final_converged,
            missing=agent_a_response.missing if not force_converged else [],
            suggested_options=agent_a_response.suggested_options,
        )

    def confirm(self, task_id: str, conversation_id: str) -> Dict[str, Any]:
        """
        确认需求，标记对话完成，返回最终配置。
        """
        conv = self._get_conversation(task_id, conversation_id)
        if not conv:
            raise ValueError(f"对话不存在: {conversation_id}")

        conv.confirmed = True
        conv.updated_at = datetime.now(timezone.utc)

        if self.db:
            self.db.add(conv)
            self.db.commit()

        return {
            "finalized_config": conv.current_config,
            "algorithm_hints": conv.algorithm_hints,
            "conversation_id": conv.id,
        }

    def get_conversation(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        获取任务的对话记录（用于恢复）。
        """
        conv = self._get_latest_conversation(task_id)
        if not conv:
            return None
        return {
            "conversation_id": conv.id,
            "messages": conv.messages or [],
            "current_config": conv.current_config,
            "algorithm_hints": conv.algorithm_hints,
            "confirmed": conv.confirmed,
            "preview_count": conv.preview_count,
        }

    def increment_preview_count(self, task_id: str, conversation_id: str) -> None:
        """预览计数 +1"""
        conv = self._get_conversation(task_id, conversation_id)
        if conv:
            conv.preview_count = (conv.preview_count or 0) + 1
            conv.updated_at = datetime.now(timezone.utc)
            if self.db:
                self.db.add(conv)
                self.db.commit()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_or_create_conversation(
        self, task_id: str, conversation_id: Optional[str]
    ) -> NegotiationConversation:
        """获取已有对话或创建新对话"""
        if conversation_id and self.db:
            conv = (
                self.db.query(NegotiationConversation)
                .filter_by(id=conversation_id, task_id=task_id)
                .first()
            )
            if conv:
                return conv

        # 尝试找到该任务的最新未确认对话
        existing = self._get_latest_conversation(task_id)
        if existing and not existing.confirmed:
            return existing

        # 创建新对话（立即 commit 释放写锁，避免后续 VLM 调用期间阻塞其他请求）
        conv = NegotiationConversation(task_id=task_id)
        if self.db:
            self.db.add(conv)
            self.db.commit()
        return conv

    def _get_conversation(
        self, task_id: str, conversation_id: str
    ) -> Optional[NegotiationConversation]:
        if not self.db:
            return None
        return (
            self.db.query(NegotiationConversation)
            .filter_by(id=conversation_id, task_id=task_id)
            .first()
        )

    def _get_latest_conversation(self, task_id: str) -> Optional[NegotiationConversation]:
        if not self.db:
            return None
        return (
            self.db.query(NegotiationConversation)
            .filter_by(task_id=task_id)
            .order_by(NegotiationConversation.updated_at.desc())
            .first()
        )

    @staticmethod
    def _fallback_config_from_vlm(initial_understanding: Dict[str, Any]) -> Dict[str, Any]:
        """
        Agent B 失败时的兜底：直接把 VLM parse 的 classes 包装为初始配置。
        不如 Agent B 生成的完整（缺少 vocab/algorithm_hints），但至少能显示正确的类别。
        """
        classes = initial_understanding.get("classes", []) or []
        return {
            "classes": classes,
            "detection_rules": {
                "conf_threshold": 0.25,
                "iou_threshold": 0.45,
                "post_filters": [{"type": "min_area", "value": 0.001, "unit": "relative"}],
            },
            "vocab": {
                cls.get("class_name", f"class_{i}") if cls and isinstance(cls, dict) else f"class_{i}": {
                    "primary": cls.get("prompt", "") if cls and isinstance(cls, dict) else "",
                    "aliases": cls.get("prompt_aliases", []) if cls and isinstance(cls, dict) else [],
                    "context_anchors": [],
                }
                for i, cls in enumerate(classes)
            },
            "algorithm_hints": None,
        }

    @staticmethod
    def _build_intent_from_vlm_result(
        initial_understanding: Dict[str, Any],
        agent_a_intent: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        从 VLM parse 的可靠结果构建 intent_summary 给 Agent B。
        首轮使用：确保 Agent B 配置基于真实 VLM 结果，不走 Agent A 可能偏差的输出。
        """
        classes = initial_understanding.get("classes", []) or []
        targets = []
        for cls in classes:
            if not cls or not isinstance(cls, dict):
                continue
            target = {
                "name": cls.get("display_name_zh") or cls.get("class_name", "") or "",
                "description": cls.get("display_prompt_zh") or cls.get("prompt", "") or "",
            }
            color = cls.get("display_color_hint_zh") or cls.get("color_hint", "")
            if color:
                target["color"] = color
            neg = cls.get("display_negative_prompt_zh") or cls.get("negative_prompt", "")
            if neg:
                target["exclusion_note"] = neg
            targets.append(target)

        # 合并 Agent A 可能补充的事件、区域等（如果有）
        intent: Dict[str, Any] = {"targets": targets}
        if agent_a_intent:
            for key in ("events", "regions", "exclusions", "constraints", "extra_capabilities"):
                val = agent_a_intent.get(key)
                if val:
                    intent[key] = val

        return intent

    @staticmethod
    def _summarize_config(config: Optional[Dict[str, Any]]) -> str:
        """简要摘要当前配置，供 Agent A 参考"""
        if not config:
            return "无"
        parts = []
        classes = config.get("classes", []) or []
        if classes:
            names = [c.get("display_name_zh") or c.get("class_name", "") for c in classes if c and isinstance(c, dict)]
            parts.append(f"检测目标: {', '.join(names)}")

        hints = config.get("algorithm_hints", {})
        if hints and isinstance(hints, dict) and hints.get("scenario_type"):
            parts.append(f"场景: {hints['scenario_type']}")
        events = hints.get("events", []) if hints and isinstance(hints, dict) else []
        if events:
            event_names = [e.get("name_zh", "") for e in events if e and isinstance(e, dict)]
            parts.append(f"事件: {', '.join(event_names)}")

        rules = config.get("detection_rules", {})
        if rules.get("conf_threshold"):
            parts.append(f"置信度阈值: {rules['conf_threshold']}")

        return " | ".join(parts) if parts else "无"

    def build_effective_intent_summary(
        self,
        conv: NegotiationConversation,
        intent_update: Optional[Dict[str, Any]],
        user_description: Optional[str],
        latest_message: Optional[str],
        latest_reply: Optional[str],
        initial_understanding: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """当 Agent A 本轮未输出或仅输出不完整 intent_update 时，合并历史与上下文合成完整意图摘要。"""
        merged: Dict[str, Any] = dict(intent_update) if isinstance(intent_update, dict) else {}

        # 若缺少 targets，优先从已有配置 / VLM 初始理解补全
        if not merged.get("targets"):
            targets = []
            existing_classes = (conv.current_config or {}).get("classes") if isinstance(conv.current_config, dict) else None
            if isinstance(existing_classes, list) and existing_classes:
                for cls in existing_classes:
                    if isinstance(cls, dict):
                        name = cls.get("display_name_zh") or cls.get("class_name") or ""
                        if name:
                            targets.append({
                                "name": name,
                                "description": cls.get("display_prompt_zh") or cls.get("prompt") or name,
                            })
            elif initial_understanding:
                vlm_intent = self._build_intent_from_vlm_result(initial_understanding)
                targets = vlm_intent.get("targets") or []
            if targets:
                merged["targets"] = targets

        # 合并之前轮次已经收集到的 algorithm_hints（事件/区域/规则/约束）
        prev_hints = conv.algorithm_hints if isinstance(conv.algorithm_hints, dict) else {}
        for k in ("events", "regions", "structured_rules", "extra_capabilities", "constraints"):
            if not merged.get(k) and prev_hints.get(k):
                merged[k] = prev_hints[k]

        if user_description and not merged.get("user_description"):
            merged["user_description"] = user_description
        if latest_reply and not merged.get("confirmed_plan_summary"):
            merged["confirmed_plan_summary"] = latest_reply[:600]
        if latest_message and not merged.get("latest_user_confirmation"):
            merged["latest_user_confirmation"] = latest_message[:300]
        return merged

    def generate_or_fallback_config(
        self,
        conv: NegotiationConversation,
        intent_update: Optional[Dict[str, Any]],
        latest_message: str,
        latest_reply: str = "",
        user_description: Optional[str] = None,
        initial_understanding: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """调用 Agent B 生成完整检测配置；若失败或返回空类别则回退至已有配置/VLM兜底。"""
        effective_intent = self.build_effective_intent_summary(
            conv=conv,
            intent_update=intent_update,
            user_description=user_description,
            latest_message=latest_message,
            latest_reply=latest_reply,
            initial_understanding=initial_understanding,
        )
        context = self._build_conversation_context(conv.messages or [], latest_message, latest_reply)
        if user_description:
            context = f"用户原始需求描述：{user_description}\n\n{context}"

        updated_config: Optional[Dict[str, Any]] = None
        try:
            updated_config = self.agent_b.generate_config(
                intent_summary=effective_intent,
                conversation_context=context,
            )
            if has_valid_classes(updated_config):
                conv.current_config = updated_config
                conv.algorithm_hints = updated_config.get("algorithm_hints")
                logger.info("Agent B generated valid config with %d classes", len(updated_config.get("classes", [])))
                return updated_config
            logger.warning("Agent B returned config without classes, falling back")
        except Exception as exc:
            logger.warning("Agent B config generation failed: %s", exc)

        # 兜底 1：已有有效配置保留并补充结构化 hints
        if has_valid_classes(conv.current_config):
            updated_config = dict(conv.current_config)
        # 兜底 2：VLM 初始理解
        elif initial_understanding and initial_understanding.get("classes"):
            updated_config = self._fallback_config_from_vlm(initial_understanding)
        # 兜底 3：从 effective_intent.targets 直接构造基础配置
        elif effective_intent.get("targets"):
            fallback_classes = []
            for idx, t in enumerate(effective_intent["targets"]):
                if not isinstance(t, dict):
                    continue
                zh_name = str(t.get("name") or f"target_{idx + 1}").strip()
                desc = str(t.get("description") or zh_name).strip()
                fallback_classes.append({
                    "class_name": f"target_{idx + 1}",
                    "display_name_zh": zh_name,
                    "prompt": desc,
                    "display_prompt_zh": desc,
                    "negative_prompt": "",
                    "display_negative_prompt_zh": "",
                })
            if fallback_classes:
                updated_config = self._fallback_config_from_vlm({"classes": fallback_classes})

        if updated_config is not None:
            hints = dict(updated_config.get("algorithm_hints") or {})
            for k in ("events", "regions", "structured_rules", "extra_capabilities", "constraints"):
                if effective_intent.get(k) and not hints.get(k):
                    hints[k] = effective_intent[k]
            if hints:
                updated_config["algorithm_hints"] = hints
            conv.current_config = updated_config
            conv.algorithm_hints = updated_config.get("algorithm_hints")
        return updated_config

    @staticmethod
    def _build_conversation_context(
        history: List[Dict[str, Any]],
        current_message: str,
        latest_reply: str = "",
    ) -> str:
        """构建完整对话上下文（含用户与 AI 确认的方案要点）给 Agent B"""
        lines: List[str] = []
        recent = [m for m in (history or []) if isinstance(m, dict) and m.get("content")][-10:]
        for m in recent:
            role_label = "用户" if m.get("role") == "user" else "AI顾问"
            lines.append(f"- {role_label}：{str(m['content'])[:400]}")
        if current_message and current_message != "__INIT__":
            lines.append(f"- 用户：{current_message[:400]}")
        if latest_reply:
            lines.append(f"- AI顾问：{latest_reply[:500]}")
        return "完整需求协商对话：\n" + ("\n".join(lines) if lines else "- 无")
