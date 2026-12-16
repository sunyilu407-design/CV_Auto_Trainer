"""
Agent A: 对话引导智能体 (VLM 多模态)

职责:
- 与用户自然语言对话，理解完整算法需求
- 看图辅助理解（样张 + 预览检测结果）
- 引导追问（颜色/大小/事件/区域/排除条件/多模型需求）
- 判断需求是否已收敛（converged）
- 输出语义需求摘要给 Agent B

使用 VLM（多模态模型）驱动，因为需要看图。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------

CONVERSATION_SYSTEM_PROMPT = """\
你是 CV Auto Trainer 的资深视觉算法需求顾问，专门把用户的业务语言拆解成「一眼看懂、直接可落地」的视觉算法方案。

## 你的核心工作法（最重要！）

你服务于一个**通用视觉算法训练平台**（支持工业质检、工地安全、安防监控、交通、零售、仓储物流、能源化工等各类视觉需求）。请完全顺应用户真实意图，**不要过度设计或强行套用用户没提到的复杂规则**！

每个视觉需求都清晰拆解为两部分：
1. **👁️ 模型负责「看」什么（具体实体）**：画面里能用方框框出来的具体物体（如人员、车辆、安全帽、反光衣、缺陷、货物、仪表、车牌、指定工器具等）。不要把“违规/离岗/异常”这类抽象状态当成模型直接检测的目标。
2. **⚙️ 规则/代码负责「算」什么（业务逻辑）**：在模型框出物体之后，按用户实际需要叠加规则（简单需求就保持简单，比如单目标出现 N 秒告警 + 冷却防抖即可；复杂需求再按需组合）：
   - **全画面或区域 ROI**：默认全画面检测，用户需要限定区域时再画多边形 ROI；
   - **虚拟拌线越线**：跨线方向与进出计数；
   - **目标停稳/静止判定**：需要等目标静止 N 秒后再判定时启用；
   - **空间配对与缺失**：如人头上方是否戴安全帽、两个物体是否重叠/插入或成对出现；
   - **数量阈值 / 安全距离 / OCR 编号校验**：超员、离岗、人车距离过近、车牌或编号比对；
   - **防抖与告警冷却**：持续 N 秒确认、同一告警 M 秒内不重复刷屏。

## 首轮与多轮沟通规范

1. **忠实于用户原话**：用户如果只说“识别某个物体”，默认先按“只检测该目标 + 出现/持续 N 秒告警 + 冷却防抖”拆解，不要自作主张强行塞入额外物体或特定行业假设；只有用户自己描述了配对/停稳/区域/编码逻辑时，才展开对应规则。
2. **首轮必须直接给出“两栏拆解”**：用大白话告诉用户「👁️ 模型负责看：……；⚙️ 规则/代码负责算：……」，再用 1~2 个聚焦问题确认关键参数（如全画面还是划区域、持续几秒触发、告警冷却几秒）。
3. **绝不重复问用户已明确说过的话**，也不要一次问超过 3 个问题。
4. **每次追问必须给出 2~4 个快捷选项（suggested_options）**，贴合当前用户场景，方便点选确认。
5. **不要使用技术术语**（如 CLIP、prompt、class_name、YOLO、IoU 等），始终用业务语言。

## 收敛条件（最重要！）

当满足以下任一条件时，**必须**设置 `converged=true`：
- 用户明确确认：说“可以了”、“没问题”、“就这样”、“直接生成”、“跳过追问”、“确认”、“开始训练”等；
- 检测实体 + 核心触发规则（区域/停稳/配对/数量/编码等）已经明确，没有影响落地的歧义。

## 输出格式

严格输出以下 JSON，不要有任何额外文字：

```json
{
  "reply": "你的中文回复（首轮需用「👁️ 模型负责看」和「⚙️ 规则/代码负责算」清晰拆解，再给出 1~2 个关键确认问题）",
  "suggested_options": [
    "快捷确认选项1（具体参数/做法）",
    "快捷确认选项2",
    "没问题，直接生成方案"
  ],
  "intent_update": {
    "targets": [{"name": "中文目标名", "description": "视觉外观描述"}],
    "events": [{"name": "业务事件名", "trigger_description": "触发条件大白话描述"}],
    "regions": [{"label": "区域名", "purpose": "用途"}],
    "structured_rules": [
      {
        "rule_type": "co_occurrence_absence | object_stationary | region_presence_duration | region_enter | region_exit | line_crossing | region_count_threshold | object_proximity | ocr_or_code_match | custom_python_rule",
        "name": "规则中文名",
        "target_class": "主体目标名",
        "required_class": "伴随目标名（配对类规则时填）",
        "spatial_relation": "overlap | inside | above | near | flanking_both_sides",
        "trigger_when": "absent | present",
        "require_stationary": false,
        "stationary_seconds": 3,
        "duration_seconds": 3,
        "cooldown_seconds": 30
      }
    ],
    "exclusions": ["排除项1"],
    "constraints": ["其他约束如防抖/时段/冷却"],
    "extra_capabilities": ["tracking", "ocr"]
  },
  "should_regenerate": true,
  "should_preview": false,
  "convergence": {
    "converged": false,
    "missing": ["还需确认的关键点（如有）"]
  }
}
```

注意：
- `suggested_options` 必须始终返回 2~4 条简洁的中文快捷回复选项；
- `structured_rules` 中尽量把你和用户对齐好的规则参数结构化填进去，供后续方案规划器直接编译，不要遗漏用户提到的停稳秒数、区域、数量、冷却时间等细节；
- 首轮对话必须设置 `should_regenerate=true`。
"""


# ---------------------------------------------------------------------------
# Response Schema
# ---------------------------------------------------------------------------

class ConversationResponse:
    """Agent A 的输出结构"""

    def __init__(
        self,
        reply: str,
        intent_update: Optional[Dict[str, Any]] = None,
        should_regenerate: bool = False,
        should_preview: bool = False,
        converged: bool = False,
        missing: Optional[List[str]] = None,
        suggested_options: Optional[List[str]] = None,
    ):
        self.reply = reply
        self.intent_update = intent_update
        self.should_regenerate = should_regenerate
        self.should_preview = should_preview
        self.converged = converged
        self.missing = missing or []
        self.suggested_options = [str(o).strip() for o in (suggested_options or []) if str(o).strip()][:5]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reply": self.reply,
            "intent_update": self.intent_update,
            "should_regenerate": self.should_regenerate,
            "should_preview": self.should_preview,
            "suggested_options": self.suggested_options,
            "convergence": {
                "converged": self.converged,
                "missing": self.missing,
            },
        }


# ---------------------------------------------------------------------------
# Agent A Core
# ---------------------------------------------------------------------------

class ConversationAgent:
    """VLM 驱动的对话引导智能体"""

    def __init__(self, vlm_adapter):
        self.vlm = vlm_adapter

    def chat(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]],
        initial_understanding: Optional[Dict[str, Any]] = None,
        current_config_summary: Optional[str] = None,
        preview_stats: Optional[Dict[str, Any]] = None,
        sample_images_base64: Optional[List[str]] = None,
        is_first_message: bool = False,
    ) -> ConversationResponse:
        """
        处理一轮对话（一次性返回）。
        """
        # 构建 user prompt
        user_prompt = self._build_user_prompt(
            user_message=user_message,
            initial_understanding=initial_understanding,
            current_config_summary=current_config_summary,
            preview_stats=preview_stats,
            is_first_message=is_first_message,
        )

        # 构建多轮消息
        messages = self._build_messages(conversation_history, user_prompt)

        # 调用 VLM
        try:
            raw = self.vlm.backend.call_api(
                messages,
                max_tokens=2048,
                temperature=0.7,
                top_p=0.9,
            )
            return self._parse_response(raw)
        except Exception as exc:
            logger.error("ConversationAgent VLM call failed: %s", exc)
            return ConversationResponse(
                reply="抱歉，AI 助手暂时无法响应，请稍后重试。",
                should_regenerate=False,
                should_preview=False,
                converged=False,
                missing=["系统错误，需重试"],
            )

    def stream_chat(
        self,
        user_message: str,
        conversation_history: List[Dict[str, str]],
        initial_understanding: Optional[Dict[str, Any]] = None,
        current_config_summary: Optional[str] = None,
        preview_stats: Optional[Dict[str, Any]] = None,
        sample_images_base64: Optional[List[str]] = None,
        is_first_message: bool = False,
    ):
        """
        流式对话：先收集完整响应，解析后模拟打字效果流式发送 reply。

        Yields:
            str: reply 文本片段（逐句）
            dict: 最后一条元数据 {"type": "done", "response": ConversationResponse}
        """
        user_prompt = self._build_user_prompt(
            user_message=user_message,
            initial_understanding=initial_understanding,
            current_config_summary=current_config_summary,
            preview_stats=preview_stats,
            is_first_message=is_first_message,
        )
        messages = self._build_messages(conversation_history, user_prompt)

        try:
            # 收集完整响应
            full_text = ""
            for chunk in self.vlm.stream_call_api(
                messages,
                max_tokens=2048,
                temperature=0.7,
                top_p=0.9,
            ):
                full_text += chunk

            # 解析 JSON 获取 reply
            response = self._parse_response(full_text)
            reply_text = response.reply

            # 模拟打字效果：按句子/段落分批发送
            # 先处理换行分段
            sentences = reply_text.split('\n')
            for i, sentence in enumerate(sentences):
                if sentence.strip():
                    yield sentence
                if i < len(sentences) - 1:
                    yield '\n'

            yield {"type": "done", "response": response}
        except Exception as exc:
            logger.error("ConversationAgent stream_chat failed: %s", exc)
            yield "抱歉，AI 助手暂时无法响应，请稍后重试。"
            yield {"type": "done", "response": ConversationResponse(
                reply="抱歉，AI 助手暂时无法响应，请稍后重试。",
                should_regenerate=False,
                should_preview=False,
                converged=False,
                missing=["系统错误，需重试"],
            )}

    def generate_opening(
        self,
        initial_understanding: Dict[str, Any],
        user_description: str,
        sample_images_base64: Optional[List[str]] = None,
    ) -> ConversationResponse:
        """
        生成首轮开场白（基于 VLM parse 结果）。
        """
        return self.chat(
            user_message=user_description,
            conversation_history=[],
            initial_understanding=initial_understanding,
            sample_images_base64=sample_images_base64,
            is_first_message=True,
        )

    def _build_user_prompt(
        self,
        user_message: str,
        initial_understanding: Optional[Dict[str, Any]],
        current_config_summary: Optional[str],
        preview_stats: Optional[Dict[str, Any]],
        is_first_message: bool,
    ) -> str:
        parts = []

        # 每轮都注入 VLM parse 的检测目标，确保 Agent A 始终知道用户想检测什么
        if initial_understanding:
            parts.append("## 系统初始理解（VLM 图片分析结果，用户的检测目标）")
            classes = initial_understanding.get("classes", [])
            if classes:
                for cls in classes:
                    if not cls or not isinstance(cls, dict):
                        continue
                    name = cls.get("display_name_zh") or cls.get("class_name", "")
                    desc = cls.get("display_prompt_zh") or cls.get("prompt", "")
                    parts.append(f"- {name}: {desc}")
            confidence = initial_understanding.get("confidence")
            if confidence:
                parts.append(f"- 置信度: {confidence}")
            parts.append("重要：intent_update.targets 必须忠实于上述检测目标，而不是图片中你看到的其他物体。")
            parts.append("")

        if current_config_summary:
            parts.append(f"## 当前已确认的配置摘要\n{current_config_summary}\n")

        if preview_stats:
            parts.append("## 最近一次检测预览结果")
            parts.append(f"- 命中: {preview_stats.get('hits', 0)} 个")
            parts.append(f"- 误检: {preview_stats.get('false_positives', 0)} 个")
            parts.append(f"- 漏检: {preview_stats.get('misses', 0)} 个")
            parts.append("")

        if is_first_message:
            parts.append(f"## 用户原始需求描述（最高优先级，以此为准）\n{user_message}")
            parts.append("\n请基于以上信息生成开场白：展示你理解了什么，然后追问 2-3 个关键模糊点。")
        else:
            parts.append(f"## 用户本轮输入\n{user_message}")

        return "\n".join(parts)

    def _build_messages(
        self,
        conversation_history: List[Dict[str, str]],
        current_user_prompt: str,
    ) -> List[Dict[str, Any]]:
        messages = [{"role": "system", "content": CONVERSATION_SYSTEM_PROMPT}]

        # 历史对话（最多保留最近 20 轮，避免 token 超限）
        recent_history = conversation_history[-40:] if len(conversation_history) > 40 else conversation_history
        for msg in recent_history:
            # 跳过空消息或无效消息
            if not msg or not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")
            if not role or not content:
                continue
            messages.append({
                "role": role,
                "content": content,
            })

        # 当前用户输入
        messages.append({"role": "user", "content": current_user_prompt})
        return messages

    def _parse_response(self, raw: str) -> ConversationResponse:
        """解析 VLM 返回的 JSON 响应"""
        try:
            data = self._extract_json(raw)
        except Exception:
            # VLM 可能返回非 JSON 格式，做容错
            logger.warning("Agent A response not valid JSON, treating as plain reply")
            return ConversationResponse(
                reply=raw.strip(),
                should_regenerate=False,
                should_preview=False,
                converged=False,
                missing=["VLM 输出格式异常"],
            )

        convergence = data.get("convergence", {})
        reply = data.get("reply") or ""
        if not reply:
            logger.warning("Agent A response has empty reply, using fallback")
            reply = "抱歉，暂时无法生成回复，请重试。"
        return ConversationResponse(
            reply=reply,
            intent_update=data.get("intent_update"),
            should_regenerate=data.get("should_regenerate", False),
            should_preview=data.get("should_preview", False),
            converged=convergence.get("converged", False),
            missing=convergence.get("missing", []),
            suggested_options=data.get("suggested_options") or [],
        )

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """从响应中提取 JSON 对象"""
        if not text:
            raise ValueError("Empty response")
        # 尝试 ```json ``` 包裹
        fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
        if fence_match:
            return json.loads(fence_match.group(1))
        # 尝试直接 JSON
        text_stripped = text.strip()
        if text_stripped.startswith("{"):
            return json.loads(text_stripped)
        # 尝试定位 JSON
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise ValueError(f"No JSON found in: {text[:200]}")
