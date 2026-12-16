"""
需求确认对话 API 路由

提供:
- POST /api/negotiate/chat — 发送对话消息（一次性返回）
- POST /api/negotiate/chat/stream — SSE 流式对话（实时打字效果）
- POST /api/negotiate/confirm — 确认需求，进入下一阶段
- GET  /api/negotiate/conversation/{task_id} — 获取/恢复对话历史
"""

import logging
import httpx
from pathlib import Path
from types import SimpleNamespace as _SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional

from models.database import get_db
from routers.auth import require_auth
from services.vlm_adapter import VLMAdapter
from services.settings_manager import get_settings, decrypt_value
from services.task_access import get_task_for_user
from services.negotiation_orchestrator import (
    NegotiationOrchestrator,
    is_user_confirming_generation,
    is_assistant_locking_plan,
    has_valid_classes,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/negotiate", tags=["negotiate"])


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class NegotiateChatRequest(BaseModel):
    task_id: str
    message: str
    conversation_id: Optional[str] = None
    preview_stats: Optional[dict] = None
    include_initial: bool = False  # 是否传入 VLM parse 初始结果
    user_description: Optional[str] = None  # 阶段一录入的业务需求描述


class NegotiateConfirmRequest(BaseModel):
    task_id: str
    conversation_id: str


def _resolve_task_user_description(
    task,
    payload_desc: Optional[str],
    db: Optional[Session] = None,
) -> str:
    """统一读取阶段一录入的业务需求描述，并在前端首次透传时自动回写到 task.workflow_state。"""
    cleaned = (payload_desc or "").strip()
    wf = dict(task.workflow_state or {}) if isinstance(getattr(task, "workflow_state", None), dict) else {}
    stored = str(wf.get("userDescription") or wf.get("user_description") or getattr(task, "user_description", "") or "").strip()
    if cleaned:
        if cleaned != stored:
            wf["userDescription"] = cleaned
            task.workflow_state = wf
            if db is not None:
                db.add(task)
                db.commit()
        return cleaned
    return stored


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_vlm_adapter(settings) -> VLMAdapter:
    """从用户设置构建 VLM adapter"""
    return VLMAdapter(
        provider=settings.vlm_provider,
        base_url=settings.vlm_base_url,
        api_key=decrypt_value(settings.vlm_api_key_encrypted) if settings.vlm_api_key_encrypted else "",
        api_format=settings.vlm_api_format,
        model=settings.vlm_model,
        temperature=settings.vlm_temperature,
        top_p=settings.vlm_top_p,
    )


def _build_reasoning_settings_ns(settings_row) -> _SimpleNamespace:
    """把 DB UserSettings 行打包成 reasoning_adapter 工厂期望的对象（API key 已解密）。"""
    enabled = getattr(settings_row, "reasoning_enabled", None)
    if enabled is None:
        enabled = True
    return _SimpleNamespace(
        reasoning_enabled=bool(enabled),
        reasoning_provider=(getattr(settings_row, "reasoning_provider", "") or "").strip() or "deepseek",
        reasoning_base_url=getattr(settings_row, "reasoning_base_url", "") or "",
        reasoning_api_key=decrypt_value(getattr(settings_row, "reasoning_api_key_encrypted", "") or ""),
        reasoning_model=getattr(settings_row, "reasoning_model", "") or "",
    )


def _build_orchestrator(settings, vlm_adapter, db: Session) -> NegotiationOrchestrator:
    """构建编排器实例"""
    reasoning_ns = _build_reasoning_settings_ns(settings)
    return NegotiationOrchestrator(
        vlm_adapter=vlm_adapter,
        settings_obj=reasoning_ns,
        db=db,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/chat")
def negotiate_chat(
    payload: NegotiateChatRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    发送对话消息，返回 AI 回复 + 可能的配置更新。
    """
    # 验证任务归属
    task = get_task_for_user(db, payload.task_id, current_user)

    # 检查 VLM 配置
    settings = get_settings(db, current_user["user_id"])
    if not settings.vlm_provider or not settings.vlm_api_key_encrypted:
        raise HTTPException(
            status_code=400,
            detail="请先在设置中配置 VLM 模型才能开始需求确认",
        )

    vlm_adapter = _build_vlm_adapter(settings)
    orchestrator = _build_orchestrator(settings, vlm_adapter, db)

    # 获取初始理解（每轮都传，确保 Agent A 始终知道用户的检测目标）
    initial_understanding = None
    if task.vlm_result:
        initial_understanding = (
            task.vlm_result if isinstance(task.vlm_result, dict)
            else {"classes": task.vlm_result}
        )

    # 统一解析阶段一录入的业务需求描述（优先用前端透传，其次用 DB workflow_state）
    task_user_desc = _resolve_task_user_description(task, payload.user_description, db)

    # 如果是 __INIT__ 信号，替换为任务的原始需求描述
    effective_message = payload.message
    if payload.message == "__INIT__":
        effective_message = task_user_desc or "请帮我分析需求"

    logger.info(
        "negotiate_chat: task=%s, is_init=%s, include_initial=%s, "
        "has_vlm_result=%s, effective_message=%s",
        payload.task_id,
        payload.message == "__INIT__",
        payload.include_initial,
        bool(task.vlm_result),
        effective_message[:80] if effective_message else "(empty)",
    )
    if initial_understanding:
        classes = initial_understanding.get("classes", []) or []
        logger.info(
            "initial_understanding: %d classes -> %s",
            len(classes),
            [c.get("display_name_zh") or c.get("class_name", "") for c in classes[:5] if c and isinstance(c, dict)],
        )

    # 执行对话
    result = orchestrator.handle_chat(
        task_id=payload.task_id,
        message=effective_message,
        conversation_id=payload.conversation_id,
        preview_stats=payload.preview_stats,
        initial_understanding=initial_understanding,
        user_description=task_user_desc,
        is_init_signal=(payload.message == "__INIT__"),
    )

    return {"code": 0, "msg": "ok", "data": result.to_dict()}


@router.post("/chat/stream")
async def negotiate_chat_stream(
    payload: NegotiateChatRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    SSE 流式对话：AI 回复实时推送，前端边收边渲染。

    SSE 事件类型：
    - text  : AI 回复文本片段（逐 token/逐句）
    - done  : 结束标记，包含完整结构化数据
    - error  : 出错时发送
    """
    import asyncio
    import json
    from datetime import datetime, timezone

    task = get_task_for_user(db, payload.task_id, current_user)

    settings = get_settings(db, current_user["user_id"])
    if not settings.vlm_provider or not settings.vlm_api_key_encrypted:
        raise HTTPException(
            status_code=400,
            detail="请先在设置中配置 VLM 模型才能开始需求确认",
        )

    vlm_adapter = _build_vlm_adapter(settings)
    orchestrator = _build_orchestrator(settings, vlm_adapter, db)

    initial_understanding = None
    if task.vlm_result:
        initial_understanding = (
            task.vlm_result if isinstance(task.vlm_result, dict)
            else {"classes": task.vlm_result}
        )

    task_user_desc = _resolve_task_user_description(task, payload.user_description, db)

    effective_message = payload.message
    if payload.message == "__INIT__":
        effective_message = task_user_desc or "请帮我分析需求"

    is_init_signal = payload.message == "__INIT__"

    logger.info(
        "negotiate_chat_stream: task=%s, is_init=%s, has_vlm_result=%s, user_desc=%s",
        payload.task_id,
        is_init_signal,
        bool(task.vlm_result),
        task_user_desc[:50],
    )
    if initial_understanding:
        classes = initial_understanding.get("classes", []) or []
        logger.info("initial_understanding: %d classes", len(classes))
    else:
        logger.warning("No initial_understanding - vlm_result is empty!")

    async def event_generator():
        try:
            # 立即 yield 一个 status 事件，让前端知道连接已建立。
            # 不等任何处理完成，FastAPI 在此之前就会发送 HTTP headers，
            # 前端收到 event: status 后立刻切换状态，彻底消除"卡在连接中"的感觉。
            yield f"event: status\ndata: {json.dumps({'type': 'status', 'state': 'ready'}, ensure_ascii=False)}\n\n".encode()
            await asyncio.sleep(0)

            conv = orchestrator._get_or_create_conversation(payload.task_id, payload.conversation_id)
            conversation_history = conv.messages or []

            # __INIT__ on existing conversation → restore (already has history)
            has_user_messages = any(m and m.get("role") == "user" for m in conversation_history)
            if is_init_signal and has_user_messages:
                logger.info("Restoring existing conversation with %d messages", len(conversation_history))
                last_assistant = next(
                    (m for m in reversed(conversation_history) if m and m.get("role") == "assistant"),
                    None,
                )
                reply = last_assistant.get("content") if last_assistant else "对话已恢复，请继续。"
                last_meta = (last_assistant.get("metadata") or {}) if last_assistant else {}
                done_data = json.dumps({
                    "type": "done",
                    "conversation_id": conv.id,
                    "reply": reply,
                    "updated_config": conv.current_config,
                    "should_preview": False,
                    "suggested_options": last_meta.get("suggested_options") or [],
                    "convergence": {"converged": conv.confirmed or False, "missing": []},
                }, ensure_ascii=False)
                yield f"event: done\ndata: {done_data}\n\n".encode()
                return

            # ── 首轮初始化：调用 VLM 生成开场白 ──────────────────────────────
            if is_init_signal and initial_understanding:
                classes = initial_understanding.get("classes", []) or []
                logger.info("First init: calling VLM with initial_understanding (classes=%d)", len(classes))

                try:
                    # 调用 VLM 生成开场白（传入阶段一已录入的业务需求）
                    user_description = task_user_desc
                    logger.info("Calling agent_a.generate_opening with user_description='%s'...", user_description[:100])
                    opening_response = orchestrator.agent_a.generate_opening(
                        initial_understanding=initial_understanding,
                        user_description=user_description,
                    )
                    logger.info("Agent A generate_opening succeeded, reply_len=%d", len(opening_response.reply))
                except Exception as e:
                    logger.error("generate_opening failed: %s", e, exc_info=True)
                    raise

                reply_text = opening_response.reply
                # 流式发送 reply（按换行分段）
                for line in reply_text.split("\n"):
                    if line:
                        data = json.dumps({"type": "text", "content": line}, ensure_ascii=False)
                        yield f"event: text\ndata: {data}\n\n".encode()
                    else:
                        yield f"event: text\ndata: {json.dumps({'type': 'text', 'content': ''}, ensure_ascii=False)}\n\n".encode()
                    await asyncio.sleep(0.02)

                # 生成初始配置并持久化（同时保留首轮结构化规则提示）
                updated_config = orchestrator._fallback_config_from_vlm(initial_understanding)
                if opening_response.intent_update:
                    hints = dict(updated_config.get("algorithm_hints") or {})
                    for k in ("events", "regions", "structured_rules", "extra_capabilities", "constraints"):
                        if opening_response.intent_update.get(k):
                            hints[k] = opening_response.intent_update[k]
                    if hints:
                        updated_config["algorithm_hints"] = hints
                conv.current_config = updated_config
                conv.algorithm_hints = updated_config.get("algorithm_hints")
                conv.messages = [{
                    "role": "assistant",
                    "content": reply_text,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metadata": {
                        "should_regenerate": opening_response.should_regenerate,
                        "should_preview": opening_response.should_preview,
                        "converged": opening_response.converged,
                        "suggested_options": opening_response.suggested_options,
                    },
                }]
                conv.confirmed = False
                conv.updated_at = datetime.now(timezone.utc)
                if db:
                    db.add(conv)
                    db.commit()
                    db.refresh(conv)

                done_data = json.dumps({
                    "type": "done",
                    "conversation_id": conv.id,
                    "reply": reply_text,
                    "updated_config": updated_config,
                    "should_preview": opening_response.should_preview,
                    "suggested_options": opening_response.suggested_options,
                    "convergence": {
                        "converged": opening_response.converged,
                        "missing": opening_response.missing or [],
                    },
                }, ensure_ascii=False)
                yield f"event: done\ndata: {done_data}\n\n".encode()
                return

            # ── __INIT__ 但没有 VLM 结果：使用 user_description 作为开场白 ──────
            if is_init_signal and not initial_understanding:
                logger.info("First init without VLM result: using user_description as opening")
                user_description = task_user_desc or "请帮我分析需求"
                
                try:
                    opening_response = orchestrator.agent_a.generate_opening(
                        initial_understanding=None,
                        user_description=user_description,
                    )
                except Exception as e:
                    logger.error("generate_opening without initial_understanding failed: %s", e, exc_info=True)
                    raise

                reply_text = opening_response.reply
                for line in reply_text.split("\n"):
                    if line:
                        data = json.dumps({"type": "text", "content": line}, ensure_ascii=False)
                        yield f"event: text\ndata: {data}\n\n".encode()
                    else:
                        yield f"event: text\ndata: {json.dumps({'type': 'text', 'content': ''}, ensure_ascii=False)}\n\n".encode()
                    await asyncio.sleep(0.02)

                # 若首轮已拆解出目标/规则，直接用 Agent B 或兜底生成初步检测配置，避免右侧面板一直空白
                updated_config = None
                if opening_response.intent_update and opening_response.intent_update.get("targets"):
                    updated_config = await asyncio.to_thread(
                        orchestrator.generate_or_fallback_config,
                        conv,
                        opening_response.intent_update,
                        user_description,
                        reply_text,
                        task_user_desc,
                        None,
                    )
                if not updated_config:
                    hints = {}
                    if opening_response.intent_update:
                        for k in ("events", "regions", "structured_rules", "extra_capabilities", "constraints"):
                            if opening_response.intent_update.get(k):
                                hints[k] = opening_response.intent_update[k]
                    updated_config = {"classes": [], "vocab": {}, "algorithm_hints": hints}
                    conv.current_config = updated_config
                    conv.algorithm_hints = hints or None
                conv.messages = [{
                    "role": "assistant",
                    "content": reply_text,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metadata": {
                        "should_regenerate": opening_response.should_regenerate,
                        "should_preview": opening_response.should_preview,
                        "converged": opening_response.converged,
                        "suggested_options": opening_response.suggested_options,
                    },
                }]
                conv.confirmed = False
                conv.updated_at = datetime.now(timezone.utc)
                if db:
                    db.add(conv)
                    db.commit()
                    db.refresh(conv)

                done_data = json.dumps({
                    "type": "done",
                    "conversation_id": conv.id,
                    "reply": reply_text,
                    "updated_config": updated_config,
                    "should_preview": opening_response.should_preview,
                    "suggested_options": opening_response.suggested_options,
                    "convergence": {
                        "converged": opening_response.converged,
                        "missing": opening_response.missing or [],
                    },
                }, ensure_ascii=False)
                yield f"event: done\ndata: {done_data}\n\n".encode()
                return

            # ── 后续轮次：流式调用 Agent A ────────────────────────────────────

            config_summary = orchestrator._summarize_config(conv.current_config) if conv.current_config else None

            # 用 async generator 逐块驱动同步生成器，
            # 使用 anext() 正确处理 StopIteration，并捕获所有异常
            _STREAM_END = object()

            async def async_stream_iter():
                stream_gen = orchestrator.agent_a.stream_chat(
                    user_message=effective_message,
                    conversation_history=conversation_history,
                    initial_understanding=initial_understanding,
                    current_config_summary=config_summary,
                    preview_stats=payload.preview_stats,
                    is_first_message=False,
                )
                while True:
                    try:
                        # 传 sentinel 避免 Python 3.12+ 中 StopIteration 无法通过 asyncio.to_thread Future 传播的 TypeError
                        item = await asyncio.to_thread(next, stream_gen, _STREAM_END)
                        if item is _STREAM_END:
                            break
                        yield item
                    except (OSError, IOError, httpx.HTTPError, httpx.StreamError) as exc:
                        # 网络中断、连接重置等流式错误，不视为致命错误
                        logger.warning("Stream interrupted: %s", exc)
                        yield {"type": "stream_error", "error": str(exc)}
                        break
                    except Exception as exc:
                        # 其他未知异常也捕获，避免 `StopIteration` 泄漏到上层
                        logger.warning("Stream unexpected error: %s", exc)
                        yield {"type": "stream_error", "error": str(exc)}
                        break

            response_obj = None
            stream_error = None
            async for item in async_stream_iter():
                if item is None:
                    logger.warning("async_stream_iter yielded None item, skipping")
                    continue
                if isinstance(item, dict):
                    if item.get("type") == "stream_error":
                        stream_error = item.get("error")
                        break
                    response_obj = item.get("response")
                    if response_obj is None:
                        logger.warning("async_stream_iter yielded dict without response: %s", item)
                else:
                    data = json.dumps({"type": "text", "content": item}, ensure_ascii=False)
                    yield f"event: text\ndata: {data}\n\n".encode()

            # 流式错误处理：发送部分内容 + 错误提示
            if stream_error:
                logger.warning("Stream error occurred, sending partial response with error: %s", stream_error)
                # 如果已经有一些内容，先发送
                if response_obj is None:
                    # 没有收集到任何响应，发送友好错误
                    error_reply = "抱歉，网络连接不稳定，回复可能不完整。请重试一次。"
                    error_data = json.dumps({"type": "text", "content": error_reply}, ensure_ascii=False)
                    yield f"event: text\ndata: {error_data}\n\n".encode()
                    assistant_content = error_reply
                else:
                    assistant_content = response_obj.reply

                # 持久化对话（用户消息必须保存）
                messages = list(conversation_history)
                if effective_message and not is_init_signal:
                    messages.append({
                        "role": "user",
                        "content": effective_message,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                messages.append({
                    "role": "assistant",
                    "content": assistant_content,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metadata": {
                        "should_regenerate": False,
                        "should_preview": False,
                        "converged": False,
                        "config_updated": False,
                    },
                })
                conv.messages = messages
                conv.confirmed = False
                conv.updated_at = datetime.now(timezone.utc)
                if db:
                    db.add(conv)
                    db.commit()
                    db.refresh(conv)

                # 发送 done 事件
                done_data = json.dumps({
                    "type": "done",
                    "conversation_id": conv.id,
                    "reply": assistant_content,
                    "updated_config": None,
                    "should_preview": False,
                    "convergence": {
                        "converged": False,
                        "missing": ["网络不稳定，请重试"],
                    },
                }, ensure_ascii=False)
                yield f"event: done\ndata: {done_data}\n\n".encode()
                return

            if response_obj is None:
                raise RuntimeError("Agent A returned no response")

            # 判断收敛：用户明确确认生成、或 AI 已宣称锁定配置、或 Agent A 显式返回 converged=True
            force_converged = (
                is_user_confirming_generation(effective_message)
                or is_assistant_locking_plan(response_obj.reply)
            )
            final_converged = force_converged or bool(response_obj.converged)

            # 生成/更新配置：
            # 1) Agent A 请求重新生成且提供了 intent_update；或
            # 2) 已收敛（用户说"按这个配置生成方案即可"等），即使 Agent A 漏填 should_regenerate / intent_update 也必须强制生成！
            updated_config = None
            should_generate = bool(
                (response_obj.should_regenerate and response_obj.intent_update)
                or (final_converged and not has_valid_classes(conv.current_config))
                or force_converged
            )
            if should_generate:
                updated_config = await asyncio.to_thread(
                    orchestrator.generate_or_fallback_config,
                    conv,
                    response_obj.intent_update,
                    effective_message,
                    response_obj.reply,
                    task_user_desc,
                    initial_understanding,
                )
            elif final_converged and has_valid_classes(conv.current_config):
                updated_config = conv.current_config

            # 持久化对话
            assistant_content = response_obj.reply
            messages = list(conv.messages or [])
            if effective_message and not is_init_signal:
                messages.append({
                    "role": "user",
                    "content": effective_message,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            messages.append({
                "role": "assistant",
                "content": assistant_content,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "metadata": {
                    "should_regenerate": response_obj.should_regenerate or should_generate,
                    "should_preview": response_obj.should_preview,
                    "converged": final_converged,
                    "config_updated": updated_config is not None,
                    "suggested_options": [] if final_converged else response_obj.suggested_options,
                },
            })
            conv.messages = messages
            conv.confirmed = False
            conv.updated_at = datetime.now(timezone.utc)
            if db:
                db.add(conv)
                db.commit()
                db.refresh(conv)

            done_data = json.dumps({
                "type": "done",
                "conversation_id": conv.id,
                "reply": assistant_content,
                "updated_config": updated_config,
                "should_preview": response_obj.should_preview,
                "suggested_options": [] if final_converged else response_obj.suggested_options,
                "convergence": {
                    "converged": final_converged,
                    "missing": [] if final_converged else (response_obj.missing or []),
                },
            }, ensure_ascii=False)
            yield f"event: done\ndata: {done_data}\n\n".encode()

        except Exception as exc:
            logger.error("negotiate_chat_stream error: %s", exc)
            error_data = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {error_data}\n\n".encode()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def negotiate_reset(
    task_id: str,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    删除该任务的所有未确认对话，允许重新开始。
    """
    from models.db import NegotiationConversation

    task = get_task_for_user(db, task_id, current_user)
    deleted = (
        db.query(NegotiationConversation)
        .filter_by(task_id=task_id, confirmed=False)
        .delete()
    )
    db.commit()
    logger.info("Reset negotiation for task %s: deleted %d conversations", task_id, deleted)
    return {"code": 0, "msg": "ok", "data": {"deleted": deleted}}


class GenerateConfigRequest(BaseModel):
    task_id: str
    conversation_id: str


@router.post("/generate-config")
async def negotiate_generate_config(
    payload: GenerateConfigRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    后台生成配置，实时返回进度。
    用于"跳过追问"后显示 LLM 推理进度。
    """
    import asyncio
    import json

    async def event_generator():
        task = get_task_for_user(db, payload.task_id, current_user)
        settings = get_settings(db, current_user["user_id"])
        vlm_adapter = _build_vlm_adapter(settings)
        orchestrator = _build_orchestrator(settings, vlm_adapter, db)

        try:
            # 步骤1：获取对话上下文
            yield f"event: progress\ndata: {json.dumps({'step': 1, 'message': '正在准备对话上下文...'})}\n\n".encode()
            await asyncio.sleep(0.1)

            conv = orchestrator._get_conversation(payload.task_id, payload.conversation_id)
            if not conv:
                raise ValueError(f"对话不存在: {payload.conversation_id}")

            initial_understanding = None
            if task.vlm_result:
                initial_understanding = (
                    task.vlm_result if isinstance(task.vlm_result, dict)
                    else {"classes": task.vlm_result}
                )

            # 步骤2：调用 Agent A 生成意图
            yield f"event: progress\ndata: {json.dumps({'step': 2, 'message': '正在分析用户需求...'})}\n\n".encode()
            user_description = _resolve_task_user_description(task, None, db)
            config_summary = orchestrator._summarize_config(conv.current_config) if conv.current_config else None

            # 调用 Agent A
            agent_a_response = orchestrator.agent_a.chat(
                user_message="请根据对话历史生成最终配置，用户已确认需求。",
                conversation_history=conv.messages or [],
                initial_understanding=initial_understanding,
                current_config_summary=config_summary,
                preview_stats=None,
                sample_images_base64=None,
                is_first_message=False,
            )
            await asyncio.sleep(0.1)

            # 步骤3：调用 Agent B 生成配置（即使 Agent A 未填 intent_update 也自动合成上下文兜底）
            yield f"event: progress\ndata: {json.dumps({'step': 3, 'message': '正在调用 LLM 生成检测配置...'})}\n\n".encode()

            updated_config = await asyncio.to_thread(
                orchestrator.generate_or_fallback_config,
                conv,
                agent_a_response.intent_update,
                "请根据对话历史生成最终配置，用户已确认需求。",
                agent_a_response.reply,
                user_description,
                initial_understanding,
            )
            if updated_config:
                # 更新对话元数据，标记收敛
                messages = list(conv.messages or [])
                messages.append({
                    "role": "assistant",
                    "content": agent_a_response.reply,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "metadata": {
                        "should_regenerate": True,
                        "should_preview": False,
                        "converged": True,
                        "config_updated": True,
                    },
                })
                conv.messages = messages
                conv.updated_at = datetime.now(timezone.utc)
                db.add(conv)
                db.commit()

            yield f"event: progress\ndata: {json.dumps({'step': 4, 'message': '配置生成完成！'})}\n\n".encode()

            # 返回最终结果
            done_data = json.dumps({
                "type": "done",
                "conversation_id": conv.id,
                "updated_config": updated_config,
                "converged": True,
                "reply": agent_a_response.reply,
            }, ensure_ascii=False)
            yield f"event: done\ndata: {done_data}\n\n".encode()

        except Exception as exc:
            logger.error("generate_config error: %s", exc)
            error_data = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            yield f"event: error\ndata: {error_data}\n\n".encode()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/confirm")
def negotiate_confirm(
    payload: NegotiateConfirmRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    确认需求，标记对话完成。
    前端收到后写入 taskStore，然后 setStage('algorithm_plan')。
    """
    task = get_task_for_user(db, payload.task_id, current_user)

    settings = get_settings(db, current_user["user_id"])
    vlm_adapter = _build_vlm_adapter(settings)
    orchestrator = _build_orchestrator(settings, vlm_adapter, db)

    try:
        result = orchestrator.confirm(payload.task_id, payload.conversation_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    # 同步更新 task 的 vlm_result（用确认后的 classes 覆盖）
    finalized = result.get("finalized_config", {})
    if finalized and finalized.get("classes"):
        task.vlm_result = finalized["classes"]
        db.commit()

    return {"code": 0, "msg": "ok", "data": result}


@router.get("/conversation/{task_id}")
def get_conversation(
    task_id: str,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    获取任务的对话历史（用于页面恢复）。
    """
    task = get_task_for_user(db, task_id, current_user)

    settings = get_settings(db, current_user["user_id"])
    vlm_adapter = _build_vlm_adapter(settings)
    orchestrator = _build_orchestrator(settings, vlm_adapter, db)

    data = orchestrator.get_conversation(task_id)
    return {"code": 0, "msg": "ok", "data": data}


# ---------------------------------------------------------------------------
# Preview endpoint
# ---------------------------------------------------------------------------

class NegotiatePreviewRequest(BaseModel):
    task_id: str
    conversation_id: Optional[str] = None
    vocab: Optional[dict] = None
    detection_rules: Optional[dict] = None
    engine_preference: Optional[str] = None
    preview_mode: str = "vlm"  # "vlm"（需求协商：VLM 按规则语义预演）| "detector"（本地基础检测模型试检）
    max_images: int = 2


def _encode_image_for_vlm(img_path: Path, max_side: int = 1024, quality: int = 85) -> tuple[str, int, int]:
    """将样图统一转为 JPEG 并适度缩放，确保与 data:image/jpeg MIME 一致且降低 VLM 传输体积与超时风险。"""
    import base64
    import io
    from PIL import Image

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8"), w, h


def _resolve_vlm_class_name(
    raw_name: str,
    raw_label_zh: str,
    detection_classes: list[dict],
) -> str:
    """将 VLM 返回的英文/中文/别名类别规范映射到已配置的标准 class_name，避免计数错位显示「未检出」。"""
    name_clean = (raw_name or "").strip().lower()
    zh_clean = (raw_label_zh or "").strip().lower()

    for c in detection_classes or []:
        cname = str(c.get("class_name") or "").strip()
        if not cname:
            continue
        czh = str(c.get("display_name_zh") or "").strip().lower()
        cprompt = str(c.get("prompt") or "").strip().lower()
        aliases = [str(a).strip().lower() for a in (c.get("prompt_aliases") or []) if a]
        if name_clean and (name_clean == cname.lower() or name_clean == czh or name_clean == cprompt or name_clean in aliases):
            return cname
        if zh_clean and (zh_clean == czh or zh_clean == cname.lower()):
            return cname

    # 子串模糊匹配（例如 VLM 返回 tanker_truck / truck_tire，配置为 vehicle / tire）
    for c in detection_classes or []:
        cname = str(c.get("class_name") or "").strip()
        czh = str(c.get("display_name_zh") or "").strip().lower()
        if not cname:
            continue
        if name_clean and (cname.lower() in name_clean or name_clean in cname.lower()):
            return cname
        if zh_clean and czh and (czh in zh_clean or zh_clean in czh):
            return cname
        if name_clean and czh and (czh in name_clean or name_clean in czh):
            return cname

    return (raw_name or raw_label_zh or "target").strip()


def _draw_vlm_preview_boxes(
    img_path: Path,
    detections: list[dict],
    class_zh_map: dict[str, str],
    sent_size: Optional[tuple[int, int]] = None,
) -> tuple[str, int]:
    """用 Pillow 把 VLM 返回的定位框绘制到预览图上，返回 (JPEG base64, 成功绘制框数量)。"""
    import base64
    import io
    from PIL import Image, ImageDraw

    drawn_count = 0
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        w, h = orig_w, orig_h
        # 适度缩放控制返回体积与前端渲染速度
        max_side = 1280
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            w, h = rgb.size

        draw = ImageDraw.Draw(rgb)
        palette = [
            (217, 245, 91),   # 荧光绿
            (74, 120, 216),   # 钴蓝
            (245, 158, 11),   # 琥珀
            (16, 185, 129),   # 翠绿
            (229, 83, 61),    # 珊瑚红
        ]
        ref_w, ref_h = sent_size if sent_size and sent_size[0] > 0 and sent_size[1] > 0 else (orig_w, orig_h)
        for idx, det in enumerate(detections or []):
            box = det.get("bbox_xyxy_norm") or det.get("bbox") or det.get("bbox_2d")
            is_ymin_xmin = False
            if box is None and det.get("box_2d") is not None:
                box = det.get("box_2d")
                is_ymin_xmin = True
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            try:
                vals = [float(v) for v in box]
            except (TypeError, ValueError):
                continue
            if is_ymin_xmin:
                y1, x1, y2, x2 = vals
            else:
                x1, y1, x2, y2 = vals

            max_val = max(x1, y1, x2, y2)
            if max_val <= 1.05:
                pass  # 0~1 归一化坐标
            elif max_val <= 1000.5:
                # 兼容 0~1000 坐标系（Qwen-VL / Gemini / 豆包等常用）
                x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
            else:
                # 兼容像素坐标系
                denom_w = float(orig_w if max(x1, x2) > ref_w * 1.05 else ref_w)
                denom_h = float(orig_h if max(y1, y2) > ref_h * 1.05 else ref_h)
                x1, x2 = x1 / max(denom_w, 1.0), x2 / max(denom_w, 1.0)
                y1, y2 = y1 / max(denom_h, 1.0), y2 / max(denom_h, 1.0)

            px1 = max(0, min(w - 1, int(min(x1, x2) * w)))
            py1 = max(0, min(h - 1, int(min(y1, y2) * h)))
            px2 = max(0, min(w - 1, int(max(x1, x2) * w)))
            py2 = max(0, min(h - 1, int(max(y1, y2) * h)))
            if px2 - px1 < 4 or py2 - py1 < 4:
                continue
            color = palette[idx % len(palette)]
            draw.rectangle([px1, py1, px2, py2], outline=color, width=3)
            cname = str(det.get("class_name") or "")
            conf = float(det.get("confidence") or 0.9)
            tag = f"{cname or class_zh_map.get(cname, 'target')} {int(conf * 100)}%"
            ly = max(18, py1)
            draw.rectangle([px1, ly - 18, min(w - 1, px1 + len(tag) * 7 + 12), ly], fill=(23, 27, 32))
            draw.text((px1 + 5, ly - 15), tag, fill=color)
            drawn_count += 1

        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=86)
        return base64.b64encode(buf.getvalue()).decode("utf-8"), drawn_count


@router.post("/preview")
def negotiate_preview(
    payload: NegotiatePreviewRequest,
    current_user: dict = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """
    快速预览：用当前 vocab 配置对 2-3 张样张进行 YOLO-World 检测。
    返回检测结果（命中/误检统计 + 标注图 base64）。
    """
    import base64
    import random
    from pathlib import Path

    task = get_task_for_user(db, payload.task_id, current_user)

    # 获取当前配置
    settings = get_settings(db, current_user["user_id"])
    vlm_adapter = _build_vlm_adapter(settings)
    orchestrator = _build_orchestrator(settings, vlm_adapter, db)

    # 从对话或任务中获取检测类别/词表与业务规则
    vocab = payload.vocab
    rules = payload.detection_rules
    conv_classes = []
    conv_hints = None
    conv_data = orchestrator.get_conversation(payload.task_id)
    if conv_data and conv_data.get("current_config"):
        cur_cfg = conv_data["current_config"]
        if not vocab:
            vocab = cur_cfg.get("vocab")
        rules = rules or cur_cfg.get("detection_rules")
        conv_classes = cur_cfg.get("classes") or []
        conv_hints = cur_cfg.get("algorithm_hints")

    detection_classes = []
    if isinstance(vocab, dict) and vocab:
        class_lookup = {
            c.get("class_name"): c for c in conv_classes if isinstance(c, dict) and c.get("class_name")
        }
        for class_name, entry in vocab.items():
            if not isinstance(entry, dict):
                continue
            primary = entry.get("primary") or class_name
            aliases = (entry.get("aliases") or [])[:5]
            meta = class_lookup.get(class_name, {})
            detection_classes.append({
                "class_name": class_name,
                "display_name_zh": meta.get("display_name_zh") or class_name,
                "display_prompt_zh": meta.get("display_prompt_zh") or primary,
                "prompt": primary,
                "prompt_aliases": aliases,
            })
    elif conv_classes:
        for idx, cls in enumerate(conv_classes):
            if not isinstance(cls, dict):
                continue
            cname = cls.get("class_name") or f"class_{idx + 1}"
            primary = cls.get("prompt") or cls.get("display_name_zh") or cname
            aliases = (cls.get("prompt_aliases") or [])[:5]
            detection_classes.append({
                "class_name": cname,
                "display_name_zh": cls.get("display_name_zh") or cname,
                "display_prompt_zh": cls.get("display_prompt_zh") or primary,
                "prompt": primary,
                "prompt_aliases": aliases,
            })
    elif task.vlm_result:
        vlm_classes = task.vlm_result.get("classes", []) if isinstance(task.vlm_result, dict) else task.vlm_result
        for idx, cls in enumerate(vlm_classes or []):
            if not isinstance(cls, dict):
                continue
            cname = cls.get("class_name") or f"class_{idx + 1}"
            primary = cls.get("prompt") or cls.get("display_name_zh") or cname
            detection_classes.append({
                "class_name": cname,
                "display_name_zh": cls.get("display_name_zh") or cname,
                "display_prompt_zh": cls.get("display_prompt_zh") or primary,
                "prompt": primary,
                "prompt_aliases": (cls.get("prompt_aliases") or [])[:5],
            })

    if not detection_classes:
        raise HTTPException(status_code=400, detail="当前尚未生成检测目标配置，请先在左侧完成需求确认或点击“跳过追问”生成配置")

    # 收集样张路径（兼容 CV_AUTO_TRAINER_WORKSPACE_DIR 与视频拆帧目录）
    import os
    from services.path_utils import get_upload_root

    upload_root = get_upload_root()
    task_dir = upload_root / payload.task_id
    img_subdir = None
    images_dir = None
    for candidate in ("images", "video_frames"):
        d = task_dir / candidate
        if d.is_dir() and any(
            f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            for f in d.iterdir()
        ):
            img_subdir = candidate
            images_dir = d
            break

    if not images_dir or not img_subdir:
        raise HTTPException(status_code=400, detail="未找到已上传的待检图片或视频拆帧")

    image_files = [
        f for f in sorted(images_dir.iterdir())
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    ]
    max_imgs = max(1, min(int(payload.max_images or 2), 4))
    # 均匀抽样而非纯随机，优先覆盖不同场景图
    if len(image_files) <= max_imgs:
        sample_files = image_files
    else:
        step = max(1, len(image_files) // max_imgs)
        sample_files = [image_files[min(i * step, len(image_files) - 1)] for i in range(max_imgs)]

    # 置信度与 IoU 阈值
    conf_threshold = 0.20
    iou_threshold = 0.45
    if isinstance(rules, dict):
        if rules.get("conf_threshold"):
            conf_threshold = float(rules["conf_threshold"])
        if rules.get("iou_threshold"):
            iou_threshold = float(rules["iou_threshold"])

    requested_mode = (payload.preview_mode or "vlm").strip().lower()
    _vlm_base = (settings.vlm_base_url or "").lower()
    _is_local_vlm = (
        (settings.vlm_provider in ("local_vllm", "local_ollama") and bool(settings.vlm_base_url))
        or any(h in _vlm_base for h in ("127.0.0.1", "localhost", "host.docker.internal", ":11434"))
    )
    has_vlm_key = bool(settings.vlm_provider and (settings.vlm_api_key_encrypted or _is_local_vlm))

    # ── 模式 A：VLM 语义方案预演（需求协商阶段默认，用于核对目标+规则大方向） ──
    if requested_mode == "vlm" and has_vlm_key:
        task_user_desc = _resolve_task_user_description(task, None, db)
        class_zh_map = {c["class_name"]: c.get("display_name_zh") or c["class_name"] for c in detection_classes}
        per_class_counts: dict[str, int] = {c["class_name"]: 0 for c in detection_classes}
        results = []
        vlm_risks: list[str] = []

        total_drawn_boxes = 0
        for img_path in sample_files[:2]:
            try:
                vlm_img_b64, sent_w, sent_h = _encode_image_for_vlm(img_path, max_side=1024, quality=85)
            except Exception:
                with open(img_path, "rb") as f:
                    vlm_img_b64 = base64.b64encode(f.read()).decode("utf-8")
                sent_w, sent_h = 0, 0
            try:
                vlm_out = vlm_adapter.preview_plan_with_vlm(
                    image_base64=vlm_img_b64,
                    image_name=img_path.name,
                    classes=detection_classes,
                    algorithm_hints=conv_hints,
                    user_description=task_user_desc,
                )
            except Exception as exc:
                logger.warning("VLM plan preview failed on %s: %s", img_path.name, exc)
                results.append({
                    "image_name": img_path.name,
                    "image_base64": vlm_img_b64,
                    "detections": [],
                    "detection_count": 0,
                    "rule_verdict": "not_applicable",
                    "rule_verdict_label_zh": "VLM 预演调用失败",
                    "rule_analysis_zh": f"调用 VLM 审图失败：{exc}",
                    "note": str(exc),
                })
                continue

            vlm_dets = []
            for d in (vlm_out.get("detections") or []):
                if not isinstance(d, dict):
                    continue
                canonical_cname = _resolve_vlm_class_name(
                    str(d.get("class_name") or ""),
                    str(d.get("label_zh") or ""),
                    detection_classes,
                )
                if canonical_cname in per_class_counts:
                    per_class_counts[canonical_cname] += 1
                elif canonical_cname:
                    per_class_counts[canonical_cname] = per_class_counts.get(canonical_cname, 0) + 1
                vlm_dets.append({
                    "class_name": canonical_cname,
                    "label_zh": d.get("label_zh") or class_zh_map.get(canonical_cname, canonical_cname),
                    "confidence": float(d.get("confidence") or 0.9),
                    "accepted": True,
                    "bbox_xyxy_norm": d.get("bbox_xyxy_norm") or d.get("bbox") or d.get("bbox_2d") or d.get("box_2d"),
                    "reason_zh": d.get("reason_zh") or "",
                })

            try:
                annotated_b64, drawn_n = _draw_vlm_preview_boxes(
                    img_path,
                    vlm_dets,
                    class_zh_map,
                    sent_size=(sent_w, sent_h),
                )
                total_drawn_boxes += drawn_n
            except Exception:
                annotated_b64 = vlm_img_b64

            risk = str(vlm_out.get("scheme_risk_zh") or "").strip()
            if risk and risk not in vlm_risks:
                vlm_risks.append(risk)

            results.append({
                "image_name": img_path.name,
                "image_base64": annotated_b64,
                "detections": vlm_dets,
                "detection_count": len(vlm_dets),
                "scene_summary_zh": str(vlm_out.get("scene_summary_zh") or ""),
                "rule_verdict": str(vlm_out.get("rule_verdict") or "normal"),
                "rule_verdict_label_zh": str(vlm_out.get("rule_verdict_label_zh") or "方案预演完成"),
                "rule_analysis_zh": str(vlm_out.get("rule_analysis_zh") or ""),
                "scheme_risk_zh": risk,
            })

        if payload.conversation_id:
            orchestrator.increment_preview_count(payload.task_id, payload.conversation_id)

        missing_classes = [k for k, v in per_class_counts.items() if v == 0]
        suggestions = list(vlm_risks)
        if sum(r["detection_count"] for r in results) > 0 and total_drawn_boxes == 0:
            suggestions.append("当前 VLM 已完成语义审图与规则推演，但未返回有效坐标框（部分对话模型不擅长输出像素/归一化框）。如需画框效果更稳，建议换用 Qwen2.5-VL / Gemini 2.5 / GPT-4o，或点击右上角「本地模型试检」。")
        suggestions.append("VLM 方案预演仅用于核对「模型看什么 + 规则算什么」的大方向；进入下一阶段「能力草案」后，再用本地基础模型试打标决定走自动打标还是手标种子训练。")
        return {
            "code": 0,
            "msg": "ok",
            "data": {
                "preview_mode": "vlm",
                "results": results,
                "total_images": len(results),
                "total_detections": sum(r["detection_count"] for r in results),
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "engine_used": f"vlm:{settings.vlm_model or settings.vlm_provider}",
                "per_class_counts": per_class_counts,
                "missing_classes": missing_classes,
                "suggestions": suggestions,
                "note": None,
            },
        }

    # ── 模式 B：本地基础检测模型试检（Worker YOLO-World / Grounding DINO / LocateAnything） ──
    worker_url = os.getenv("CV_AUTO_TRAINER_WORKER_URL", "http://127.0.0.1:7860").rstrip("/")
    engine_pref = (payload.engine_preference or getattr(settings, "detection_engine", None) or "auto").strip()
    results = []
    worker_note = None if (requested_mode != "vlm" or has_vlm_key) else "未配置云端 VLM，已自动降级为本地基础检测模型试检"
    engine_used = engine_pref
    per_class_counts = {c["class_name"]: 0 for c in detection_classes}
    missing_classes: list[str] = []
    worker_suggestions: list[str] = []
    try:
        resp = httpx.post(
            f"{worker_url}/detection-preview",
            json={
                "image_dir": f"../backend/uploads/{payload.task_id}/{img_subdir}",
                "classes": detection_classes,
                "max_images": max_imgs,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "engine_preference": engine_pref,
                "show_rejected": False,
            },
            timeout=180.0,
            trust_env=False,
        )
        if resp.status_code == 200:
            wdata = resp.json()
            engine_used = wdata.get("engine_used") or engine_pref
            if isinstance(wdata.get("per_class_counts"), dict):
                per_class_counts = wdata["per_class_counts"]
            if isinstance(wdata.get("missing_classes"), list):
                missing_classes = wdata["missing_classes"]
            if isinstance(wdata.get("suggestions"), list):
                worker_suggestions = wdata["suggestions"]
            for item in wdata.get("results", []):
                dets = item.get("detections") or []
                acc_count = item.get("detection_count")
                if acc_count is None:
                    acc_count = sum(1 for d in dets if d.get("accepted", True))
                results.append({
                    "image_name": item.get("image_name", "image.jpg"),
                    "image_base64": item.get("image_base64", ""),
                    "detections": dets,
                    "detection_count": int(acc_count),
                    "low_conf_filtered_count": int(item.get("low_conf_filtered_count") or 0),
                })
        else:
            worker_note = f"Worker 预览接口返回 HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("Worker /detection-preview call failed (%s): %s", worker_url, exc)
        worker_note = f"暂未连接到 Worker 算力节点（{worker_url}），仅展示原始样图"

    if not results:
        for img_path in sample_files:
            with open(img_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            results.append({
                "image_name": img_path.name,
                "image_base64": img_b64,
                "detections": [],
                "detection_count": 0,
                "note": worker_note or "未检出目标，可适当降低置信度阈值或在左侧补充目标外观描述",
            })

    if not missing_classes and per_class_counts:
        missing_classes = [k for k, v in per_class_counts.items() if v == 0]

    # 更新预览计数
    if payload.conversation_id:
        orchestrator.increment_preview_count(payload.task_id, payload.conversation_id)

    total_detections = sum(r["detection_count"] for r in results)
    return {
        "code": 0,
        "msg": "ok",
        "data": {
            "preview_mode": "detector",
            "results": results,
            "total_images": len(results),
            "total_detections": total_detections,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "engine_used": engine_used,
            "per_class_counts": per_class_counts,
            "missing_classes": missing_classes,
            "suggestions": worker_suggestions,
            "note": worker_note,
        },
    }
