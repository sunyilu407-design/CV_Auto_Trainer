"""统一 VLM（云端 API 或本地 vLLM/Ollama）自动打标与五维度 VQA 质检引擎。

设计目标：
- 与阶段 1/2 需求录入共用**同一套用户 VLM 配置**（从后端受保护的内部接口读取解密后的配置）；
- 服务器未定型时直接用云端 Qwen2.5-VL / Gemini / GPT-4o 跑高精度中文打标与质检；
- 后续部署好 24G GPU 服务器后，只需在系统设置里将 VLM 切为本地 vLLM / Ollama（如 `http://127.0.0.1:8001/v1` + `Qwen2.5-VL-7B`），
  本引擎零代码改动即可无缝切到本地内网免费推理。
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Callable, Optional

import httpx
from PIL import Image, ImageDraw

from pipeline.gpu_manager import check_cancel_and_yield
from utils.image_files import list_image_files

logger = logging.getLogger(__name__)

_BACKEND_BASE_URL = os.getenv("CV_AUTO_TRAINER_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
_WORKER_CALLBACK_SECRET = os.getenv("CV_AUTO_TRAINER_WORKER_CALLBACK_SECRET", "worker-secret-change-me")

LOCAL_VLM_PROVIDERS = {"local_vllm", "local_ollama"}


def fetch_unified_vlm_config(task_id: Optional[str] = None, override_config: Optional[dict] = None) -> dict:
    """获取统一 VLM 配置（优先 override_config，其次从后端内部接口按 task_id 拉取用户最新设置）。"""
    if isinstance(override_config, dict) and override_config.get("base_url"):
        return override_config

    params = {"task_id": task_id} if task_id else {}
    resp = httpx.get(
        f"{_BACKEND_BASE_URL}/api/settings/internal/vlm-config",
        params=params,
        headers={"X-Worker-Secret": _WORKER_CALLBACK_SECRET},
        timeout=15.0,
        trust_env=False,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"无法从后端获取统一 VLM 配置（HTTP {resp.status_code}）：{resp.text[:200]}")
    body = resp.json()
    cfg = body.get("data") or {}
    if not cfg.get("configured"):
        raise RuntimeError("尚未在「系统设置 → VLM」中配置统一视觉模型（云端 API 或本地 vLLM/Ollama）")
    return cfg


def _encode_pil_jpeg(img: Image.Image, max_side: int = 1024, quality: int = 85) -> tuple[str, int, int]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        w, h = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8"), w, h


def _call_unified_vlm(
    cfg: dict,
    system_prompt: str,
    user_text: str,
    image_b64: str,
    max_tokens: int = 4096,
    temperature: float = 0.1,
) -> str:
    """兼容 OpenAI（含云端/本地 vLLM/Ollama）、Anthropic 与 Gemini 三种协议。"""
    api_format = (cfg.get("api_format") or "openai").strip().lower()
    base_url = (cfg.get("base_url") or "").rstrip("/")
    api_key = (cfg.get("api_key") or "").strip()
    model = (cfg.get("model") or "").strip()

    if not base_url:
        raise RuntimeError("统一 VLM 的 Base URL 为空，请先在「系统设置 → VLM」中配置")

    if api_format == "gemini":
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{
                "parts": [
                    {"text": user_text},
                    {"inlineData": {"mimeType": "image/jpeg", "data": image_b64}},
                ]
            }],
            "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature},
        }
        resp = httpx.post(
            f"{base_url}/models/{model}:generateContent",
            params={"key": api_key},
            json=payload,
            timeout=90.0,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    if api_format == "anthropic":
        payload = {
            "model": model,
            "system": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image_b64}},
                ],
            }],
        }
        resp = httpx.post(
            f"{base_url}/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=90.0,
        )
        resp.raise_for_status()
        return resp.json()["content"][0]["text"]

    # Default: OpenAI compatible (Cloud OpenAI/Qwen/Kimi/DeepSeek/Relay + Local vLLM/Ollama/LMStudio)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif (cfg.get("provider") or "") in LOCAL_VLM_PROVIDERS:
        headers["Authorization"] = "Bearer EMPTY"

    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            },
        ],
    }
    resp = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=90.0)
    if resp.status_code in (400, 422):
        payload.pop("response_format", None)
        resp = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=90.0)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"].get("content") or ""


def _parse_json_lenient(raw: str) -> Optional[dict]:
    """容错解析 VLM 返回的 JSON（去 <think>、去围栏、去尾逗号、尝试闭合截断 JSON）。"""
    s = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    start = s.find("{")
    if start == -1:
        return None
    s = s[start:]
    end = s.rfind("}")
    if end > 0:
        cand = re.sub(r",(\s*[}\]])", r"\1", s[: end + 1])
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # 抢救数组里每一个完整 JSON 对象
    items = []
    for key in ("detections", "scores", "boxes"):
        pos = s.find(f'"{key}"')
        if pos == -1:
            continue
        arr_s = s.find("[", pos)
        if arr_s == -1:
            continue
        depth, in_str, esc, obj_s = 0, False, False, -1
        for i in range(arr_s + 1, len(s)):
            ch = s[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    obj_s = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and obj_s != -1:
                    snip = re.sub(r",(\s*[}\]])", r"\1", s[obj_s : i + 1])
                    try:
                        it = json.loads(snip)
                        if isinstance(it, dict):
                            items.append(it)
                    except json.JSONDecodeError:
                        pass
                    obj_s = -1
            elif ch == "]" and depth == 0:
                break
        if items:
            return {key: items}
    return None


def _resolve_class_idx(raw_name: str, raw_zh: str, classes: list[dict]) -> Optional[int]:
    n = (raw_name or "").strip().lower()
    z = (raw_zh or "").strip().lower()
    for i, c in enumerate(classes):
        cn = str(c.get("class_name") or "").strip().lower()
        cz = str(c.get("display_name_zh") or "").strip().lower()
        pr = str(c.get("prompt") or "").strip().lower()
        aliases = [str(a).strip().lower() for a in (c.get("prompt_aliases") or []) if a]
        if n and (n == cn or n == cz or n == pr or n in aliases):
            return i
        if z and (z == cz or z == cn):
            return i
    for i, c in enumerate(classes):
        cn = str(c.get("class_name") or "").strip().lower()
        cz = str(c.get("display_name_zh") or "").strip().lower()
        if n and cn and (cn in n or n in cn):
            return i
        if z and cz and (cz in z or z in cz):
            return i
        if n and cz and (cz in n or n in cz):
            return i
    return None


def _box_to_xywhn(det: dict, sent_w: int, sent_h: int, orig_w: int, orig_h: int) -> Optional[list[float]]:
    box = det.get("bbox_xyxy_norm") or det.get("bbox") or det.get("bbox_2d")
    is_ymin_xmin = False
    if box is None and det.get("box_2d") is not None:
        box = det.get("box_2d")
        is_ymin_xmin = True
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if is_ymin_xmin:
        y1, x1, y2, x2 = vals
    else:
        x1, y1, x2, y2 = vals

    max_v = max(x1, y1, x2, y2)
    if max_v <= 1.05:
        pass
    elif max_v <= 1000.5:
        x1, y1, x2, y2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    else:
        dw = float(orig_w if max(x1, x2) > sent_w * 1.05 else sent_w)
        dh = float(orig_h if max(y1, y2) > sent_h * 1.05 else sent_h)
        x1, x2 = x1 / max(dw, 1.0), x2 / max(dw, 1.0)
        y1, y2 = y1 / max(dh, 1.0), y2 / max(dh, 1.0)

    x1, x2 = max(0.0, min(1.0, min(x1, x2))), max(0.0, min(1.0, max(x1, x2)))
    y1, y2 = max(0.0, min(1.0, min(y1, y2))), max(0.0, min(1.0, max(y1, y2)))
    bw, bh = x2 - x1, y2 - y1
    if bw < 0.005 or bh < 0.005:
        return None
    return [round((x1 + x2) / 2.0, 5), round((y1 + y2) / 2.0, 5), round(bw, 5), round(bh, 5)]


def run_vlm_api_detection(
    image_dir: str,
    classes: list[dict],
    output_raw_dir: str,
    task_id: Optional[str] = None,
    conf_threshold: float = 0.25,
    progress_callback: Optional[Callable] = None,
    vlm_config: Optional[dict] = None,
) -> dict:
    """使用统一 VLM（云端或本地 vLLM/Ollama）执行中文+英文语义定位自动打标。"""
    cfg = fetch_unified_vlm_config(task_id=task_id, override_config=vlm_config)
    image_paths = list_image_files(image_dir)
    if not image_paths:
        raise ValueError(f"图片目录为空: {image_dir}")

    target_lines = []
    for c in classes:
        cn = c.get("class_name") or ""
        zh = c.get("display_name_zh") or cn
        desc = c.get("display_prompt_zh") or c.get("prompt") or ""
        target_lines.append(f'- "{cn}"（{zh}）：{desc}')

    system_prompt = (
        "你是高精度工业视觉目标定位引擎。请忠实检测图片中真实存在的指定目标，并输出精确边界框。\n"
        "要求：\n"
        "1. 仅标注画面中真实存在的目标，宁缺毋滥，严禁凭空猜测。\n"
        "2. `class_name` 必须严格使用下方清单里的英文 class_name。\n"
        "3. `bbox_xyxy_norm` 为归一化坐标 `[x1, y1, x2, y2]`（0.00~1.00，左上到右下），紧贴目标边缘。\n"
        "4. 严格只输出合法 JSON 对象，不要输出额外说明：\n"
        '{"detections":[{"class_name":"...","label_zh":"...","bbox_xyxy_norm":[0.12,0.20,0.45,0.68],"confidence":0.92}]}'
    )
    user_text = (
        "待检测目标清单：\n"
        + "\n".join(target_lines)
        + "\n请定位图中所有匹配目标并返回严格 JSON。"
    )

    results_map: dict[str, list[dict]] = {}
    if progress_callback:
        progress_callback(0, len(image_paths), "detection")

    for i, img_path in enumerate(image_paths):
        check_cancel_and_yield()
        try:
            with Image.open(img_path) as im:
                orig_w, orig_h = im.size
                img_b64, sent_w, sent_h = _encode_pil_jpeg(im, max_side=1024, quality=85)
        except Exception as exc:
            logger.warning("[VLM-API Detect] cannot open %s: %s", img_path, exc)
            results_map[str(img_path)] = []
            continue

        boxes: list[dict] = []
        try:
            raw = _call_unified_vlm(cfg, system_prompt, user_text, img_b64, max_tokens=4096, temperature=0.1)
            parsed = _parse_json_lenient(raw) or {}
            for det in (parsed.get("detections") or []):
                if not isinstance(det, dict):
                    continue
                cls_idx = _resolve_class_idx(str(det.get("class_name") or ""), str(det.get("label_zh") or ""), classes)
                if cls_idx is None:
                    continue
                conf = float(det.get("confidence") or 0.85)
                if conf < conf_threshold:
                    continue
                xywhn = _box_to_xywhn(det, sent_w, sent_h, orig_w, orig_h)
                if not xywhn:
                    continue
                boxes.append({
                    "class_idx": cls_idx,
                    "class_name": classes[cls_idx]["class_name"],
                    "prompt": classes[cls_idx].get("prompt", ""),
                    "bbox_xywhn": xywhn,
                    "conf": conf,
                    "_engine": "vlm_api",
                })
        except Exception as exc:
            logger.warning("[VLM-API Detect] failed on %s: %s", img_path.name, exc)

        results_map[str(img_path)] = boxes
        if progress_callback:
            progress_callback(i + 1, len(image_paths), "detection")

    os.makedirs(output_raw_dir, exist_ok=True)
    with open(f"{output_raw_dir}/raw_boxes.json", "w", encoding="utf-8") as f:
        json.dump(results_map, f, ensure_ascii=False)
    return results_map


def run_vlm_api_quality_check(
    raw_boxes_path: str,
    task_id: Optional[str] = None,
    min_confidence: float = 0.5,
    progress_callback: Optional[Callable] = None,
    dim_thresholds: Optional[dict] = None,
    vlm_config: Optional[dict] = None,
) -> tuple[dict, dict]:
    """
    使用统一 VLM（云端或本地 vLLM/Ollama）执行五维度中文 VQA 质检。
    优化：将单张图的所有候选框一次性编号绘制在图上（#1, #2, ...），每张图仅需 1 次 VLM 调用，速度快、成本低。
    """
    cfg = fetch_unified_vlm_config(task_id=task_id, override_config=vlm_config)

    with open(raw_boxes_path, encoding="utf-8") as f:
        raw_boxes_map: dict[str, list[dict]] = json.load(f)

    thresholds = {
        "category_match": 0.6,
        "completeness": 0.4,
        "clarity": 0.4,
        "boundary_tightness": 0.45,
        "non_occlusion": 0.35,
    }
    if isinstance(dim_thresholds, dict):
        for k, v in dim_thresholds.items():
            if k in thresholds and v is not None:
                thresholds[k] = float(v)

    total_images = max(1, len(raw_boxes_map))
    stats = {
        "total_boxes": sum(len(v) for v in raw_boxes_map.values()),
        "passed_boxes": 0,
        "rejected_boxes": 0,
        "rejected_too_small": 0,
        "reject_reasons": {
            "category_mismatch": 0,
            "box_too_loose": 0,
            "object_cut_off": 0,
            "too_blurry": 0,
            "occluded": 0,
            "low_overall": 0,
        },
        "thresholds": thresholds,
        "min_confidence": min_confidence,
        "engine": f"vlm_api:{cfg.get('model') or cfg.get('provider')}",
    }

    system_prompt = (
        "你是视觉算法数据集标注质检专家。图片上已经用彩色方框标出了若干候选框（编号 #1, #2, ...）。\n"
        "请逐个检查每个编号框，判断它是否准确框中了标注的类别，并给出 0.0~1.0 的五维度评分：\n"
        "- category_match: 框内物体是否真的是该类别（最关键，误框给 <=0.2）\n"
        "- completeness: 目标是否基本完整未被严重截断\n"
        "- clarity: 目标是否清晰可辨\n"
        "- boundary_tightness: 框边缘是否贴合目标（过大过松给 <=0.3）\n"
        "- non_occlusion: 目标是否未被严重遮挡\n"
        "严格只输出 JSON：\n"
        '{"scores":[{"id":1,"category_match":0.95,"completeness":0.9,"clarity":0.9,"boundary_tightness":0.85,"non_occlusion":0.9,"passed":true,"reason":"pass"}]}'
    )

    passed_map: dict[str, list[dict]] = {}
    if progress_callback:
        progress_callback(0, total_images, "quality_check")

    for img_idx, (img_path, boxes) in enumerate(raw_boxes_map.items()):
        check_cancel_and_yield()
        if not boxes:
            passed_map[img_path] = []
            if progress_callback:
                progress_callback(img_idx + 1, total_images, "quality_check")
            continue

        try:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                if max(w, h) > 1024:
                    scale = 1024 / max(w, h)
                    rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
                    w, h = rgb.size
                draw = ImageDraw.Draw(rgb)
                desc_lines = []
                for bi, b in enumerate(boxes, start=1):
                    cx, cy, bw, bh = b["bbox_xywhn"]
                    x1 = max(0, int((cx - bw / 2) * w))
                    y1 = max(0, int((cy - bh / 2) * h))
                    x2 = min(w - 1, int((cx + bw / 2) * w))
                    y2 = min(h - 1, int((cy + bh / 2) * h))
                    draw.rectangle([x1, y1, x2, y2], outline=(0, 230, 118), width=3)
                    tag = f"#{bi} {b.get('class_name', 'obj')}"
                    ly = max(16, y1)
                    draw.rectangle([x1, ly - 16, min(w - 1, x1 + len(tag) * 7 + 8), ly], fill=(20, 24, 30))
                    draw.text((x1 + 4, ly - 14), tag, fill=(0, 230, 118))
                    desc_lines.append(f"#{bi}: class={b.get('class_name')} (prompt={b.get('prompt') or b.get('class_name')})")

                buf = io.BytesIO()
                rgb.save(buf, format="JPEG", quality=85)
                img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            user_text = "请质检以下候选框：\n" + "\n".join(desc_lines)
            raw = _call_unified_vlm(cfg, system_prompt, user_text, img_b64, max_tokens=2048, temperature=0.1)
            parsed = _parse_json_lenient(raw) or {}
            score_by_id = {
                int(s.get("id")): s
                for s in (parsed.get("scores") or [])
                if isinstance(s, dict) and s.get("id") is not None
            }
        except Exception as exc:
            logger.warning("[VLM-API QC] failed on %s (%s), keeping boxes conservatively", img_path, exc)
            score_by_id = {}

        kept: list[dict] = []
        for bi, b in enumerate(boxes, start=1):
            sc = score_by_id.get(bi)
            if sc is None:
                # 某框未在返回中找到时保守放行并打默认分
                b["qa_score"] = max(min_confidence, 0.7)
                b["qa_reject_reason"] = "pass"
                kept.append(b)
                stats["passed_boxes"] += 1
                continue

            dims = {
                "category_match": float(sc.get("category_match", 0.8)),
                "completeness": float(sc.get("completeness", 0.8)),
                "clarity": float(sc.get("clarity", 0.8)),
                "boundary_tightness": float(sc.get("boundary_tightness", 0.8)),
                "non_occlusion": float(sc.get("non_occlusion", 0.8)),
            }
            overall = (
                dims["category_match"] * 0.40
                + dims["boundary_tightness"] * 0.20
                + dims["completeness"] * 0.15
                + dims["clarity"] * 0.15
                + dims["non_occlusion"] * 0.10
            )
            reject_reason = None
            if dims["category_match"] < thresholds["category_match"]:
                reject_reason = "category_mismatch"
            elif dims["boundary_tightness"] < thresholds["boundary_tightness"]:
                reject_reason = "box_too_loose"
            elif dims["completeness"] < thresholds["completeness"]:
                reject_reason = "object_cut_off"
            elif dims["clarity"] < thresholds["clarity"]:
                reject_reason = "too_blurry"
            elif dims["non_occlusion"] < thresholds["non_occlusion"]:
                reject_reason = "occluded"
            elif overall < min_confidence or sc.get("passed") is False:
                reject_reason = "low_overall"

            b["qa_score"] = round(overall, 4)
            b["qa_dimensions"] = dims
            b["qa_reject_reason"] = "pass" if reject_reason is None else reject_reason

            if reject_reason is None:
                kept.append(b)
                stats["passed_boxes"] += 1
            else:
                stats["rejected_boxes"] += 1
                stats["reject_reasons"][reject_reason] = stats["reject_reasons"].get(reject_reason, 0) + 1

        passed_map[img_path] = kept
        if progress_callback:
            progress_callback(img_idx + 1, total_images, "quality_check")

    return passed_map, stats
