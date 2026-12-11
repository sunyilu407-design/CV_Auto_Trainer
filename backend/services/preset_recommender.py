"""
小白一键最佳配置推荐引擎（Smart System Preset Recommender）。

综合四个维度自动生成面向业务人员/视觉小白的最佳全链路配置：
1. 目标部署设备（边缘低配 / 边缘高配 / 普通 CPU / 带显卡 PC / Apple Silicon / 云端 / 自动）
2. 业务场景与需求特征（小目标/油库工业件、像素分割轮廓、常规目标）
3. 当前机器真实算力（CPU / MPS / 6-8G / 12-16G / 24G+ GPU、CUDA 错配检测）
4. 数据集规模与预标注状态（图片数、是否已导入 YOLO/COCO/VOC 标注）

所有推荐字段均可被专家用户随时自定义覆盖。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


_SEG_KEYWORDS = ("分割", "轮廓", "掩码", "面积", "油污", "泄漏", "积液", "液位", "裂纹", "划痕", "mask", "segment")
_SMALL_FINE_KEYWORDS = (
    "三角木", "轮挡", "止轮器", "安全帽", "工帽", "反光衣", "加油枪", "鹤管", "油枪",
    "仓口", "仓位", "螺栓", "焊点", "缺陷", "烟头", "火焰", "仪表", "指针", "读数", "车牌", "小目标",
)
_NICHE_INDUSTRIAL_KEYWORDS = (
    "三角木", "轮挡", "止轮器", "鹤管", "加油枪", "油枪", "静电接地", "仓口", "阀门", "法兰", "特制", "定制",
)


def _detect_host_tier(gpu_info: Optional[Dict[str, Any]]) -> tuple[str, float, bool]:
    """返回 (host_tier, vram_gb, cuda_mismatch)。"""
    if not gpu_info:
        return "cpu", 0.0, False
    cuda_mismatch = bool(gpu_info.get("cudaMismatch") or gpu_info.get("cuda_mismatch"))
    if cuda_mismatch:
        return "cpu", 0.0, True

    device = str(gpu_info.get("device") or "cpu").lower()
    vram = float(gpu_info.get("totalMemoryGB") or gpu_info.get("total_memory_gb") or 0.0)
    if device == "mps":
        return "mps", vram or 16.0, False
    if device == "cuda":
        if vram >= 20:
            return "gpu_24g", vram, False
        if vram >= 12:
            return "gpu_12g", vram, False
        if vram >= 6:
            return "gpu_8g", vram, False
        return "gpu_low", vram, False
    return "cpu", 0.0, False


def _export_formats_for_device(device_profile_id: str) -> List[str]:
    mapping = {
        "embedded_low": ["onnx"],
        "embedded_high": ["onnx", "engine"],
        "laptop_cpu": ["onnx", "openvino"],
        "desktop_gpu": ["onnx", "engine"],
        "apple_silicon": ["onnx", "coreml"],
        "cloud_server": ["onnx", "engine"],
        "auto": ["onnx"],
    }
    return list(mapping.get(device_profile_id, ["onnx"]))


def recommend_system_preset(
    *,
    user_description: str = "",
    device_profile_id: str = "auto",
    gpu_info: Optional[Dict[str, Any]] = None,
    image_count: int = 0,
    has_pre_annotations: bool = False,
    target_count: int = 1,
    scenario_type: Optional[str] = None,
) -> Dict[str, Any]:
    desc = (user_description or "").strip()
    desc_lower = desc.lower()
    device_id = device_profile_id or "auto"

    needs_seg = any(k in desc or k in desc_lower for k in _SEG_KEYWORDS)
    is_small_fine = any(k in desc or k in desc_lower for k in _SMALL_FINE_KEYWORDS)
    is_niche = any(k in desc or k in desc_lower for k in _NICHE_INDUSTRIAL_KEYWORDS)

    host_tier, vram_gb, cuda_mismatch = _detect_host_tier(gpu_info)
    is_gpu_host = host_tier in {"gpu_24g", "gpu_12g", "gpu_8g", "mps"}

    # 1. 打标路线推荐
    if has_pre_annotations:
        labeling_route = "skip_pre_annotated"
        labeling_route_label = "复用已有标注（免打标）"
        labeling_route_reason = "你已导入人工标注文件，可直接复用并进入增强与训练，省去自动打标耗时。"
    elif is_niche or (0 < image_count < 35):
        labeling_route = "manual_seed_snowball"
        labeling_route_label = "先试打标 / 少量手标滚雪球"
        labeling_route_reason = (
            "当前属于专有工业件（如油库三角木/加油枪）或样本偏少（<35张）：建议先用 1~2 张图试打标，"
            "若零样本漏检较多，直接手标 10~20 张种子图做滚雪球扩标，准确率远高于纯盲标。"
        )
    else:
        labeling_route = "auto_labeling"
        labeling_route_label = "全自动打标（零人工画框）"
        labeling_route_reason = "检测目标语义较通用且数据量充足，推荐直接全自动打标，再做抽检复核。"

    # 2. 打标引擎推荐
    if host_tier in {"cpu", "gpu_low"}:
        detection_engine = "yolo_world"
        detection_engine_label = "基础快速打标（YOLO-World + CLIP）"
        detection_engine_reason = (
            "检测到本机当前为 CPU/低显存模式，推荐使用轻量级 YOLO-World，内存占用低且出框快。"
            if not cuda_mismatch
            else "当前显卡 CUDA 未启用（回退 CPU），先用轻量 YOLO-World 联调；修复 CUDA 或切 GPU 机后可切高精度打标。"
        )
    elif is_small_fine or is_niche or target_count >= 4:
        detection_engine = "grounding_dino"
        detection_engine_label = "高精度打标（Grounding DINO）"
        detection_engine_reason = (
            f"本机具备 {vram_gb:.0f}GB 显存且场景含小目标/精细工业部件，推荐 Grounding DINO 显著提升小目标与复杂背景下的检出率。"
        )
    else:
        detection_engine = "yolo_world"
        detection_engine_label = "基础快速打标（YOLO-World + CLIP）"
        detection_engine_reason = "常规目标用 YOLO-World 即可快速准确出框，耗时短、显存占用低。"

    # 3. SAM 2.1 分割细化推荐
    if needs_seg and is_gpu_host:
        sam2_seg_enabled = True
        sam2_label = "开启 SAM 2.1 像素分割细化"
        sam2_reason = "需求涉及轮廓/面积/液位/油污等不规则区域，开启 SAM 2.1 可自动把矩形框细化为高精度多边形掩码。"
    elif needs_seg and not is_gpu_host:
        sam2_seg_enabled = False
        sam2_label = "暂不开启（待切换 GPU 后开启）"
        sam2_reason = "你的需求适合像素分割，但当前为 CPU 环境运行 SAM 2.1 耗时较长；建议先保存进度，切到 GPU 实例后再开启。"
    else:
        sam2_seg_enabled = False
        sam2_label = "关闭（使用目标检测框）"
        sam2_reason = "当前场景主要依赖目标位置、停稳与配对判断，目标框速度更快、精度更稳，无需额外开启像素分割。"

    # 4. VQA 质检推荐
    if has_pre_annotations:
        vqa_enabled = False
        vqa_engine = "auto"
        vqa_label = "跳过 VQA 质检（已有人工标注）"
        vqa_reason = "已有人工高质量标注，无需再消耗显存做 VQA 自动质检。"
    elif host_tier in {"cpu", "gpu_low"}:
        vqa_enabled = False
        vqa_engine = "auto"
        vqa_label = "跳过 VQA 质检（CPU 模式）"
        vqa_reason = "VQA 视觉大模型质检至少需要 6GB+ 独立显存；CPU 阶段建议跳过以保证流程畅通，正式 GPU 训练时再开启。"
    elif host_tier == "gpu_24g" and (is_niche or is_small_fine):
        vqa_enabled = True
        vqa_engine = "moondream"
        vqa_label = "开启 Moondream2 五维度质检（可选升级 Eagle2.5-8B）"
        vqa_reason = "本机为 24G+ 大显存，推荐开启 Moondream2（~4GB 显存，速度快）自动过滤误检框；若追求极限标注质量可在专家模式切换 Eagle2.5-8B。"
    else:
        vqa_enabled = True
        vqa_engine = "moondream"
        vqa_label = "开启 Moondream2 轻量质检"
        vqa_reason = "本机显存充足，开启 Moondream2 可自动剔除自动打标产生的背景误框，显著提升训练 mAP。"

    # 5. 数据增强强度推荐
    if 0 < image_count < 80:
        augment_strength = "heavy"
        augment_label = "强增强（推荐小样本）"
        augment_reason = f"当前图片约 {image_count} 张偏少，高强度多视角/光照增强能有效防止模型过拟合。"
    elif image_count >= 300:
        augment_strength = "light"
        augment_label = "轻度增强（大样本保真）"
        augment_reason = f"当前图片约 {image_count} 张较充足，轻度增强即可保持油库/现场真实光照分布。"
    else:
        augment_strength = "medium"
        augment_label = "中度增强（均衡推荐）"
        augment_reason = "兼顾光照/角度泛化能力与训练速度，适合大多数工业与安防场景。"

    # 6. 训练底座模型 & 超参 & 导出格式推荐
    export_formats = _export_formats_for_device(device_id)
    if sam2_seg_enabled:
        if device_id in {"embedded_low", "laptop_cpu"}:
            base_model = "yolo11n-seg.pt"
            base_model_reason = "已开启分割且目标部署在轻量设备，选择超轻分割底座 yolo11n-seg.pt。"
        else:
            base_model = "yolo11s-seg.pt"
            base_model_reason = "已开启分割细化，推荐均衡型实例分割底座 yolo11s-seg.pt。"
    else:
        if device_id == "embedded_low":
            base_model = "yolo11n.pt"
            base_model_reason = "面向树莓派 / Jetson Nano 等低算力边缘盒子，首选极轻量的 yolo11n.pt 保证实时帧率。"
        elif device_id == "embedded_high":
            base_model = "yolo11s.pt"
            base_model_reason = "面向 Jetson Orin / Xavier 等中高端边缘设备，yolo11s.pt 在精度与 TensorRT 速度间最均衡。"
        elif device_id == "laptop_cpu":
            base_model = "yolo11n.pt"
            base_model_reason = "部署在无独立显卡的普通电脑，推荐 yolo11n.pt + OpenVINO/ONNX 保障 CPU 流畅推理。"
        elif device_id == "apple_silicon":
            base_model = "yolo11s.pt"
            base_model_reason = "面向 Mac Apple Silicon，推荐 yolo11s.pt + CoreML/ONNX 充分发挥神经引擎。"
        elif device_id in {"desktop_gpu", "cloud_server"}:
            if is_small_fine and (host_tier in {"gpu_12g", "gpu_24g"} or device_id == "cloud_server"):
                base_model = "yolo11m.pt"
                base_model_reason = "部署在独显 PC / 云端服务器且含小目标/精细工业件，推荐中大模型 yolo11m.pt 冲刺更高精度。"
            else:
                base_model = "yolo11s.pt"
                base_model_reason = "独显/云端部署常规场景，yolo11s.pt 训练快、泛化好、部署成本低。"
        else:
            # auto
            if host_tier == "cpu":
                base_model = "yolo11n.pt"
                base_model_reason = "当前为 CPU 环境，默认推荐轻量 yolo11n.pt 便于快速跑通验证。"
            elif is_small_fine and host_tier == "gpu_24g":
                base_model = "yolo11m.pt"
                base_model_reason = "本机为 24G GPU 且含精细小目标，自动推荐高精度 yolo11m.pt。"
            else:
                base_model = "yolo11s.pt"
                base_model_reason = "自动推荐通用均衡底座 yolo11s.pt，适合 80% 以上的工业检测场景。"

    if host_tier == "cpu":
        imgsz = 320 if (0 < image_count <= 40) else 640
        batch = 4
        epochs = 20 if (0 < image_count <= 40) else 50
        train_mode = "local"
        estimated_time_zh = "CPU 联调模式：建议先跑通全流程并保存进度，正式高精度训练建议导出迁移包到 GPU 实例"
    elif host_tier == "gpu_24g":
        imgsz = 960 if is_small_fine else 640
        batch = 16
        epochs = 100 if is_small_fine else 80
        train_mode = "local"
        estimated_time_zh = "24G GPU 本地训练：预计 5~15 分钟即可完成并产出可用 best.pt"
    elif host_tier in {"gpu_12g", "gpu_8g", "mps"}:
        imgsz = 640
        batch = 16 if host_tier == "gpu_12g" else 8
        epochs = 80
        train_mode = "local"
        estimated_time_zh = "本地 GPU 训练：预计 10~25 分钟完成"
    else:
        imgsz = 640
        batch = 4
        epochs = 50
        train_mode = "local"
        estimated_time_zh = "低显存模式：建议小 batch 训练或切换至云端 GPU"

    # 套餐标签与总结
    if host_tier == "cpu":
        preset_tier_label = "CPU 快速跑通方案"
    elif is_small_fine or is_niche:
        preset_tier_label = "工业精细目标 · 高精推荐方案"
    elif device_id in {"embedded_low", "embedded_high"}:
        preset_tier_label = "边缘设备 · 实时均衡方案"
    else:
        preset_tier_label = "通用视觉 · 最佳实践方案"

    summary_zh = (
        f"已结合你的部署设备、业务特征与当前本机算力（{host_tier.upper()}），"
        f"推荐采用「{detection_engine_label} + {vqa_label} + {base_model}」。"
        "不熟悉算法参数可直接一键采纳，专业用户也可随时切换自定义修改任意项。"
    )

    warnings: List[str] = []
    if cuda_mismatch:
        warnings.append("检测到本机存在 NVIDIA 显卡但当前 PyTorch 未启用 CUDA，目前按 CPU 降级推荐；修复 CUDA 后可刷新重新推荐 GPU 高配方案。")
    if host_tier == "cpu" and (is_small_fine or is_niche):
        warnings.append("油库/工业精细目标建议在 CPU 机上完成需求协商、画区域/规则与流程验证后，导出任务包到 24G GPU 实例开启高精度打标与正式训练。")

    return {
        "preset_tier_label": preset_tier_label,
        "summary_zh": summary_zh,
        "estimated_time_zh": estimated_time_zh,
        "warnings": warnings,
        "context": {
            "device_profile_id": device_id,
            "host_tier": host_tier,
            "vram_gb": round(vram_gb, 1),
            "cuda_mismatch": cuda_mismatch,
            "needs_segmentation": needs_seg,
            "is_small_or_fine_object": is_small_fine,
            "is_niche_industrial": is_niche,
            "image_count": image_count,
            "scenario_type": scenario_type,
        },
        "recommendations": {
            "labeling_route": {
                "value": labeling_route,
                "label_zh": labeling_route_label,
                "reason_zh": labeling_route_reason,
            },
            "detection_engine": {
                "value": detection_engine,
                "label_zh": detection_engine_label,
                "reason_zh": detection_engine_reason,
            },
            "sam2_seg_enabled": {
                "value": sam2_seg_enabled,
                "label_zh": sam2_label,
                "reason_zh": sam2_reason,
            },
            "vqa_quality_check": {
                "enabled": vqa_enabled,
                "engine": vqa_engine,
                "label_zh": vqa_label,
                "reason_zh": vqa_reason,
            },
            "augment_strength": {
                "value": augment_strength,
                "label_zh": augment_label,
                "reason_zh": augment_reason,
            },
            "base_model": {
                "value": base_model,
                "label_zh": base_model,
                "reason_zh": base_model_reason,
            },
            "train_params": {
                "train_mode": train_mode,
                "imgsz": imgsz,
                "batch": batch,
                "epochs": epochs,
                "export_formats": export_formats,
            },
        },
    }
