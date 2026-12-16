import { useEffect, useState } from 'react'
import { algorithmApi, type SystemPresetRecommendation } from '../api/backend'
import { fetchGpuInfo, type GpuHardwareInfo } from '../api/worker'
import { useTaskStore } from '../store/taskStore'
import { useSettingsStore } from '../store/settingsStore'

interface SmartPresetCardProps {
  imageCount?: number
  hasPreAnnotations?: boolean
  targetCount?: number
  scenarioType?: string | null
  compact?: boolean
  onJumpManualSeed?: () => void
}

export default function SmartPresetCard({
  imageCount = 0,
  hasPreAnnotations = false,
  targetCount = 1,
  scenarioType = null,
  compact = false,
  onJumpManualSeed,
}: SmartPresetCardProps) {
  const {
    userDescription,
    deviceProfileId,
    appliedPreset,
    presetMode,
    setAppliedPreset,
    setPresetMode,
    setLabelingRoute,
    setSkipLabeling,
    setSkipQualityCheck,
    applyRecommendedTrainConfig,
    setTrainConfig,
  } = useTaskStore()
  const { saveSettings } = useSettingsStore()

  const [gpuInfo, setGpuInfo] = useState<GpuHardwareInfo | null>(null)
  const [preset, setPreset] = useState<SystemPresetRecommendation | null>(appliedPreset)
  const [loading, setLoading] = useState(false)
  const [applying, setApplying] = useState(false)
  const [appliedToast, setAppliedToast] = useState<string | null>(null)
  const [expanded, setExpanded] = useState(!compact)

  useEffect(() => {
    fetchGpuInfo().then(setGpuInfo).catch(() => setGpuInfo(null))
  }, [])

  useEffect(() => {
    const timer = setTimeout(() => {
      setLoading(true)
      algorithmApi
        .recommendPreset({
          user_description: userDescription,
          device_profile_id: deviceProfileId,
          gpu_info: gpuInfo ? (gpuInfo as unknown as Record<string, unknown>) : null,
          image_count: imageCount,
          has_pre_annotations: hasPreAnnotations,
          target_count: targetCount,
          scenario_type: scenarioType,
        })
        .then((res) => setPreset(res))
        .catch(() => {})
        .finally(() => setLoading(false))
    }, 350)
    return () => clearTimeout(timer)
  }, [userDescription, deviceProfileId, gpuInfo, imageCount, hasPreAnnotations, targetCount, scenarioType])

  const handleApplyRecommended = async () => {
    if (!preset) return
    setApplying(true)
    setAppliedToast(null)
    try {
      const rec = preset.recommendations
      // 1. 同步打标引擎、SAM 2.1 分割与 VQA 质检引擎到全局设置
      await saveSettings({
        detectionEngine: rec.detection_engine.value,
        sam2SegEnabled: rec.sam2_seg_enabled.value,
        vqaEngine: rec.vqa_quality_check.engine,
        defaultModel: rec.base_model.value,
        defaultAugmentStrength: rec.augment_strength.value,
        defaultTrainMode: rec.train_params.train_mode,
      })

      // 2. 同步打标路线 & VQA 开关到任务状态
      setSkipQualityCheck(!rec.vqa_quality_check.enabled)
      if (rec.labeling_route.value === 'skip_pre_annotated') {
        setSkipLabeling(true)
        setLabelingRoute('auto')
      } else if (rec.labeling_route.value === 'manual_seed_snowball') {
        setSkipLabeling(false)
        setLabelingRoute('manual_seed')
      } else {
        setSkipLabeling(false)
        setLabelingRoute('auto')
      }

      // 3. 同步训练配置
      applyRecommendedTrainConfig({
        model: rec.base_model.value,
        trainMode: rec.train_params.train_mode,
        imgsz: rec.train_params.imgsz,
        epochs: rec.train_params.epochs,
        exportFormats: rec.train_params.export_formats,
      })
      setTrainConfig({ batch: rec.train_params.batch })

      setAppliedPreset(preset)
      setPresetMode('recommended')
      setAppliedToast('已一键应用最佳配置到打标、质检、增强与训练全流程！')
      setTimeout(() => setAppliedToast(null), 4000)
    } finally {
      setApplying(false)
    }
  }

  const handleSwitchCustom = () => {
    setPresetMode('custom')
    setAppliedToast('已切换为专家自定义模式，可在后续各步骤和右上角「设置」中自由调整任意参数。')
    setTimeout(() => setAppliedToast(null), 3500)
  }

  if (!preset && loading) {
    return (
      <div className="card-section" style={{ marginBottom: 16, padding: '12px 16px', background: 'rgba(10,114,239,0.03)', border: '1px solid rgba(10,114,239,0.16)' }}>
        <div style={{ fontSize: 12, color: 'var(--gray-500)' }}>正在根据部署设备、需求与本机算力计算最佳配置...</div>
      </div>
    )
  }

  if (!preset || !preset.recommendations) return null

  const rec = preset.recommendations
  const warnings = Array.isArray(preset.warnings) ? preset.warnings : []
  const isApplied = appliedPreset !== null && presetMode === 'recommended'

  return (
    <div
      className="card-section"
      style={{
        marginBottom: 18,
        border: isApplied ? '1.5px solid rgba(43, 56, 4, 0.22)' : '1.5px solid rgba(55, 99, 192, 0.24)',
        background: isApplied
          ? 'linear-gradient(155deg, rgba(255, 255, 255, 0.96) 0%, rgba(244, 249, 232, 0.92) 100%)'
          : 'linear-gradient(155deg, rgba(255, 255, 255, 0.96) 0%, rgba(238, 243, 252, 0.92) 100%)',
      }}
    >
      {/* 顶栏：标题 + 模式切换 */}
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
        <div style={{ flex: 1, minWidth: 220 }}>
          <div className="fn-eyebrow" style={{ marginBottom: 4 }}>SMART PRESET · HARDWARE-AWARE</div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 5 }}>
            <span style={{ fontSize: 15, fontWeight: 700, color: 'var(--obsidian)' }}>
              ✨ 智能最佳配置推荐
            </span>
            <span className="badge badge-volt">{preset.preset_tier_label}</span>
            {isApplied && <span className="badge badge-green">已应用推荐配置</span>}
            {presetMode === 'custom' && <span className="badge badge-dark">专家自定义模式</span>}
          </div>
          <p style={{ fontSize: 12.5, color: 'var(--gray-600)', margin: 0, lineHeight: 1.6 }}>
            {preset.summary_zh}
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <button
            className="btn btn-cobalt btn-sm"
            onClick={handleApplyRecommended}
            disabled={applying}
            style={{ padding: '7px 15px', fontSize: 12, fontWeight: 600 }}
          >
            {applying ? '应用中...' : isApplied ? '重新同步推荐配置' : '一键采用推荐配置（推荐小白）'}
          </button>
          <button
            className="btn btn-secondary btn-sm"
            onClick={handleSwitchCustom}
            style={{ padding: '7px 13px', fontSize: 12 }}
          >
            专家自定义
          </button>
          <button
            className="btn btn-ghost btn-sm"
            onClick={() => setExpanded((v) => !v)}
            style={{ fontSize: 11.5, padding: '5px 10px' }}
          >
            {expanded ? '收起明细 ▲' : '查看 6 项明细 ▼'}
          </button>
        </div>
      </div>

      {appliedToast && (
        <div style={{ marginTop: 10, padding: '7px 10px', borderRadius: 6, background: 'rgba(16,185,129,0.1)', color: '#047857', fontSize: 12 }}>
          ✓ {appliedToast}
        </div>
      )}

      {warnings.length > 0 && (
        <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 6, background: '#fffbeb', border: '1px solid #fde68a', fontSize: 12, color: '#92400e', lineHeight: 1.6 }}>
          {warnings.map((w) => (
            <div key={w}>💡 {w}</div>
          ))}
        </div>
      )}

      {expanded && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10, marginTop: 12 }}>
            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>1. 推荐标注路线</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>{rec.labeling_route.label_zh}</div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>{rec.labeling_route.reason_zh}</div>
              {rec.labeling_route.value === 'manual_seed_snowball' && onJumpManualSeed && (
                <button
                  onClick={onJumpManualSeed}
                  style={{ marginTop: 6, padding: '3px 8px', borderRadius: 5, border: '1px solid #f59e0b', background: 'rgba(245,158,11,0.08)', color: '#b45309', fontSize: 11, cursor: 'pointer', fontWeight: 600 }}
                >
                  直接走手标滚雪球路线 →
                </button>
              )}
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>2. 打标引擎</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>{rec.detection_engine.label_zh}</div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>{rec.detection_engine.reason_zh}</div>
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>3. SAM 2.1 分割细化</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>{rec.sam2_seg_enabled.label_zh}</div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>{rec.sam2_seg_enabled.reason_zh}</div>
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>4. VQA 自动质检</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>{rec.vqa_quality_check.label_zh}</div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>{rec.vqa_quality_check.reason_zh}</div>
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>5. 数据增强强度</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>{rec.augment_strength.label_zh}</div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>{rec.augment_strength.reason_zh}</div>
            </div>

            <div style={{ padding: '10px 12px', borderRadius: 8, background: '#fff', border: '1px solid var(--gray-100)' }}>
              <div style={{ fontSize: 11, color: 'var(--gray-400)', marginBottom: 3 }}>6. 训练底座与参数</div>
              <div style={{ fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 4 }}>
                {rec.base_model.value} · {rec.train_params.imgsz}px · {rec.train_params.epochs}轮 · batch={rec.train_params.batch}
              </div>
              <div style={{ fontSize: 11, color: 'var(--gray-500)', lineHeight: 1.5 }}>
                {rec.base_model.reason_zh}（导出：{rec.train_params.export_formats.join(', ').toUpperCase()}）
              </div>
            </div>
          </div>

          <div style={{ marginTop: 10, fontSize: 11, color: 'var(--gray-500)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
            <span>⏱️ {preset.estimated_time_zh}</span>
            <span>当前本机检测：{preset.context.host_tier.toUpperCase()}{preset.context.vram_gb > 0 ? ` (${preset.context.vram_gb}GB 显存)` : ''}</span>
          </div>
        </>
      )}
    </div>
  )
}
