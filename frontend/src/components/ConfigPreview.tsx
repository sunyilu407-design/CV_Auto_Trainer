import { useState } from 'react'
import { useTaskStore, NegotiatedConfig } from '../store/taskStore'
import { useSettingsStore, type DetectionEngineType } from '../store/settingsStore'
import { negotiateApi } from '../api/backend'

type Tab = 'config' | 'preview' | 'requirements'

interface PreviewImage {
  image_name: string
  image_base64: string
  detections: Array<{
    class_name: string
    label_zh?: string
    confidence: number
    accepted?: boolean
    bbox?: number[]
    bbox_xywhn?: number[]
    bbox_xyxy_norm?: number[]
    reason_zh?: string
  }>
  detection_count: number
  low_conf_filtered_count?: number
  scene_summary_zh?: string
  rule_verdict?: 'trigger_alert' | 'normal' | 'not_applicable' | string
  rule_verdict_label_zh?: string
  rule_analysis_zh?: string
  scheme_risk_zh?: string
  note?: string
}

const RULE_TYPE_LABELS: Record<string, string> = {
  co_occurrence_absence: '目标配对 / 缺失检测',
  object_stationary: '目标停稳 / 静止判定',
  region_presence_duration: '区域驻留时长',
  region_enter: '进入指定区域',
  region_exit: '离开指定区域',
  line_crossing: '虚拟拌线越线',
  region_count_threshold: '区域数量阈值（超员/离岗）',
  object_proximity: '目标安全距离',
  ocr_or_code_match: '文字 / 编号校验 (OCR)',
  custom_python_rule: '自定义规则脚本',
}

const SPATIAL_LABELS: Record<string, string> = {
  flanking_both_sides: '前后两侧成对放置',
  overlap: '重叠 / 插入',
  inside: '位于内部',
  above: '位于上方',
  near: '临近贴靠',
}

const SCENARIO_LABELS: Record<string, string> = {
  oil_depot_wheel_chock: '油库安全 · 三角木防溜检测',
  oil_depot_nozzle_compartment: '油库发油 · 加油枪仓位匹配',
  occupancy_monitoring: '区域占用监测',
  parking_violation: '违停 / 停稳监测',
  intrusion_monitoring: '越界 / 区域入侵监测',
  dwell_time_monitoring: '滞留时长监测',
  object_tracking: '多目标跟踪',
  object_counting: '目标计数',
  safety_compliance: '作业安全合规监测',
  quality_inspection: '工业外观质检',
  custom_event_monitoring: '自定义视觉事件监测',
}

const ENGINE_LABELS: Record<string, string> = {
  auto: '自动选择（默认 YOLOE-26）',
  yoloe: 'YOLOE-26（主力推荐 · 文本 + 视觉参考框）',
  locate_anything: 'LocateAnything-3B（高级 24G GPU · 工业难例定位）',
  grounding_dino: 'Grounding DINO（本地高精度开放词 · 适合小目标）',
  vlm_api: '统一 VLM（复用云端/本地 VLM 中文定位）',
}

export default function ConfigPreview() {
  const {
    taskId,
    conversationId,
    negotiatedConfig,
    setNegotiatedConfig,
    setLabelingRoute,
    userDescription,
    negotiationMessages,
    vlmResult,
    labelingRoute,
  } = useTaskStore()
  const { settings, setSettings } = useSettingsStore()

  const [activeTab, setActiveTab] = useState<Tab>('config')
  const [previewModeUsed, setPreviewModeUsed] = useState<'vlm' | 'detector'>('vlm')
  const [previewImages, setPreviewImages] = useState<PreviewImage[]>([])
  const [previewNote, setPreviewNote] = useState<string | null>(null)
  const [previewConf, setPreviewConf] = useState<number | null>(null)
  const [previewIou, setPreviewIou] = useState<number | null>(null)
  const [previewEngineUsed, setPreviewEngineUsed] = useState<string | null>(null)
  const [perClassCounts, setPerClassCounts] = useState<Record<string, number>>({})
  const [missingClasses, setMissingClasses] = useState<string[]>([])
  const [previewSuggestions, setPreviewSuggestions] = useState<string[]>([])
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [engineChoice, setEngineChoice] = useState<DetectionEngineType>(settings.detectionEngine || 'auto')

  const effectiveClasses =
    (negotiatedConfig?.classes && negotiatedConfig.classes.length > 0)
      ? negotiatedConfig.classes
      : (vlmResult?.classes || [])

  const currentConf = negotiatedConfig?.detection_rules?.conf_threshold ?? 0.2
  const currentIou = negotiatedConfig?.detection_rules?.iou_threshold ?? 0.45

  const updateThreshold = (patch: { conf_threshold?: number; iou_threshold?: number }) => {
    if (!negotiatedConfig) return
    setNegotiatedConfig({
      ...negotiatedConfig,
      detection_rules: {
        conf_threshold: patch.conf_threshold ?? currentConf,
        iou_threshold: patch.iou_threshold ?? currentIou,
        post_filters: negotiatedConfig.detection_rules?.post_filters || [],
      },
    })
  }

  const handleEngineChange = (next: DetectionEngineType) => {
    setEngineChoice(next)
    setSettings({ detectionEngine: next })
  }

  async function handleRunPreview(opts?: { mode?: 'vlm' | 'detector'; overrideEngine?: DetectionEngineType }) {
    if (!taskId) return
    const mode = opts?.mode || 'vlm'
    const eng = opts?.overrideEngine || engineChoice
    if (opts?.overrideEngine) handleEngineChange(opts.overrideEngine)
    setPreviewLoading(true)
    setPreviewError(null)
    setPreviewNote(null)
    try {
      const resp = await negotiateApi.preview({
        task_id: taskId,
        conversation_id: conversationId || undefined,
        vocab: negotiatedConfig?.vocab && Object.keys(negotiatedConfig.vocab).length > 0 ? negotiatedConfig.vocab : undefined,
        detection_rules: {
          ...(negotiatedConfig?.detection_rules || {}),
          conf_threshold: currentConf,
          iou_threshold: currentIou,
        },
        engine_preference: eng,
        preview_mode: mode,
        max_images: mode === 'vlm' ? 2 : 3,
      })
      setPreviewModeUsed(resp?.preview_mode || mode)
      setPreviewImages(Array.isArray(resp?.results) ? resp.results : [])
      setPreviewNote(typeof resp?.note === 'string' && resp.note ? resp.note : null)
      setPreviewConf(typeof resp?.conf_threshold === 'number' ? resp.conf_threshold : currentConf)
      setPreviewIou(typeof resp?.iou_threshold === 'number' ? resp.iou_threshold : currentIou)
      setPreviewEngineUsed(resp?.engine_used || (mode === 'vlm' ? 'vlm' : eng))
      setPerClassCounts(resp?.per_class_counts || {})
      setMissingClasses(Array.isArray(resp?.missing_classes) ? resp.missing_classes : [])
      setPreviewSuggestions(Array.isArray(resp?.suggestions) ? resp.suggestions : [])
      setActiveTab('preview')
    } catch (err: any) {
      setPreviewError(err?.message || '方案预演失败')
      setActiveTab('preview')
    } finally {
      setPreviewLoading(false)
    }
  }

  const totalDetections = previewImages.reduce((s, p) => s + (p.detection_count || 0), 0)
  const ruleCount =
    (negotiatedConfig?.algorithm_hints?.structured_rules?.length || 0) +
    (negotiatedConfig?.algorithm_hints?.events?.length || 0)

  const classZhMap: Record<string, string> = {}
  for (const c of effectiveClasses) {
    if (c.class_name) classZhMap[c.class_name] = c.display_name_zh || c.class_name
  }

  const tabs: { key: Tab; label: string; count?: number }[] = [
    { key: 'config', label: '检测配置', count: effectiveClasses.length || undefined },
    { key: 'preview', label: 'VLM 方案预演', count: previewImages.length ? totalDetections : undefined },
    { key: 'requirements', label: '完整需求', count: ruleCount || undefined },
  ]

  return (
    <div
      className="card-section"
      style={{
        padding: 0,
        overflow: 'hidden',
        height: '100%',
        display: 'flex',
        flexDirection: 'column',
      }}
    >
      {/* Tabs */}
      <div
        style={{
          display: 'flex',
          padding: '8px 12px',
          gap: 6,
          borderBottom: '1px solid rgba(24, 32, 48, 0.08)',
          background: 'rgba(242, 245, 250, 0.72)',
        }}
      >
        {tabs.map((tab) => {
          const isActive = activeTab === tab.key
          return (
            <button
              key={tab.key}
              onClick={() => setActiveTab(tab.key)}
              style={{
                flex: 1,
                padding: '7px 10px',
                borderRadius: 999,
                border: 'none',
                background: isActive ? 'var(--obsidian)' : 'transparent',
                fontSize: 12.5,
                fontWeight: isActive ? 600 : 500,
                color: isActive ? '#f4f6fa' : 'var(--gray-600)',
                cursor: 'pointer',
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 6,
                transition: 'all 0.16s ease',
              }}
            >
              <span>{tab.label}</span>
              {tab.count !== undefined && (
                <span
                  style={{
                    fontSize: 10.5,
                    fontWeight: 700,
                    padding: '1px 6px',
                    borderRadius: 999,
                    background: isActive ? 'var(--neon-volt)' : 'rgba(24,32,48,0.08)',
                    color: isActive ? 'var(--neon-volt-ink)' : 'var(--gray-600)',
                  }}
                >
                  {tab.count}
                </span>
              )}
            </button>
          )
        })}
      </div>

      {/* Content */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '16px 18px' }}>
        {activeTab === 'config' ? (
          <ConfigTab
            config={negotiatedConfig}
            classes={effectiveClasses}
            confThreshold={currentConf}
            iouThreshold={currentIou}
            engineChoice={engineChoice}
            onEngineChange={handleEngineChange}
            onUpdateThreshold={updateThreshold}
            onRunVlmPreview={() => handleRunPreview({ mode: 'vlm' })}
            previewLoading={previewLoading}
          />
        ) : activeTab === 'preview' ? (
          <PreviewTab
            previewModeUsed={previewModeUsed}
            images={previewImages}
            loading={previewLoading}
            error={previewError}
            note={previewNote}
            confThreshold={previewConf ?? currentConf}
            iouThreshold={previewIou ?? currentIou}
            engineUsed={previewEngineUsed}
            perClassCounts={perClassCounts}
            missingClasses={missingClasses}
            suggestions={previewSuggestions}
            classZhMap={classZhMap}
            hasClasses={effectiveClasses.length > 0}
            labelingRoute={labelingRoute}
            onRunVlm={() => handleRunPreview({ mode: 'vlm' })}
            onRunDetector={() => handleRunPreview({ mode: 'detector' })}
            onSwitchManualSeed={() => setLabelingRoute('manual_seed')}
          />
        ) : (
          <RequirementsTab
            config={negotiatedConfig}
            classes={effectiveClasses}
            userDescription={userDescription}
            negotiationMessages={negotiationMessages}
          />
        )}
      </div>
    </div>
  )
}

function ConfigTab({
  config,
  classes,
  confThreshold,
  iouThreshold,
  engineChoice,
  onEngineChange,
  onUpdateThreshold,
  onRunVlmPreview,
  previewLoading,
}: {
  config: NegotiatedConfig | null
  classes: NegotiatedConfig['classes']
  confThreshold: number
  iouThreshold: number
  engineChoice: DetectionEngineType
  onEngineChange: (engine: DetectionEngineType) => void
  onUpdateThreshold: (patch: { conf_threshold?: number; iou_threshold?: number }) => void
  onRunVlmPreview: () => void
  previewLoading: boolean
}) {
  const hints = config?.algorithm_hints
  const structuredRules = hints?.structured_rules || []
  const events = hints?.events || []
  const vocab = config?.vocab || {}

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Action Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className="badge badge-cobalt">👁️ 检测目标 {classes.length} 个</span>
          {structuredRules.length > 0 && (
            <span className="badge badge-volt">⚙️ 业务规则 {structuredRules.length} 条</span>
          )}
        </div>
        <button
          className="btn btn-cobalt btn-sm"
          onClick={onRunVlmPreview}
          disabled={previewLoading || classes.length === 0}
          title={classes.length === 0 ? '待 AI 生成检测目标后即可运行 VLM 方案预演' : '由云端 VLM 看图按规则推演，验证方案大方向是否准确'}
        >
          {previewLoading ? 'VLM 预演中...' : '🤖 VLM 方案预演（核对思路）'}
        </button>
      </div>

      {/* Empty State */}
      {classes.length === 0 ? (
        <div
          style={{
            padding: '28px 20px',
            borderRadius: 14,
            border: '1px dashed rgba(24, 32, 48, 0.16)',
            background: 'rgba(242, 245, 250, 0.65)',
            textAlign: 'center',
          }}
        >
          <div style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--obsidian)', marginBottom: 6 }}>
            正在等待 AI 生成结构化检测配置
          </div>
          <div style={{ fontSize: 12, color: 'var(--gray-500)', lineHeight: 1.6 }}>
            在左侧回复 AI 或直接发送「按照这个配置生成方案即可」，右侧会自动列出
            <strong> 👁️ 模型负责看的具体目标</strong>、<strong>⚙️ 规则/代码负责算的逻辑</strong> 以及可执行的 <strong>VLM 方案预演</strong>。
          </div>
        </div>
      ) : (
        <>
          {/* Section A: Model Targets */}
          <div>
            <div className="fn-eyebrow" style={{ marginBottom: 8 }}>👁️ 模型负责看（检测目标与开放词表）</div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              {classes.map((cls, idx) => {
                const vocabEntry = vocab[cls.class_name]
                const aliases: string[] = (cls as any).prompt_aliases?.length
                  ? (cls as any).prompt_aliases
                  : vocabEntry?.aliases || []
                const anchors: string[] = vocabEntry?.context_anchors || []
                return (
                  <div
                    key={`${cls.class_name}-${idx}`}
                    style={{
                      padding: '12px 14px',
                      background: 'rgba(246, 248, 252, 0.9)',
                      borderRadius: 14,
                      border: '1px solid rgba(24, 32, 48, 0.08)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, marginBottom: 6 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
                        <span
                          style={{
                            width: 8,
                            height: 8,
                            borderRadius: '50%',
                            background: 'var(--cobalt)',
                            display: 'inline-block',
                          }}
                        />
                        <span style={{ fontWeight: 700, fontSize: 13.5, color: 'var(--obsidian)' }}>
                          {cls.display_name_zh || cls.class_name}
                        </span>
                        <span className="badge badge-dark text-mono" style={{ fontSize: 10.5, padding: '1px 7px' }}>
                          {cls.class_name}
                        </span>
                      </div>
                      {cls.color_hint && (
                        <span className="badge" style={{ background: 'rgba(24,32,48,0.06)', color: 'var(--gray-600)', fontSize: 10.5 }}>
                          色系：{cls.display_color_hint_zh || cls.color_hint}
                        </span>
                      )}
                    </div>

                    <div style={{ fontSize: 12, color: 'var(--gray-600)', lineHeight: 1.6, display: 'flex', flexDirection: 'column', gap: 3 }}>
                      <div>
                        <strong style={{ color: 'var(--obsidian)' }}>主检测词：</strong>
                        <span className="text-mono">{cls.prompt}</span>
                        {cls.display_prompt_zh && cls.display_prompt_zh !== cls.prompt && (
                          <span style={{ color: 'var(--gray-500)', marginLeft: 6 }}>（{cls.display_prompt_zh}）</span>
                        )}
                      </div>
                      {aliases.length > 0 && (
                        <div>
                          <strong style={{ color: 'var(--obsidian)' }}>召回别名：</strong>
                          {aliases.join(' / ')}
                        </div>
                      )}
                      {cls.negative_prompt && (
                        <div>
                          <strong style={{ color: '#c23925' }}>排除干扰：</strong>
                          {cls.display_negative_prompt_zh || cls.negative_prompt}
                        </div>
                      )}
                      {anchors.length > 0 && (
                        <div>
                          <strong style={{ color: 'var(--gray-600)' }}>场景锚点：</strong>
                          {anchors.join('、')}
                        </div>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          </div>

          {/* Section B: Structured Rules & Events */}
          {(structuredRules.length > 0 || events.length > 0) && (
            <div>
              <div className="fn-eyebrow" style={{ marginBottom: 8 }}>⚙️ 规则/代码负责算（已对齐的业务逻辑）</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {structuredRules.map((r, idx) => (
                  <div
                    key={idx}
                    style={{
                      padding: '10px 13px',
                      borderRadius: 12,
                      background: 'rgba(55, 99, 192, 0.06)',
                      border: '1px solid rgba(55, 99, 192, 0.16)',
                      fontSize: 12,
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', marginBottom: 4 }}>
                      <strong style={{ color: 'var(--obsidian)' }}>{r.name || RULE_TYPE_LABELS[r.rule_type || ''] || r.rule_type}</strong>
                      {r.rule_type && (
                        <span className="badge badge-cobalt" style={{ fontSize: 10 }}>
                          {RULE_TYPE_LABELS[r.rule_type] || r.rule_type}
                        </span>
                      )}
                      {r.spatial_relation && (
                        <span className="badge badge-volt" style={{ fontSize: 10 }}>
                          {SPATIAL_LABELS[r.spatial_relation] || r.spatial_relation}
                        </span>
                      )}
                    </div>
                    <div style={{ color: 'var(--gray-600)', display: 'flex', flexWrap: 'wrap', gap: 10, fontSize: 11.5 }}>
                      {r.target_class && <span>主体：<b>{r.target_class}</b></span>}
                      {r.required_class && <span>伴随目标：<b>{r.required_class}</b></span>}
                      {r.require_stationary && <span>停稳判定：<b>{r.stationary_seconds ?? 3}s</b></span>}
                      {typeof r.duration_seconds === 'number' && <span>防抖持续：<b>{r.duration_seconds}s</b></span>}
                      {typeof r.cooldown_seconds === 'number' && <span>告警冷却：<b>{r.cooldown_seconds}s</b></span>}
                    </div>
                  </div>
                ))}
                {structuredRules.length === 0 && events.map((ev, idx) => (
                  <div
                    key={idx}
                    style={{
                      padding: '9px 12px',
                      borderRadius: 12,
                      background: 'rgba(55, 99, 192, 0.06)',
                      border: '1px solid rgba(55, 99, 192, 0.16)',
                      fontSize: 12,
                      color: 'var(--gray-700)',
                    }}
                  >
                    <strong>{ev.name_zh || ev.name || `事件 ${idx + 1}`}</strong>
                    {(ev.trigger || ev.trigger_description) && (
                      <span style={{ color: 'var(--gray-600)' }}>：{ev.trigger || ev.trigger_description}</span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Section C: Editable Auto-Labeling Thresholds & Engine */}
          <div
            style={{
              padding: '13px 15px',
              background: 'rgba(245, 158, 11, 0.07)',
              borderRadius: 14,
              border: '1px solid rgba(245, 158, 11, 0.24)',
              display: 'flex',
              flexDirection: 'column',
              gap: 10,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
              <div className="fn-eyebrow" style={{ color: '#b45309' }}>🎯 下游基础模型自动打标参数（实时生效）</div>
              <span style={{ fontSize: 11, color: '#92400e' }}>作用于「能力草案试打标」与「自动打标」，非上线报警阈值</span>
            </div>

            <div className="grid-2" style={{ gap: 12 }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4, color: 'var(--obsidian)' }}>
                  <span>置信度阈值</span>
                  <strong className="text-mono">{confThreshold.toFixed(2)}</strong>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={0.8}
                  step={0.05}
                  value={confThreshold}
                  onChange={(e) => onUpdateThreshold({ conf_threshold: Number(e.target.value) })}
                />
                <div style={{ fontSize: 10.5, color: 'var(--gray-500)', marginTop: 2 }}>
                  调高减少误框，调低提高召回（零样本推荐 0.15~0.35）
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4, color: 'var(--obsidian)' }}>
                  <span>NMS 去重 IoU</span>
                  <strong className="text-mono">{iouThreshold.toFixed(2)}</strong>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={0.85}
                  step={0.05}
                  value={iouThreshold}
                  onChange={(e) => onUpdateThreshold({ iou_threshold: Number(e.target.value) })}
                />
                <div style={{ fontSize: 10.5, color: 'var(--gray-500)', marginTop: 2 }}>
                  同类重叠框合并阈值（常规 0.45~0.60）
                </div>
              </div>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--obsidian)', flexShrink: 0 }}>基础打标引擎：</span>
              <select
                className="input"
                value={engineChoice}
                onChange={(e) => onEngineChange(e.target.value as DetectionEngineType)}
                style={{ flex: 1, minWidth: 220, padding: '6px 32px 6px 10px', fontSize: 12 }}
              >
                {Object.entries(ENGINE_LABELS).map(([k, label]) => (
                  <option key={k} value={k}>{label}</option>
                ))}
              </select>
            </div>
          </div>
        </>
      )}
    </div>
  )
}

function RequirementsTab({
  config,
  classes,
  userDescription,
  negotiationMessages,
}: {
  config: NegotiatedConfig | null
  classes: NegotiatedConfig['classes']
  userDescription: string
  negotiationMessages: Array<{ role: string; content: string }>
}) {
  const hints = config?.algorithm_hints
  const structuredRules = hints?.structured_rules || []
  const events = hints?.events || []
  const regions = hints?.regions || []
  const lines = hints?.lines || []
  const constraints = hints?.constraints || []
  const lastAssistantMsg = [...(negotiationMessages || [])].reverse().find((m) => m.role === 'assistant')?.content

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14, fontSize: 12.5 }}>
      <div style={{ padding: '12px 14px', borderRadius: 14, background: 'rgba(246, 248, 252, 0.92)', border: '1px solid rgba(24,32,48,0.08)' }}>
        <div className="fn-eyebrow" style={{ marginBottom: 5 }}>📝 阶段一录入的原始业务需求</div>
        <div style={{ color: 'var(--obsidian)', lineHeight: 1.65, whiteSpace: 'pre-wrap' }}>
          {userDescription?.trim() || '（未在阶段一填写文字描述，以左侧多轮协商结论为准）'}
        </div>
      </div>

      <div style={{ padding: '12px 14px', borderRadius: 14, background: 'rgba(246, 248, 252, 0.92)', border: '1px solid rgba(24,32,48,0.08)' }}>
        <div className="fn-eyebrow" style={{ marginBottom: 7 }}>👁️ 已确认的检测目标（模型负责看）</div>
        {classes.length > 0 ? (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {classes.map((c, idx) => (
              <span key={idx} className="badge badge-dark" style={{ padding: '4px 10px', fontSize: 12 }}>
                {c.display_name_zh || c.class_name}
                <span className="text-mono" style={{ opacity: 0.72, fontSize: 10.5 }}>({c.class_name})</span>
              </span>
            ))}
          </div>
        ) : (
          <div style={{ color: 'var(--gray-400)', fontSize: 12 }}>待确认检测目标</div>
        )}
      </div>

      {(structuredRules.length > 0 || events.length > 0 || regions.length > 0 || lines.length > 0 || constraints.length > 0) && (
        <div style={{ padding: '12px 14px', borderRadius: 14, background: 'rgba(55, 99, 192, 0.05)', border: '1px solid rgba(55, 99, 192, 0.16)', display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div className="fn-eyebrow" style={{ color: 'var(--cobalt)' }}>⚙️ 规则引擎与业务约束（代码负责算）</div>

          {structuredRules.length > 0 && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              {structuredRules.map((r, i) => (
                <div key={i} style={{ color: 'var(--obsidian)', lineHeight: 1.55 }}>
                  • <strong>{r.name || RULE_TYPE_LABELS[r.rule_type || ''] || r.rule_type}</strong>
                  {r.target_class && `（主体：${r.target_class}${r.required_class ? ` + ${r.required_class}` : ''}）`}
                  {r.spatial_relation && ` · ${SPATIAL_LABELS[r.spatial_relation] || r.spatial_relation}`}
                  {r.require_stationary && ` · 停稳 ${r.stationary_seconds ?? 3}s`}
                  {typeof r.duration_seconds === 'number' && ` · 持续 ${r.duration_seconds}s 告警`}
                  {typeof r.cooldown_seconds === 'number' && ` · 冷却 ${r.cooldown_seconds}s`}
                </div>
              ))}
            </div>
          )}

          {events.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, color: 'var(--gray-700)', marginBottom: 4, fontSize: 12 }}>触发事件</div>
              {events.map((e, i) => (
                <div key={i} style={{ color: 'var(--gray-600)', paddingLeft: 8, lineHeight: 1.6 }}>
                  • <strong>{e.name_zh || e.name}</strong>：{e.trigger || e.trigger_description || '满足规则条件即触发'}
                </div>
              ))}
            </div>
          )}

          {regions.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, color: 'var(--gray-700)', marginBottom: 4, fontSize: 12 }}>区域约束 (ROI)</div>
              {regions.map((r, i) => (
                <div key={i} style={{ color: 'var(--gray-600)', paddingLeft: 8, lineHeight: 1.6 }}>
                  • {r.label || r.name}：{r.purpose || '检测有效区域'}
                </div>
              ))}
            </div>
          )}

          {lines.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, color: 'var(--gray-700)', marginBottom: 4, fontSize: 12 }}>虚拟拌线</div>
              {lines.map((l, i) => (
                <div key={i} style={{ color: 'var(--gray-600)', paddingLeft: 8 }}>
                  • {l.name || `拌线 ${i + 1}`}（方向：{l.direction || 'both'}）
                </div>
              ))}
            </div>
          )}

          {constraints.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, color: 'var(--gray-700)', marginBottom: 4, fontSize: 12 }}>运行约束</div>
              {constraints.map((c, i) => (
                <div key={i} style={{ color: 'var(--gray-600)', paddingLeft: 8 }}>• {c}</div>
              ))}
            </div>
          )}
        </div>
      )}

      <div style={{ padding: '12px 14px', borderRadius: 14, background: 'rgba(246, 248, 252, 0.92)', border: '1px solid rgba(24,32,48,0.08)' }}>
        <div className="fn-eyebrow" style={{ marginBottom: 8 }}>🔧 算法能力与执行配置</div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {hints?.scenario_type && (
            <span className="badge badge-cobalt">
              场景：{SCENARIO_LABELS[hints.scenario_type] || hints.scenario_type}
            </span>
          )}
          <span className={`badge ${hints?.needs_tracking ? 'badge-volt' : ''}`} style={!hints?.needs_tracking ? { background: 'rgba(24,32,48,0.06)', color: 'var(--gray-500)' } : undefined}>
            目标跟踪：{hints?.needs_tracking ? '启用' : '未启用'}
          </span>
          <span className={`badge ${hints?.needs_ocr ? 'badge-volt' : ''}`} style={!hints?.needs_ocr ? { background: 'rgba(24,32,48,0.06)', color: 'var(--gray-500)' } : undefined}>
            OCR 读数：{hints?.needs_ocr ? '启用' : '未启用'}
          </span>
          {hints?.multi_model_needed && <span className="badge badge-volt">多模型串联</span>}
          {hints?.performance_hint && (
            <span className="badge" style={{ background: 'rgba(24,32,48,0.06)', color: 'var(--gray-600)' }}>
              时效：{hints.performance_hint}
            </span>
          )}
        </div>
        {hints?.suggested_pipeline_roles && hints.suggested_pipeline_roles.length > 0 && (
          <div style={{ marginTop: 8, fontSize: 11.5, color: 'var(--gray-500)' }}>
            推荐流水线角色：<span className="text-mono">{hints.suggested_pipeline_roles.join(' → ')}</span>
          </div>
        )}
      </div>

      {lastAssistantMsg && (
        <div style={{ padding: '12px 14px', borderRadius: 14, background: 'rgba(246, 248, 252, 0.72)', border: '1px solid rgba(24,32,48,0.06)' }}>
          <div className="fn-eyebrow" style={{ marginBottom: 5 }}>🤖 AI 协商结论记录</div>
          <div style={{ color: 'var(--gray-600)', fontSize: 12, lineHeight: 1.65, whiteSpace: 'pre-wrap' }}>
            {lastAssistantMsg}
          </div>
        </div>
      )}
    </div>
  )
}

function PreviewTab({
  previewModeUsed,
  images,
  loading,
  error,
  note,
  confThreshold,
  iouThreshold,
  engineUsed,
  perClassCounts,
  missingClasses,
  suggestions,
  classZhMap,
  hasClasses,
  labelingRoute,
  onRunVlm,
  onRunDetector,
  onSwitchManualSeed,
}: {
  previewModeUsed: 'vlm' | 'detector'
  images: PreviewImage[]
  loading: boolean
  error: string | null
  note: string | null
  confThreshold: number
  iouThreshold: number
  engineUsed: string | null
  perClassCounts: Record<string, number>
  missingClasses: string[]
  suggestions: string[]
  classZhMap: Record<string, string>
  hasClasses: boolean
  labelingRoute: 'auto' | 'manual_seed'
  onRunVlm: () => void
  onRunDetector: () => void
  onSwitchManualSeed: () => void
}) {
  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '44px 20px', color: 'var(--gray-500)', fontSize: 13 }}>
        <div className="spinner" style={{ margin: '0 auto 12px' }} />
        <div>正在由云端 VLM 结合你的目标与业务规则看图预演...</div>
        <div style={{ fontSize: 11.5, color: 'var(--gray-400)', marginTop: 4 }}>VLM 会逐张分析画面目标并模拟当前规则是否触发告警</div>
      </div>
    )
  }

  if (error) {
    return (
      <div style={{ textAlign: 'center', padding: '32px 20px' }}>
        <div style={{ padding: '12px 14px', borderRadius: 12, background: 'rgba(229,83,61,0.08)', border: '1px solid rgba(229,83,61,0.24)', color: '#c23925', fontSize: 12.5, marginBottom: 14 }}>
          {error}
        </div>
        <div style={{ display: 'flex', justifyContent: 'center', gap: 8 }}>
          <button className="btn btn-cobalt btn-sm" onClick={onRunVlm} disabled={!hasClasses}>
            重试 VLM 方案预演
          </button>
          <button className="btn btn-secondary btn-sm" onClick={onRunDetector} disabled={!hasClasses}>
            改用本地模型试检
          </button>
        </div>
      </div>
    )
  }

  if (images.length === 0) {
    return (
      <div style={{ textAlign: 'center', padding: '34px 20px' }}>
        <div className="badge badge-volt" style={{ marginBottom: 10 }}>阶段二专属 · 核对方案大方向</div>
        <div style={{ fontSize: 14, fontWeight: 700, color: 'var(--obsidian)', marginBottom: 6 }}>
          🤖 VLM 语义方案预演（按规则看图审校）
        </div>
        <div style={{ fontSize: 12, color: 'var(--gray-500)', marginBottom: 18, lineHeight: 1.65 }}>
          由云端多模态 <strong>VLM</strong> 真实看 1~2 张样图，标出画面里的目标并按你刚对齐的规则推演
          <strong>「是否会触发告警 / 会不会误报」</strong>，用来确认大体方案方向没错。<br />
          进入下一阶段「能力草案」后，再用本地基础模型试打标决定走自动打标还是手标种子训练。
        </div>
        <div style={{ display: 'flex', justifyContent: 'center', gap: 8, flexWrap: 'wrap' }}>
          <button className="btn btn-cobalt btn-sm" onClick={onRunVlm} disabled={!hasClasses}>
            {hasClasses ? '🤖 立即运行 VLM 方案预演' : '请先在左侧生成检测配置'}
          </button>
          <button className="btn btn-secondary btn-sm" onClick={onRunDetector} disabled={!hasClasses}>
            改用本地基础模型试检
          </button>
        </div>
      </div>
    )
  }

  const totalDet = images.reduce((sum, im) => sum + (im.detection_count || 0), 0)
  const classEntries = Object.entries(perClassCounts)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Top Telemetry */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <span className="badge badge-dark">
            {previewModeUsed === 'vlm' ? `🤖 VLM 方案预演 · ${engineUsed || 'vlm'}` : `🎯 本地模型 · ${engineUsed || 'yoloe'}`}
          </span>
          <span className="badge badge-cobalt">已预演 {images.length} 张</span>
          <span className={`badge ${totalDet > 0 ? 'badge-volt' : 'badge-red'}`}>定位目标 {totalDet} 个</span>
          {previewModeUsed === 'detector' && (
            <span className="text-caption text-mono">conf ≥ {confThreshold.toFixed(2)} · IoU {iouThreshold.toFixed(2)}</span>
          )}
        </div>
        <div style={{ display: 'flex', gap: 6 }}>
          <button className="btn btn-cobalt btn-sm" onClick={onRunVlm}>
            重跑 VLM 预演
          </button>
          <button className="btn btn-secondary btn-sm" onClick={onRunDetector}>
            本地模型试检
          </button>
        </div>
      </div>

      {/* Per-class hit summary */}
      {classEntries.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {classEntries.map(([cname, cnt]) => (
            <span
              key={cname}
              className={`badge ${cnt > 0 ? 'badge-green' : 'badge-red'}`}
              style={{ fontSize: 11 }}
            >
              {classZhMap[cname] || cname}：{cnt > 0 ? `${cnt} 个 ✓` : '未出现 / 未检出'}
            </span>
          ))}
        </div>
      )}

      {/* Guidance / Risks */}
      {suggestions.length > 0 && (
        <div
          style={{
            padding: '11px 13px',
            borderRadius: 12,
            background: previewModeUsed === 'vlm' ? 'rgba(55, 99, 192, 0.07)' : 'rgba(245, 158, 11, 0.09)',
            border: previewModeUsed === 'vlm' ? '1px solid rgba(55, 99, 192, 0.22)' : '1px solid rgba(245, 158, 11, 0.28)',
            fontSize: 12,
            color: previewModeUsed === 'vlm' ? '#244896' : '#78350f',
            lineHeight: 1.6,
          }}
        >
          {suggestions.map((s, i) => (
            <div key={i}>• {s}</div>
          ))}
          {previewModeUsed === 'detector' && missingClasses.length > 0 && (
            <div style={{ marginTop: 8 }}>
              <button
                className={`btn btn-sm ${labelingRoute === 'manual_seed' ? 'btn-volt' : 'btn-cobalt'}`}
                onClick={onSwitchManualSeed}
              >
                {labelingRoute === 'manual_seed'
                  ? '✓ 已选「手标 10~20 张种子滚雪球」路线'
                  : '工业专有件推荐：切「手标种子滚雪球」路线'}
              </button>
            </div>
          )}
        </div>
      )}

      {note && (
        <div style={{ padding: '9px 12px', borderRadius: 10, background: 'rgba(245,158,11,0.1)', border: '1px solid rgba(245,158,11,0.28)', fontSize: 12, color: '#92400e' }}>
          ℹ️ {note}
        </div>
      )}

      {images.map((img, idx) => {
        const verdictColor =
          img.rule_verdict === 'trigger_alert'
            ? { bg: 'rgba(229,83,61,0.12)', text: '#c23925', border: 'rgba(229,83,61,0.28)', icon: '🚨' }
            : img.rule_verdict === 'normal'
              ? { bg: 'rgba(14,159,110,0.11)', text: '#0b7a54', border: 'rgba(14,159,110,0.28)', icon: '✅' }
              : { bg: 'rgba(24,32,48,0.06)', text: '#454d5c', border: 'rgba(24,32,48,0.12)', icon: '⚪' }

        return (
          <div
            key={idx}
            style={{
              borderRadius: 14,
              border: '1px solid rgba(24, 32, 48, 0.10)',
              overflow: 'hidden',
              background: '#fff',
            }}
          >
            <div className="fn-viewport-dark" style={{ borderRadius: 0 }}>
              <img
                src={`data:image/jpeg;base64,${img.image_base64}`}
                alt={img.image_name}
                style={{ width: '100%', maxHeight: 340, objectFit: 'contain', display: 'block' }}
              />
            </div>
            <div style={{ padding: '12px 14px', background: 'rgba(246, 248, 252, 0.92)', fontSize: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap' }}>
                <span style={{ fontWeight: 700, color: 'var(--obsidian)' }}>{img.image_name}</span>
                {img.rule_verdict_label_zh ? (
                  <span
                    style={{
                      padding: '3px 10px',
                      borderRadius: 999,
                      fontSize: 11,
                      fontWeight: 700,
                      background: verdictColor.bg,
                      color: verdictColor.text,
                      border: `1px solid ${verdictColor.border}`,
                    }}
                  >
                    {verdictColor.icon} {img.rule_verdict_label_zh}
                  </span>
                ) : (
                  <span className={`badge ${img.detection_count > 0 ? 'badge-green' : 'badge-red'}`} style={{ fontSize: 10.5 }}>
                    {img.detection_count > 0 ? `检出 ${img.detection_count} 个` : '未检出有效目标'}
                  </span>
                )}
              </div>

              {img.scene_summary_zh && (
                <div style={{ color: 'var(--obsidian)', lineHeight: 1.55 }}>
                  <strong>画面识别：</strong>{img.scene_summary_zh}
                </div>
              )}

              {img.rule_analysis_zh && (
                <div style={{ color: 'var(--gray-600)', lineHeight: 1.55 }}>
                  <strong>规则推演：</strong>{img.rule_analysis_zh}
                </div>
              )}

              {img.scheme_risk_zh && (
                <div style={{ padding: '6px 10px', borderRadius: 8, background: 'rgba(245,158,11,0.1)', color: '#92400e', fontSize: 11.5 }}>
                  ⚠️ 样图/方案提醒：{img.scheme_risk_zh}
                </div>
              )}

              {img.detections.length > 0 && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {img.detections.map((d, di) => (
                    <span
                      key={di}
                      className="badge badge-cobalt"
                      style={{ fontSize: 11 }}
                      title={d.reason_zh || undefined}
                    >
                      {d.label_zh || classZhMap[d.class_name] || d.class_name} · {(d.confidence * 100).toFixed(0)}%
                      {d.reason_zh ? `（${d.reason_zh}）` : ''}
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
