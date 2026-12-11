import { useEffect, useMemo, useState } from 'react'
import {
  algorithmApi,
  type AlgorithmPlanLine,
  type AlgorithmPlanRecord,
  type AlgorithmPlanRegion,
  type AlgorithmPlanRule,
  type RuleOperatorCatalog,
  type RuntimeCapability,
} from '../api/backend'
import RegionLineCanvas from './RegionLineCanvas'

interface SampleBox {
  bbox_xywhn: [number, number, number, number]
  class_name: string
  confidence?: number
}

interface RuleBlueprintEditorProps {
  taskId: string
  planRecord: AlgorithmPlanRecord
  runtimeCapability: RuntimeCapability
  sampleImageSrc?: string | null
  sampleBoxes?: SampleBox[]
  onPlanUpdated: (updated: AlgorithmPlanRecord) => void
  onDraftChange?: (draft: {
    rules: AlgorithmPlanRule[]
    regions: AlgorithmPlanRegion[]
    lines: AlgorithmPlanLine[]
  }) => void
}

const DEFAULT_OPERATOR_LABELS: Record<string, string> = {
  region_enter: '进入区域告警',
  region_exit: '离开区域告警',
  region_presence_duration: '区域持续停留/占用',
  cross_region_transition: '跨区域转移',
  line_crossing: '越线检测与双向计数',
  region_count_threshold: '区域数量超限/离岗',
  co_occurrence_absence: '目标配对/缺失（穿戴/插枪/三角木）',
  object_stationary: '目标停稳/静止判定',
  object_proximity: '两类目标安全距离',
  ocr_or_code_match: '文字/编号/编码校验（OCR）',
  custom_python_rule: '自定义 Python 沙箱规则',
}

const DEFAULT_SPATIAL_LABELS: Record<string, string> = {
  overlap: '重叠/插入（如加油枪插入仓口）',
  inside: '位于内部',
  above: '位于上方（如安全帽在头部上方）',
  near: '邻近（距离小于阈值）',
  flanking_both_sides: '前后/左右两侧成对放置（如轮胎前后三角木）',
}

const DEFAULT_COMP_LABELS: Record<string, string> = {
  '>=': '大于等于 (>=)',
  '>': '大于 (>)',
  '<=': '小于等于 (<=)',
  '<': '小于 (<)',
  '==': '等于 (==)',
}

const DEFAULT_OCR_LABELS: Record<string, string> = {
  regex: '正则匹配',
  whitelist: '白名单校验',
  blacklist: '黑名单拦截',
  equals: '精确等于',
  contains: '包含关键字',
}

const DEFAULT_DIR_LABELS: Record<string, string> = {
  both: '双向任意跨越',
  in: '正向跨入 (in)',
  out: '反向跨出 (out)',
}

const DEFAULT_CUSTOM_CODE = `def evaluate_custom(tracks, regions, frame_meta):
    # tracks: 当前帧活跃跟踪目标列表，每项含 track_id, class_name, bbox_xywhn, stationary_duration_ms, regions_inside, ocr_text
    # 返回命中的事件列表，每项为 {"track_id": ..., "class_name": ..., "payload": {...}}
    events = []
    return events
`

export default function RuleBlueprintEditor({
  taskId,
  planRecord,
  runtimeCapability,
  sampleImageSrc,
  sampleBoxes = [],
  onPlanUpdated,
  onDraftChange,
}: RuleBlueprintEditorProps) {
  const draft = planRecord.algorithm_plan
  const pipeline = planRecord.pipeline_config

  const initialRules = useMemo<AlgorithmPlanRule[]>(() => {
    if (draft.rules && draft.rules.length > 0) return draft.rules
    if (pipeline?.rules && pipeline.rules.length > 0) return pipeline.rules
    return []
  }, [draft.rules, pipeline?.rules])

  const [catalog, setCatalog] = useState<RuleOperatorCatalog | null>(null)
  const [rules, setRules] = useState<AlgorithmPlanRule[]>(initialRules)
  const [regions, setRegions] = useState<AlgorithmPlanRegion[]>(draft.regions ?? [])
  const [lines, setLines] = useState<AlgorithmPlanLine[]>(draft.lines ?? pipeline?.lines ?? [])
  const [dirty, setDirty] = useState(false)
  const [saving, setSaving] = useState(false)
  const [saveMsg, setSaveMsg] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [sandboxRunning, setSandboxRunning] = useState(false)
  const [sandboxError, setSandboxError] = useState<string | null>(null)
  const [sandboxEvents, setSandboxEvents] = useState<Array<{
    event_code: string
    rule_id: string
    rule_type?: string
    track_id?: string | null
    class_name?: string | null
    region_id?: string | null
    payload?: Record<string, unknown>
  }> | null>(null)
  const [showPipelineJson, setShowPipelineJson] = useState(false)

  // 当后端重新生成/修订/回滚方案时同步状态
  useEffect(() => {
    setRules(initialRules)
    setRegions(draft.regions ?? [])
    setLines(draft.lines ?? pipeline?.lines ?? [])
    setDirty(false)
  }, [initialRules, draft.regions, draft.lines, pipeline?.lines])

  useEffect(() => {
    onDraftChange?.({ rules, regions, lines })
  }, [rules, regions, lines, onDraftChange])

  useEffect(() => {
    algorithmApi.getRuleOperators().then(setCatalog).catch(() => {})
  }, [])

  const targetClassOptions = useMemo(() => {
    const map = new Map<string, string>()
    for (const t of draft.targets ?? []) {
      if (t.class_name) {
        map.set(t.class_name, t.display_name_zh ? `${t.display_name_zh} (${t.class_name})` : t.class_name)
      }
    }
    return Array.from(map.entries())
  }, [draft.targets])

  const operatorLabels = useMemo(() => {
    if (!catalog) return DEFAULT_OPERATOR_LABELS
    const m: Record<string, string> = { ...DEFAULT_OPERATOR_LABELS }
    for (const op of catalog.operators) {
      m[op.rule_type] = op.label_zh
    }
    return m
  }, [catalog])

  const spatialLabels = catalog?.spatial_relations ?? DEFAULT_SPATIAL_LABELS
  const compLabels = catalog?.comparison_operators ?? DEFAULT_COMP_LABELS
  const ocrLabels = catalog?.ocr_match_modes ?? DEFAULT_OCR_LABELS
  const dirLabels = catalog?.directions ?? DEFAULT_DIR_LABELS

  const steps = useMemo(() => {
    if (draft.implementation_steps_zh && draft.implementation_steps_zh.length > 0) {
      return draft.implementation_steps_zh
    }
    const targetText = (draft.targets ?? []).map((t) => t.display_name_zh || t.class_name).join('、') || '业务目标'
    return [
      { step: '1', title: '视觉模型检测', detail: `实时识别画面中的「${targetText}」并输出目标框。` },
      { step: '2', title: '区域/拌线定位', detail: regions.length > 0 || lines.length > 0 ? `应用 ${regions.length} 个区域与 ${lines.length} 条拌线进行空间限定。` : '默认作用于全画面，可在下方画布划定多边形区域或拌线。' },
      { step: '3', title: '规则与代码计算', detail: rules.length > 0 ? `执行 ${rules.length} 条业务规则（配对、停稳、计数、编码或自定义脚本）。` : '按检测结果输出事件。' },
      { step: '4', title: '防抖与告警输出', detail: '经连续帧防抖与告警冷却去重后，输出结构化 JSON 事件。' },
    ]
  }, [draft.implementation_steps_zh, draft.targets, regions.length, lines.length, rules.length])

  const updateRule = (idx: number, patch: Partial<AlgorithmPlanRule>) => {
    setRules((prev) => prev.map((r, i) => (i === idx ? { ...r, ...patch } : r)))
    setDirty(true)
    setSaveMsg(null)
  }

  const removeRule = (idx: number) => {
    setRules((prev) => prev.filter((_, i) => i !== idx))
    setDirty(true)
    setSaveMsg(null)
  }

  const addRuleTemplate = (kind: 'blank' | 'wheel_chock' | 'nozzle_compartment') => {
    const idSuffix = Date.now().toString(36).slice(-4)
    const defaultTarget = draft.targets?.[0]?.class_name || 'target'
    let next: AlgorithmPlanRule
    if (kind === 'wheel_chock') {
      next = {
        rule_id: `rule_chock_${idSuffix}`,
        rule_type: 'co_occurrence_absence',
        event_code: 'missing_wheel_chock',
        name: '车辆停稳后轮胎前后缺少三角木告警',
        target_class: draft.targets?.find((t) => /tire|wheel/i.test(t.class_name))?.class_name || 'tire',
        required_class: draft.targets?.find((t) => /chock|wedge/i.test(t.class_name))?.class_name || 'wheel_chock',
        spatial_relation: 'flanking_both_sides',
        trigger_when: 'absent',
        min_count: 2,
        max_distance_norm: 0.25,
        require_stationary: true,
        stationary_seconds: 3,
        duration_seconds: 3,
        min_consecutive_frames: 2,
        cooldown_seconds: 30,
      }
    } else if (kind === 'nozzle_compartment') {
      next = {
        rule_id: `rule_nozzle_${idSuffix}`,
        rule_type: 'co_occurrence_absence',
        event_code: 'nozzle_inserted_confirmed',
        name: '加油枪正常插入仓位确认',
        target_class: draft.targets?.find((t) => /nozzle|arm|gun/i.test(t.class_name))?.class_name || 'fuel_nozzle',
        required_class: draft.targets?.find((t) => /compart|hatch|tank/i.test(t.class_name))?.class_name || 'tank_compartment',
        spatial_relation: 'overlap',
        trigger_when: 'present',
        min_count: 1,
        min_iou: 0.02,
        duration_seconds: 2,
        min_consecutive_frames: 2,
        cooldown_seconds: 15,
      }
    } else {
      next = {
        rule_id: `rule_${idSuffix}`,
        rule_type: 'region_presence_duration',
        event_code: `event_${idSuffix}`,
        name: '新增业务规则',
        target_class: defaultTarget,
        region_id: regions[0]?.region_id || '',
        duration_seconds: 3,
        min_consecutive_frames: 1,
        cooldown_seconds: 15,
      }
    }
    setRules((prev) => [...prev, next])
    setDirty(true)
    setSaveMsg(null)
  }

  const handleSaveRules = async () => {
    setSaving(true)
    setSaveError(null)
    setSaveMsg(null)
    try {
      const updated = await algorithmApi.updatePlanRules(taskId, {
        rules,
        regions,
        lines,
        runtime_capability: runtimeCapability,
      })
      onPlanUpdated(updated)
      setDirty(false)
      setSaveMsg('已保存规则与区域配置，并重新编译 pipeline.json！')
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : '保存规则失败')
    } finally {
      setSaving(false)
    }
  }

  const handleRunSandbox = async () => {
    setSandboxRunning(true)
    setSandboxError(null)
    try {
      // 优先使用试打标检出的真实框；若尚未试打标，自动构造贴合当前目标与区域的演练样本框
      const boxes: Array<{ bbox_xywhn: [number, number, number, number]; class_name: string; conf?: number }> =
        sampleBoxes.length > 0
          ? sampleBoxes.map((b) => ({
              bbox_xywhn: b.bbox_xywhn,
              class_name: b.class_name,
              conf: b.confidence ?? 0.9,
            }))
          : [
              {
                class_name: rules[0]?.target_class || draft.targets?.[0]?.class_name || 'target',
                bbox_xywhn: regions[0]?.bbox_xywhn
                  ? [regions[0].bbox_xywhn[0], regions[0].bbox_xywhn[1], 0.14, 0.18]
                  : [0.5, 0.5, 0.14, 0.18],
                conf: 0.92,
              },
            ]

      const res = await algorithmApi.preview(taskId, {
        region_overrides: regions,
        line_overrides: lines,
        rule_overrides: rules,
        sample_boxes: boxes,
      })
      setSandboxEvents(res.events || [])
    } catch (e) {
      setSandboxError(e instanceof Error ? e.message : '规则沙箱推演失败')
    } finally {
      setSandboxRunning(false)
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16, marginBottom: 24 }}>
      {/* 1. 4 步大白话算法实现蓝图 */}
      <div className="card-section" style={{ marginBottom: 0, border: '1px solid rgba(10,114,239,0.2)', background: 'linear-gradient(180deg, rgba(10,114,239,0.04) 0%, #fff 100%)' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
          <div>
            <h3 className="text-heading-sm" style={{ marginBottom: 4 }}>算法落地蓝图（一眼看懂如何实现）</h3>
            <p style={{ fontSize: 12, color: 'var(--gray-500)', margin: 0 }}>
              拆分为「视觉模型看物体」与「规则/代码算业务」，每一条规则均会编译进最终可部署的算法包。
            </p>
          </div>
          {pipeline?.rule_engine_version && (
            <span className="badge badge-blue">Rule Engine {pipeline.rule_engine_version}</span>
          )}
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 10 }}>
          {steps.map((s) => (
            <div
              key={s.step}
              style={{
                padding: '12px 14px',
                borderRadius: 10,
                background: '#fff',
                border: '1px solid var(--gray-100)',
                boxShadow: 'var(--shadow-ring)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                <span
                  style={{
                    width: 22,
                    height: 22,
                    borderRadius: '50%',
                    background: 'var(--develop-blue)',
                    color: '#fff',
                    fontSize: 11,
                    fontWeight: 700,
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    flexShrink: 0,
                  }}
                >
                  {s.step}
                </span>
                <strong style={{ fontSize: 13, color: 'var(--gray-900)' }}>{s.title}</strong>
              </div>
              <div style={{ fontSize: 12, color: 'var(--gray-600)', lineHeight: 1.6 }}>{s.detail}</div>
            </div>
          ))}
        </div>
      </div>

      {/* 2. 多边形 ROI & 虚拟拌线画布 */}
      <RegionLineCanvas
        imageSrc={sampleImageSrc}
        regions={regions}
        lines={lines}
        previewBoxes={sampleBoxes}
        onChangeRegions={(next) => {
          setRegions(next)
          setDirty(true)
          setSaveMsg(null)
        }}
        onChangeLines={(next) => {
          setLines(next)
          setDirty(true)
          setSaveMsg(null)
        }}
      />

      {/* 3. 可编辑大白话规则卡片列表 */}
      <div className="card-section" style={{ marginBottom: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
          <div>
            <h3 className="text-heading-sm" style={{ marginBottom: 4 }}>业务规则编排与参数微调（支持 11 类算子）</h3>
            <p style={{ fontSize: 12, color: 'var(--gray-500)', margin: 0 }}>
              修改阈值、停稳秒数、配对关系、区域/拌线或自定义 Python 脚本后，点击「保存并重新编译」立即生效，无需重跑 AI 规划。
            </p>
          </div>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button className="btn btn-secondary" onClick={() => addRuleTemplate('wheel_chock')} style={{ padding: '6px 10px', fontSize: 12 }}>
              + 油库三角木规则
            </button>
            <button className="btn btn-secondary" onClick={() => addRuleTemplate('nozzle_compartment')} style={{ padding: '6px 10px', fontSize: 12 }}>
              + 油库插枪仓位规则
            </button>
            <button className="btn btn-secondary" onClick={() => addRuleTemplate('blank')} style={{ padding: '6px 10px', fontSize: 12 }}>
              + 新增规则
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {rules.map((rule, idx) => (
            <div
              key={rule.rule_id || idx}
              style={{
                padding: 14,
                borderRadius: 10,
                background: 'var(--gray-50)',
                border: '1px solid var(--gray-200)',
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <span className="badge badge-blue">#{idx + 1} {operatorLabels[rule.rule_type] || rule.rule_type}</span>
                  <input
                    type="text"
                    className="input"
                    value={rule.name || ''}
                    onChange={(e) => updateRule(idx, { name: e.target.value })}
                    placeholder="规则中文名"
                    style={{ width: 220, padding: '4px 8px', fontSize: 12, fontWeight: 600 }}
                  />
                  <input
                    type="text"
                    className="input text-mono"
                    value={rule.event_code || ''}
                    onChange={(e) => updateRule(idx, { event_code: e.target.value })}
                    placeholder="event_code"
                    style={{ width: 170, padding: '4px 8px', fontSize: 11 }}
                  />
                </div>
                <button
                  onClick={() => removeRule(idx)}
                  style={{ border: 'none', background: 'transparent', color: 'var(--ship-red)', fontSize: 12, cursor: 'pointer' }}
                >
                  删除规则
                </button>
              </div>

              {rule.description_zh && (
                <div style={{ marginBottom: 10, padding: '7px 10px', borderRadius: 6, background: '#fff', fontSize: 12, color: 'var(--gray-700)', borderLeft: '3px solid var(--develop-blue)' }}>
                  {rule.description_zh}
                </div>
              )}

              {/* 核心参数编辑网格 */}
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))', gap: 8 }}>
                <div>
                  <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>规则算子</label>
                  <select
                    className="input"
                    value={rule.rule_type}
                    onChange={(e) => {
                      const nextType = e.target.value
                      const patch: Partial<AlgorithmPlanRule> = { rule_type: nextType }
                      if (nextType === 'custom_python_rule' && !rule.code) {
                        patch.code = DEFAULT_CUSTOM_CODE
                      }
                      if (nextType === 'co_occurrence_absence' && !rule.spatial_relation) {
                        patch.spatial_relation = 'near'
                        patch.trigger_when = 'absent'
                      }
                      if (nextType === 'region_count_threshold' && !rule.operator) {
                        patch.operator = '>='
                        patch.threshold = 1
                      }
                      updateRule(idx, patch)
                    }}
                    style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                  >
                    {Object.entries(operatorLabels).map(([k, label]) => (
                      <option key={k} value={k}>{label}</option>
                    ))}
                  </select>
                </div>

                {rule.rule_type !== 'custom_python_rule' && (
                  <div>
                    <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>主体检测目标</label>
                    <input
                      list={`targets-list-${taskId}`}
                      className="input"
                      value={rule.target_class || ''}
                      onChange={(e) => updateRule(idx, { target_class: e.target.value })}
                      placeholder="如 tire / fuel_nozzle"
                      style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                    />
                  </div>
                )}

                {rule.rule_type === 'co_occurrence_absence' && (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>伴随配对目标</label>
                      <input
                        list={`targets-list-${taskId}`}
                        className="input"
                        value={rule.required_class || ''}
                        onChange={(e) => updateRule(idx, { required_class: e.target.value })}
                        placeholder="如 wheel_chock / tank_compartment"
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>空间位置关系</label>
                      <select
                        className="input"
                        value={rule.spatial_relation || 'near'}
                        onChange={(e) => updateRule(idx, { spatial_relation: e.target.value as AlgorithmPlanRule['spatial_relation'] })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        {Object.entries(spatialLabels).map(([k, label]) => (
                          <option key={k} value={k}>{label}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>触发方向</label>
                      <select
                        className="input"
                        value={rule.trigger_when || 'absent'}
                        onChange={(e) => updateRule(idx, { trigger_when: e.target.value as 'absent' | 'present' })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        <option value="absent">缺少时告警 (absent)</option>
                        <option value="present">到位/存在时触发 (present)</option>
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>最大匹配距离 (0~1)</label>
                      <input
                        type="number"
                        step="0.02"
                        min="0.02"
                        max="1"
                        className="input"
                        value={rule.max_distance_norm ?? 0.25}
                        onChange={(e) => updateRule(idx, { max_distance_norm: Number(e.target.value) })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                  </>
                )}

                {rule.rule_type === 'object_proximity' && (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>另一类目标</label>
                      <input
                        list={`targets-list-${taskId}`}
                        className="input"
                        value={rule.secondary_class || ''}
                        onChange={(e) => updateRule(idx, { secondary_class: e.target.value })}
                        placeholder="如 vehicle / forklift"
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>安全距离阈值 (0~1)</label>
                      <input
                        type="number"
                        step="0.02"
                        min="0.02"
                        max="1"
                        className="input"
                        value={rule.max_distance_norm ?? 0.18}
                        onChange={(e) => updateRule(idx, { max_distance_norm: Number(e.target.value) })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                  </>
                )}

                {rule.rule_type === 'region_count_threshold' && (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>数量比较条件</label>
                      <select
                        className="input"
                        value={rule.operator || '>='}
                        onChange={(e) => updateRule(idx, { operator: e.target.value as AlgorithmPlanRule['operator'] })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        {Object.entries(compLabels).map(([k, label]) => (
                          <option key={k} value={k}>{label}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>目标数量阈值</label>
                      <input
                        type="number"
                        min="0"
                        className="input"
                        value={rule.threshold ?? 1}
                        onChange={(e) => updateRule(idx, { threshold: Number(e.target.value) })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                  </>
                )}

                {rule.rule_type === 'line_crossing' && (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>关联拌线</label>
                      <select
                        className="input"
                        value={rule.line_id || ''}
                        onChange={(e) => updateRule(idx, { line_id: e.target.value })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        <option value="">-- 请选择拌线 --</option>
                        {lines.map((ln) => (
                          <option key={ln.line_id} value={ln.line_id}>{ln.name} ({ln.line_id})</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>越线方向</label>
                      <select
                        className="input"
                        value={rule.direction || 'both'}
                        onChange={(e) => updateRule(idx, { direction: e.target.value as 'in' | 'out' | 'both' })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        {Object.entries(dirLabels).map(([k, label]) => (
                          <option key={k} value={k}>{label}</option>
                        ))}
                      </select>
                    </div>
                  </>
                )}

                {rule.rule_type === 'ocr_or_code_match' && (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>校验方式</label>
                      <select
                        className="input"
                        value={rule.match_mode || 'regex'}
                        onChange={(e) => updateRule(idx, { match_mode: e.target.value as AlgorithmPlanRule['match_mode'] })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        {Object.entries(ocrLabels).map(([k, label]) => (
                          <option key={k} value={k}>{label}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>
                        {rule.match_mode === 'whitelist' || rule.match_mode === 'blacklist' ? '编码列表（逗号分隔）' : '正则/匹配内容'}
                      </label>
                      {rule.match_mode === 'whitelist' || rule.match_mode === 'blacklist' ? (
                        <input
                          type="text"
                          className="input"
                          value={(rule.values || []).join(',')}
                          onChange={(e) => updateRule(idx, { values: e.target.value.split(',').map((s) => s.trim()).filter(Boolean) })}
                          placeholder="如 1#仓,2#仓,3#仓"
                          style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                        />
                      ) : (
                        <input
                          type="text"
                          className="input text-mono"
                          value={rule.pattern || ''}
                          onChange={(e) => updateRule(idx, { pattern: e.target.value })}
                          placeholder="如 ^[A-Z0-9#]{1,8}$"
                          style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                        />
                      )}
                    </div>
                  </>
                )}

                {rule.rule_type === 'cross_region_transition' ? (
                  <>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>起始区域</label>
                      <select
                        className="input"
                        value={rule.from_region_id || ''}
                        onChange={(e) => updateRule(idx, { from_region_id: e.target.value })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        <option value="">-- 选择起点区域 --</option>
                        {regions.map((r) => (
                          <option key={r.region_id} value={r.region_id}>{r.name} ({r.region_id})</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>进入区域</label>
                      <select
                        className="input"
                        value={rule.to_region_id || ''}
                        onChange={(e) => updateRule(idx, { to_region_id: e.target.value })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      >
                        <option value="">-- 选择终点区域 --</option>
                        {regions.map((r) => (
                          <option key={r.region_id} value={r.region_id}>{r.name} ({r.region_id})</option>
                        ))}
                      </select>
                    </div>
                  </>
                ) : rule.rule_type !== 'line_crossing' && rule.rule_type !== 'custom_python_rule' ? (
                  <div>
                    <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>限定区域（可选）</label>
                    <select
                      className="input"
                      value={rule.region_id || ''}
                      onChange={(e) => updateRule(idx, { region_id: e.target.value || null })}
                      style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                    >
                      <option value="">全画面生效</option>
                      {regions.map((r) => (
                        <option key={r.region_id} value={r.region_id}>{r.name} ({r.region_id})</option>
                      ))}
                    </select>
                  </div>
                ) : null}

                {rule.rule_type !== 'region_enter' &&
                  rule.rule_type !== 'region_exit' &&
                  rule.rule_type !== 'cross_region_transition' &&
                  rule.rule_type !== 'line_crossing' &&
                  rule.rule_type !== 'custom_python_rule' && (
                    <div>
                      <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>持续触发秒数</label>
                      <input
                        type="number"
                        min="0"
                        className="input"
                        value={rule.duration_seconds ?? 0}
                        onChange={(e) => updateRule(idx, { duration_seconds: Number(e.target.value) })}
                        style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                      />
                    </div>
                  )}

                <div>
                  <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>连续帧防抖（帧）</label>
                  <input
                    type="number"
                    min="1"
                    className="input"
                    value={rule.min_consecutive_frames ?? 1}
                    onChange={(e) => updateRule(idx, { min_consecutive_frames: Math.max(1, Number(e.target.value)) })}
                    style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                  />
                </div>

                <div>
                  <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 3 }}>告警冷却（秒）</label>
                  <input
                    type="number"
                    min="0"
                    className="input"
                    value={rule.cooldown_seconds ?? 0}
                    onChange={(e) => updateRule(idx, { cooldown_seconds: Math.max(0, Number(e.target.value)) })}
                    style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
                  />
                </div>
              </div>

              {/* 停稳前置条件（配对/停留类规则专用） */}
              {(rule.rule_type === 'co_occurrence_absence' || rule.rule_type === 'region_presence_duration') && (
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 10, fontSize: 12, color: 'var(--gray-700)' }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={Boolean(rule.require_stationary)}
                      onChange={(e) => updateRule(idx, { require_stationary: e.target.checked })}
                    />
                    要求目标先「停稳/静止」再判定（防行驶中误报）
                  </label>
                  {rule.require_stationary && (
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      停稳阈值：
                      <input
                        type="number"
                        min="1"
                        className="input"
                        value={rule.stationary_seconds ?? 3}
                        onChange={(e) => updateRule(idx, { stationary_seconds: Math.max(1, Number(e.target.value)) })}
                        style={{ width: 64, padding: '3px 6px', fontSize: 12 }}
                      />
                      秒
                    </span>
                  )}
                </div>
              )}

              {/* 自定义 Python 沙箱脚本编辑器 */}
              {rule.rule_type === 'custom_python_rule' && (
                <div style={{ marginTop: 10 }}>
                  <div style={{ fontSize: 11, color: 'var(--gray-500)', marginBottom: 4 }}>
                    受限 AST 安全沙箱脚本（禁止 import 与文件/网络调用，必须定义 <code>def evaluate_custom(tracks, regions, frame_meta):</code>）
                  </div>
                  <textarea
                    className="input text-mono"
                    value={rule.code || DEFAULT_CUSTOM_CODE}
                    onChange={(e) => updateRule(idx, { code: e.target.value })}
                    rows={7}
                    style={{ width: '100%', fontSize: 12, lineHeight: 1.5, background: '#0f172a', color: '#e2e8f0', padding: 10 }}
                  />
                </div>
              )}
            </div>
          ))}

          {rules.length === 0 && (
            <div style={{ padding: 16, borderRadius: 8, background: 'var(--gray-50)', fontSize: 12, color: 'var(--gray-500)', textAlign: 'center' }}>
              当前暂无规则，点击右上角模板或「+ 新增规则」添加。
            </div>
          )}
        </div>

        <datalist id={`targets-list-${taskId}`}>
          {targetClassOptions.map(([cls, label]) => (
            <option key={cls} value={cls}>{label}</option>
          ))}
        </datalist>

        {/* 操作区：保存编译 + 规则沙箱推演 + pipeline.json 折叠预览 */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', marginTop: 14 }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className="btn btn-primary"
              onClick={handleSaveRules}
              disabled={saving}
              style={{ padding: '8px 16px', fontSize: 12 }}
            >
              {saving ? '编译保存中...' : dirty ? '保存修改并重新编译 *' : '保存并重新编译'}
            </button>
            <button
              className="btn btn-secondary"
              onClick={handleRunSandbox}
              disabled={sandboxRunning || rules.length === 0}
              style={{ padding: '8px 14px', fontSize: 12 }}
            >
              {sandboxRunning ? '规则推演中...' : '运行规则沙箱推演'}
            </button>
          </div>
          <button
            className="btn btn-secondary"
            onClick={() => setShowPipelineJson((v) => !v)}
            style={{ padding: '6px 12px', fontSize: 11 }}
          >
            {showPipelineJson ? '收起 pipeline.json' : '查看编译后的 pipeline.json'}
          </button>
        </div>

        {saveMsg && (
          <div style={{ marginTop: 10, padding: '8px 12px', borderRadius: 6, background: 'rgba(16,185,129,0.08)', color: '#047857', fontSize: 12 }}>
            ✓ {saveMsg}
          </div>
        )}
        {saveError && (
          <div style={{ marginTop: 10, padding: '8px 12px', borderRadius: 6, background: 'rgba(239,68,68,0.08)', color: 'var(--ship-red)', fontSize: 12 }}>
            ✕ {saveError}
          </div>
        )}
        {sandboxError && (
          <div style={{ marginTop: 10, padding: '8px 12px', borderRadius: 6, background: 'rgba(239,68,68,0.08)', color: 'var(--ship-red)', fontSize: 12 }}>
            ✕ {sandboxError}
          </div>
        )}

        {sandboxEvents !== null && (
          <div style={{ marginTop: 12, padding: 12, borderRadius: 8, background: '#f8fafc', border: '1px solid var(--gray-200)' }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 6 }}>
              规则沙箱推演结果（共触发 {sandboxEvents.length} 条事件）
            </div>
            {sandboxEvents.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {sandboxEvents.map((ev, idx) => (
                  <div key={idx} style={{ padding: '8px 10px', borderRadius: 6, background: '#fff', border: '1px solid rgba(16,185,129,0.3)', fontSize: 12 }}>
                    <span className="badge badge-green" style={{ marginRight: 8 }}>{ev.event_code}</span>
                    <span className="text-mono" style={{ fontSize: 11, color: 'var(--gray-500)' }}>
                      [{ev.rule_type || ev.rule_id}] target={ev.class_name || '-'} region={ev.region_id || 'all'}
                    </span>
                    {ev.payload && Object.keys(ev.payload).length > 0 && (
                      <div className="text-mono" style={{ fontSize: 11, color: 'var(--gray-600)', marginTop: 4 }}>
                        payload: {JSON.stringify(ev.payload)}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div style={{ fontSize: 12, color: 'var(--gray-500)' }}>
                本次样本框未触发告警事件（例如条件已满足合规或目标不在指定区域内）。建议先点击上方「用 1-2 张图试打标」获取真实检测框后再推演。
              </div>
            )}
          </div>
        )}

        {showPipelineJson && pipeline && (
          <pre
            style={{
              marginTop: 12,
              padding: 12,
              borderRadius: 8,
              background: '#0f172a',
              color: '#e2e8f0',
              fontSize: 11,
              maxHeight: 340,
              overflow: 'auto',
            }}
          >
            {JSON.stringify(pipeline, null, 2)}
          </pre>
        )}
      </div>
    </div>
  )
}
