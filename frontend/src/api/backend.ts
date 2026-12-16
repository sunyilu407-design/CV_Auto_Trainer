import { useAuthStore } from '../store/authStore'

const API_BASE = '/api'

interface ApiResponse<T> {
  code: number
  msg: string
  data: T | null
}

interface ApiErrorResponse {
  code?: number
  msg?: string
  detail?: string
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

async function request<T>(
  path: string,
  options?: RequestInit & { timeout?: number }
): Promise<T> {
  const controller = new AbortController()
  const timeout = options?.timeout ?? 30000
  const isFormData = typeof FormData !== 'undefined' && options?.body instanceof FormData
  const headers = new Headers(options?.headers)

  if (options?.body && !isFormData && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  if (!headers.has('Authorization')) {
    const token = useAuthStore.getState().token
    if (token) {
      headers.set('Authorization', `Bearer ${token}`)
    }
  }

  const timer = setTimeout(() => controller.abort(), timeout)

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers,
    })
    clearTimeout(timer)

    let json: ApiResponse<T> | ApiErrorResponse | T | null = null
    try {
      json = await res.json()
    } catch {
      json = null
    }

    const jsonRecord = isObjectRecord(json) ? json : null
    const code = typeof jsonRecord?.code === 'number' ? jsonRecord.code : undefined
    const message =
      (typeof jsonRecord?.msg === 'string' ? jsonRecord.msg : undefined) ||
      (typeof jsonRecord?.detail === 'string' ? jsonRecord.detail : undefined) ||
      `HTTP ${res.status}`

    if (!res.ok) {
      throw new Error(message)
    }

    if (code !== undefined) {
      if (code !== 0) {
        throw new Error(message)
      }
      return (json as ApiResponse<T>).data as T
    }

    return json as T
  } catch (e) {
    clearTimeout(timer)
    if (e instanceof DOMException && e.name === 'AbortError') {
      throw new Error('请求超时，请稍后重试')
    }
    throw e
  }
}

async function downloadBlob(
  path: string,
  options?: RequestInit & { timeout?: number }
): Promise<Blob> {
  const controller = new AbortController()
  const timeout = options?.timeout ?? 30000
  const headers = new Headers(options?.headers)

  if (!headers.has('Authorization')) {
    const token = useAuthStore.getState().token
    if (token) {
      headers.set('Authorization', `Bearer ${token}`)
    }
  }

  const timer = setTimeout(() => controller.abort(), timeout)

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: controller.signal,
      headers,
    })
    clearTimeout(timer)

    if (!res.ok) {
      let message = `HTTP ${res.status}`
      try {
        const json = (await res.json()) as ApiErrorResponse
        message = json.detail || json.msg || message
      } catch {
        // ignore
      }
      throw new Error(message)
    }

    return await res.blob()
  } catch (e) {
    clearTimeout(timer)
    if (e instanceof DOMException && e.name === 'AbortError') {
      throw new Error('请求超时，请稍后重试')
    }
    throw e
  }
}

// Task APIs
export interface Task {
  id: string
  name: string
  status: string
  current_stage?: string
  completed_stages?: string[]
  raw_image_count?: number
  labeled_image_count?: number
  best_map50?: number | null
  training_state?: string | null
  created_on_device?: string | null
  has_retained_model?: boolean
  retained_version_count?: number
  scenario_summary?: string | null
  created_at: string
  updated_at: string
}

export interface TaskCheckpoint {
  task: Task
  current_stage: string
  completed_stages: string[]
  workflow_state: Record<string, unknown>
  vlm_result: unknown
  algorithm_plan: Record<string, unknown> | null
  augment_config: Record<string, unknown> | null
  train_config: Record<string, unknown> | null
  split_stats: { train: number; val: number; test: number }
  quality_report: Record<string, unknown> | null
  training_state: string | null
  training_progress: Record<string, unknown> | null
  artifacts: Record<string, string>
  best_map50: number | null
  created_on_device: string | null
  negotiation: {
    conversation_id: string
    messages: Array<{ role: 'user' | 'assistant'; content: string; timestamp?: number; metadata?: Record<string, unknown> }>
    current_config: Record<string, unknown> | null
    confirmed: boolean
  } | null
  disk_state: {
    exists: boolean
    image_count: number
    video_frame_count: number
    seed_label_count: number
    label_count: number
    labeled_image_count: number
    aug_image_count: number
    has_dataset: boolean
    has_best_pt: boolean
    labeling_image_dir: string | null
  }
}

export const taskApi = {
  list: () => request<Task[]>('/tasks'),
  get: (id: string) => request<Task>(`/tasks/${id}`),
  create: (name: string, createdOnDevice?: string, userDescription?: string) =>
    request<Task>('/tasks', {
      method: 'POST',
      body: JSON.stringify({
        name,
        ...(createdOnDevice ? { created_on_device: createdOnDevice } : {}),
        ...(userDescription?.trim() ? { user_description: userDescription.trim() } : {}),
      }),
    }),
  delete: (id: string) =>
    request<void>(`/tasks/${id}`, { method: 'DELETE' }),
  getCheckpoint: (id: string) => request<TaskCheckpoint>(`/tasks/${id}/checkpoint`),
  saveCheckpoint: (id: string, payload: Record<string, unknown>) =>
    request<Task>(`/tasks/${id}/checkpoint`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  exportBundle: (id: string, includeWeights: boolean = false) =>
    downloadBlob(`/tasks/${id}/export-bundle?include_weights=${includeWeights ? 'true' : 'false'}`, {
      timeout: 300000,
    }),
  importBundle: (file: File, nameOverride?: string) => {
    const form = new FormData()
    form.append('file', file)
    const qs = nameOverride ? `?name_override=${encodeURIComponent(nameOverride)}` : ''
    return request<{ task: Task; summary: Record<string, unknown> }>(`/tasks/import-bundle${qs}`, {
      method: 'POST',
      body: form,
      timeout: 300000,
    })
  },
  clone: (id: string, options?: {
    new_name?: string
    include_plan?: boolean
    include_train_config?: boolean
    include_augment_config?: boolean
    as_template?: boolean
  }) =>
    request<Task>(`/tasks/${id}/clone`, {
      method: 'POST',
      body: JSON.stringify(options ?? {}),
    }),
}

export interface AlgorithmPlanTarget {
  class_name: string
  display_name_zh?: string
  prompt: string
  role: string
  requires_training: boolean
  purpose?: string
}

export interface AlgorithmPlanRegion {
  region_id: string
  name: string
  label?: string
  purpose_zh?: string
  source?: string
  required?: boolean
  shape?: 'rectangle' | 'polygon'
  bbox_xywhn?: [number, number, number, number]
  points?: Array<[number, number]>
}

export interface AlgorithmPlanLine {
  line_id: string
  name: string
  points: [[number, number], [number, number]]
}

export interface AlgorithmPlanRule {
  rule_id: string
  rule_type: string
  event_code: string
  name?: string
  description_zh?: string
  target_class?: string | null
  required_class?: string | null
  secondary_class?: string | null
  region_id?: string | null
  companion_region_id?: string | null
  from_region_id?: string | null
  to_region_id?: string | null
  line_id?: string | null
  direction?: 'in' | 'out' | 'both'
  operator?: '>=' | '>' | '<=' | '<' | '=='
  threshold?: number
  spatial_relation?: 'overlap' | 'inside' | 'above' | 'near' | 'flanking_both_sides'
  trigger_when?: 'absent' | 'present'
  min_count?: number
  max_distance_norm?: number
  min_iou?: number
  require_stationary?: boolean
  stationary_seconds?: number
  max_displacement?: number
  duration_seconds?: number
  duration_ms?: number
  match_mode?: 'regex' | 'whitelist' | 'blacklist' | 'equals' | 'contains'
  pattern?: string
  values?: string[]
  alert_on_mismatch?: boolean
  code?: string
  min_consecutive_frames?: number
  cooldown_seconds?: number
  active_hours?: [string, string] | null
}

export interface ImplementationStepZh {
  step: string
  title: string
  detail: string
}

export interface RuleOperatorInfo {
  rule_type: string
  label_zh: string
  category: string
  description_zh: string
  params: string[]
  defaults: Record<string, unknown>
}

export interface RuleOperatorCatalog {
  operators: RuleOperatorInfo[]
  spatial_relations: Record<string, string>
  comparison_operators: Record<string, string>
  ocr_match_modes: Record<string, string>
  directions: Record<string, string>
  global_modifiers: Record<string, { label_zh: string; default: unknown }>
}

export interface PresetItem<T = string> {
  value: T
  label_zh: string
  reason_zh: string
}

export interface ModbusMappingItem {
  event_code: string
  function: 'coil' | 'register'
  address: number
  trigger_value: number
  recover_value: number
  unit_id?: number
}

export interface SignalConfig {
  emit_recovery: boolean
  heartbeat_interval_seconds: number
  camera_id: string
  webhook: {
    enabled: boolean
    url: string
    secret: string
    timeout_seconds: number
    retry_count: number
    include_snapshot: boolean
    headers?: Record<string, string>
  }
  mqtt: {
    enabled: boolean
    host: string
    port: number
    topic_prefix: string
    username: string
    password: string
    qos: number
  }
  modbus_tcp: {
    enabled: boolean
    host: string
    port: number
    unit_id: number
    timeout_seconds: number
    mappings: ModbusMappingItem[]
  }
  hard_samples: {
    enabled: boolean
    output_dir: string
    min_conf: number
    max_conf: number
    save_on_alert: boolean
    cooldown_seconds: number
    max_saved: number
  }
}

export interface SignalTestResult {
  envelope: Record<string, unknown>
  results: Array<{
    channel: string
    ok?: boolean
    status_code?: number
    latency_ms?: number
    topic?: string
    error?: string
    writes?: Array<Record<string, unknown>>
  }>
}

export interface SystemPresetRecommendation {
  preset_tier_label: string
  summary_zh: string
  estimated_time_zh: string
  warnings: string[]
  context: {
    device_profile_id: string
    host_tier: string
    vram_gb: number
    cuda_mismatch: boolean
    needs_segmentation: boolean
    is_small_or_fine_object: boolean
    is_niche_industrial: boolean
    image_count: number
    scenario_type?: string | null
  }
  recommendations: {
    labeling_route: PresetItem<'skip_pre_annotated' | 'auto_labeling' | 'manual_seed_snowball'>
    detection_engine: PresetItem<'yoloe' | 'locate_anything' | 'vlm_api' | 'grounding_dino'>
    sam2_seg_enabled: PresetItem<boolean>
    vqa_quality_check: {
      enabled: boolean
      engine: 'auto' | 'vlm_api' | 'eagle_vqa' | 'moondream'
      label_zh: string
      reason_zh: string
    }
    augment_strength: PresetItem<'light' | 'medium' | 'heavy'>
    base_model: PresetItem<string>
    train_params: {
      train_mode: 'local' | 'cloud'
      imgsz: number
      batch: number
      epochs: number
      export_formats: ('onnx' | 'engine' | 'coreml' | 'openvino')[]
    }
  }
}

export interface AlgorithmPlanTemporalConstraint {
  constraint_id: string
  type: string
  duration_seconds: number
}

export interface AlgorithmPlanEvent {
  event_code: string
  name: string
  trigger: {
    target_class: string
    region_id: string
    temporal_constraint_id: string
  }
}

export interface NegotiationSummary {
  scenario_label: string
  objects: string[]
  regions: string[]
  duration_seconds: number | null
  events: string[]
}

export interface CapabilityDraft {
  capability_id: string
  label: string
  trainable: boolean
  kind: 'detection' | 'classification' | 'tracking' | 'rule'
}

export interface ModelPipelineStep {
  step_id: string
  role: 'primary_detector' | 'secondary_detector' | 'classifier' | 'feature_matcher' | 'tracker' | 'rule_engine' | 'ocr'
  recommended_model_id: string
  alternative_model_ids?: string[]
  reason_zh: string
  requires_training: boolean
  training_priority?: number
  estimated_training_hours?: number
  input_size?: number
  epochs?: number
  reuse_cache_id?: string
  reuse_weight_path?: string
  reuse_info_zh?: string
}

export interface TrainingStrategy {
  total_models_to_train: number
  estimated_total_hours: number
  train_mode_recommendation: 'local' | 'cloud_ssh' | 'cloud_autodl'
  train_mode_reason_zh?: string
  special_requirements?: string[]
}

export interface AlgorithmPlanDraft {
  summary: string
  summary_zh?: string
  scenario_type: string
  difficulty_level?: string
  negotiation_summary: NegotiationSummary
  capabilities: CapabilityDraft[]
  implementation_steps_zh?: ImplementationStepZh[]
  runtime_modes: string[]
  targets: AlgorithmPlanTarget[]
  regions: AlgorithmPlanRegion[]
  lines?: AlgorithmPlanLine[]
  rules?: AlgorithmPlanRule[]
  temporal_constraints: AlgorithmPlanTemporalConstraint[]
  events: AlgorithmPlanEvent[]
  model_pipeline?: ModelPipelineStep[]
  training_strategy?: TrainingStrategy
  signal_config?: SignalConfig
  revision_history?: Array<{ role: 'user' | 'assistant' | 'system'; content: string }>
  revision_snapshots?: Array<{ version: number; summary_zh: string; timestamp: number; plan: Record<string, unknown> }>
  training_requirements: {
    detector_training_required: boolean
    tracking_required: boolean
    rule_engine_required: boolean
  }
  confidence: number
  training_version?: number
}

export interface PretrainedModelInfo {
  model_id: string
  family: string
  variant: string
  display_name: string
  display_name_zh: string
  task_types: string[]
  params_m: number
  map50_coco: number | null
  fps_gpu: number | null
  fps_cpu: number | null
  min_device_tier: string
  recommended_device_tiers: string[]
  description_zh: string
  strengths: string[]
  weaknesses: string[]
  use_cases: string[]
  export_formats: string[]
}

export interface CachedModelInfo {
  cache_id: string
  source_model_id: string
  classes: string[]
  scenario_type: string
  map50: number | null
  trained_at: number
  reuse_count: number
}

export interface VideoValidationResult {
  validation_passed: boolean | null
  confidence: number
  analysis_zh: string
  suggestions_zh: string[]
  frame_count_analyzed: number
}

export interface RuntimeCapability {
  local_training_available: boolean
  preferred_device: 'cpu' | 'cuda' | 'mps'
  available_export_formats: ('onnx' | 'engine' | 'coreml' | 'openvino')[]
  supports_cloud_training: boolean
}

export interface TrainingRecommendation {
  recommended_model: string
  train_mode: 'local' | 'cloud'
  export_formats: ('onnx' | 'engine' | 'coreml' | 'openvino')[]
  requires_detector_training: boolean
  recommended_config: {
    model: string
    train_mode: 'local' | 'cloud'
    export_formats: ('onnx' | 'engine' | 'coreml' | 'openvino')[]
    imgsz: number
    epochs: number
    lr0: number
    patience: number
    conf: number
    iou: number
    gpu_type: string
  }
  reason_summary: string
  source_map: Record<string, string>
}

export interface AlgorithmPlanRecord {
  task_id: string
  status: string
  algorithm_plan: AlgorithmPlanDraft
  pipeline_config?: {
    version: string
    rule_engine_version?: string
    metadata: {
      summary: string
      scenario_type: string
      confidence?: number | null
      implementation_steps_zh?: ImplementationStepZh[]
    }
    inputs: {
      runtime_modes: string[]
    }
    detectors: Array<{
      detector_id: string
      detector_type: string
      target_classes: string[]
    }>
    trackers: Array<{
      tracker_id: string
      tracker_type: string
      source_detector_id: string
    }>
    regions: AlgorithmPlanRegion[]
    lines?: AlgorithmPlanLine[]
    temporal_windows: AlgorithmPlanTemporalConstraint[]
    rules: AlgorithmPlanRule[]
    outputs: Array<{
      output_id: string
      type: string
      event_codes: string[]
    }>
    signal_config?: SignalConfig
    packaging: {
      format: string
      entrypoint: string
      config_path: string
    }
    training_recommendation: TrainingRecommendation
  }
}

export interface AlgorithmPlanNegotiationRecord {
  task_id: string
  negotiation_summary: NegotiationSummary
  offline_evaluation?: {
    status?: string
    clips?: Array<Record<string, unknown>>
  } | null
}

export interface VLMParseSuccess {
  status: 'success'
  message: string
  retryable: boolean
  classes: unknown[]
  raw_vlm_response: string
  confidence?: number | null
}

export interface VLMParseFailure {
  status: 'failed'
  message: string
  retryable: boolean
  classes: unknown[]
  raw_vlm_response: string
  confidence?: number | null
}

export type VLMParseResult = VLMParseSuccess | VLMParseFailure

// VLM APIs
export const vlmApi = {
  parse: (
    imagesBase64: string[],
    userText: string,
    sampleBoxes: Array<{ x: number; y: number; width: number; height: number }> = []
  ) =>
    request<VLMParseResult>('/vlm/parse', {
      method: 'POST',
      body: JSON.stringify({
        images_base64: imagesBase64,
        user_text: userText,
        sample_boxes: sampleBoxes,
      }),
      timeout: 210000,
    }),
  updateResult: (taskId: string, classes: unknown[]) =>
    request<void>(`/vlm/result/${taskId}`, {
      method: 'PUT',
      body: JSON.stringify({ classes }),
    }),
  test: (params: {
    provider: string
    base_url: string
    api_key: string
    api_format?: string
    model?: string
  }) =>
    request<{ success: boolean; message: string }>('/vlm/test', {
      method: 'POST',
      body: JSON.stringify(params),
    }),
}

export const reasoningApi = {
  test: (params: {
    provider: string
    base_url: string
    api_key: string
    model?: string
  }) =>
    request<{ success: boolean; message: string }>('/reasoning/test', {
      method: 'POST',
      body: JSON.stringify(params),
    }),
  listProviders: () =>
    request<Array<{ id: string; base_url: string; model: string; supports_json_format: boolean }>>(
      '/reasoning/providers',
      { method: 'GET' },
    ),
}

// Negotiate APIs (需求确认对话)
export interface NegotiateChatResponse {
  conversation_id: string
  reply: string
  updated_config: {
    classes: unknown[]
    detection_rules: { conf_threshold: number; iou_threshold: number; post_filters: unknown[] }
    vocab: Record<string, { primary: string; aliases: string[]; context_anchors: string[] }>
    algorithm_hints: Record<string, unknown>
  } | null
  should_preview: boolean
  suggested_options?: string[]
  convergence: {
    converged: boolean
    missing: string[]
  }
}

export interface NegotiateConversationData {
  conversation_id: string
  messages: Array<{ role: string; content: string; timestamp: string; metadata?: Record<string, unknown> }>
  current_config: Record<string, unknown> | null
  algorithm_hints: Record<string, unknown> | null
  confirmed: boolean
  preview_count: number
}

export const negotiateApi = {
  /**
   * SSE 流式对话。返回 EventSource 或 fetch ReadableStream 消费者。
   * onChunk(text): 每次收到文本片段时调用
   * onDone(data):   结束时调用（包含完整结构）
   * onError(err):   出错时调用
   */
  streamChat: (payload: {
    task_id: string
    message: string
    conversation_id?: string | null
    preview_stats?: { hits: number; false_positives: number; misses: number } | null
    include_initial?: boolean
    user_description?: string
  }, opts: {
    onChunk: (text: string) => void
    onDone: (data: NegotiateChatResponse & { type: 'done' }) => void
    onError: (err: Error) => void
    /** SSE 连接建立后立即触发（在任何 text 之前），可用于切换 loading 状态 */
    onStatus?: (state: string) => void
  }): () => void => {
    const baseUrl = (window as any).__API_BASE_URL__ || ''
    const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:'
    const host = baseUrl || window.location.host
    const url = `${protocol}//${host}/api/negotiate/chat/stream`

    const abortController = new AbortController()
    const authToken = useAuthStore.getState().token
    const authHeader: HeadersInit = authToken ? { Authorization: `Bearer ${authToken}` } : {}

    fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader },
      body: JSON.stringify(payload),
      signal: abortController.signal,
      credentials: 'include',
    }).then(async (resp) => {
      if (!resp.ok) {
        const text = await resp.text()
        opts.onError(new Error(`HTTP ${resp.status}: ${text}`))
        return
      }
      const reader = resp.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })

        // SSE 事件以两个换行 \n\n 结束，逐事件处理
        let eventStart = 0
        while (true) {
          const eventSep = buffer.indexOf('\n\n', eventStart)
          if (eventSep === -1) break  // 没有完整事件

          const eventBlock = buffer.slice(eventStart, eventSep)
          eventStart = eventSep + 2

          let eventData = ''

          for (const line of eventBlock.split('\n')) {
            if (line.startsWith('data:')) {
              eventData += (eventData ? '\n' : '') + line.slice(6)
            }
            // 忽略其他行（包括 event: 行）
          }

          if (!eventData) continue

          try {
            const data = JSON.parse(eventData)
            if (data.type === 'status') {
              opts.onStatus?.(data.state)
            } else if (data.type === 'text') {
              const content = data.content
              // 防护：如果 content 看起来是整个 JSON 响应（包含 reply/intent_update 等字段），
              // 尝试提取其中的 reply 字段作为显示文本
              if (content && typeof content === 'string' && content.trim().startsWith('{')) {
                try {
                  const parsed = JSON.parse(content)
                  // 如果是完整的 AI 响应 JSON，提取 reply 字段
                  if (parsed.reply && typeof parsed.reply === 'string') {
                    opts.onChunk(parsed.reply)
                    continue
                  }
                } catch {
                  // 不是 JSON，保持原样
                }
              }
              opts.onChunk(content)
            } else if (data.type === 'done' || data.type === 'error') {
              if (data.type === 'done') {
                opts.onDone({ ...data, type: 'done' } as any)
              } else {
                opts.onError(new Error(data.message || 'Stream error'))
              }
              return
            }
          } catch {
            // 忽略解析错误
          }
        }

        // 保留不完整的事件数据
        buffer = buffer.slice(eventStart)
      }
    }).catch((err) => {
      if (err.name !== 'AbortError') {
        opts.onError(err)
      }
    })

    // 返回取消函数
    return () => abortController.abort()
  },

  chat: (payload: {
    task_id: string
    message: string
    conversation_id?: string | null
    preview_stats?: { hits: number; false_positives: number; misses: number } | null
    include_initial?: boolean
  }) =>
    request<NegotiateChatResponse>('/negotiate/chat', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 210000,
    }),

  confirm: (taskId: string, conversationId: string) =>
    request<{ finalized_config: Record<string, unknown>; algorithm_hints: Record<string, unknown> }>(
      '/negotiate/confirm',
      {
        method: 'POST',
        body: JSON.stringify({ task_id: taskId, conversation_id: conversationId }),
      },
    ),

  getConversation: (taskId: string) =>
    request<NegotiateConversationData | null>(`/negotiate/conversation/${taskId}`, {
      method: 'GET',
    }),

  preview: (payload: {
    task_id: string
    conversation_id?: string
    vocab?: Record<string, unknown>
    detection_rules?: Record<string, unknown>
    engine_preference?: string
    preview_mode?: 'vlm' | 'detector'
    max_images?: number
  }) =>
    request<{
      preview_mode?: 'vlm' | 'detector'
      results: Array<{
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
      }>
      total_images: number
      total_detections: number
      conf_threshold: number
      iou_threshold?: number
      engine_used?: string
      per_class_counts?: Record<string, number>
      missing_classes?: string[]
      suggestions?: string[]
      note?: string | null
    }>('/negotiate/preview', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 180000,
    }),

  reset: (taskId: string) =>
    request<{ deleted: number }>(`/negotiate/reset/${taskId}`, {
      method: 'DELETE',
    }),

  generateConfig: (payload: {
    task_id: string
    conversation_id: string
  }, opts: {
    onProgress: (data: { step: number; message: string }) => void
    onDone: (data: {
      conversation_id: string
      updated_config: any
      converged: boolean
      reply: string
    }) => void
    onError: (err: Error) => void
  }): (() => void) => {
    const baseUrl = (window as any).__API_BASE_URL__ || ''
    const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:'
    const host = baseUrl || window.location.host
    const url = `${protocol}//${host}/api/negotiate/generate-config`

    const abortController = new AbortController()
    const authToken = useAuthStore.getState().token
    const authHeader: HeadersInit = authToken ? { Authorization: `Bearer ${authToken}` } : {}

    fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...authHeader },
      body: JSON.stringify(payload),
      signal: abortController.signal,
      credentials: 'include',
    }).then(async (resp) => {
      if (!resp.ok) {
        const text = await resp.text()
        opts.onError(new Error(`HTTP ${resp.status}: ${text}`))
        return
      }
      const reader = resp.body!.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })

        let eventStart = 0
        while (true) {
          const eventSep = buffer.indexOf('\n\n', eventStart)
          if (eventSep === -1) break

          const eventBlock = buffer.slice(eventStart, eventSep)
          eventStart = eventSep + 2

          let eventData = ''
          for (const line of eventBlock.split('\n')) {
            if (line.startsWith('data:')) {
              eventData = line.slice(5).trim()
              break
            }
          }

          if (!eventData) continue

          try {
            const data = JSON.parse(eventData)
            if (data.step !== undefined) {
              opts.onProgress(data)
            } else if (data.type === 'done') {
              opts.onDone(data)
              return
            } else if (data.type === 'error') {
              opts.onError(new Error(data.message || 'Generation failed'))
              return
            }
          } catch {
            // ignore
          }
        }
        buffer = buffer.slice(eventStart)
      }
    }).catch((err) => {
      if (err.name !== 'AbortError') {
        opts.onError(err)
      }
    })

    return () => abortController.abort()
  },
}

export const algorithmApi = {
  generatePlan: (payload: {
    task_id: string
    user_description: string
    vlm_result: { classes: unknown[] } | null
    runtime_capability?: RuntimeCapability
    images_base64?: string[]
    gpu_type?: string
    platform?: string
    device_description?: string
    image_count?: number
    use_vlm_planner?: boolean
    algorithm_hints?: Record<string, unknown> | null
  }) =>
    request<AlgorithmPlanRecord>('/algorithm/plan', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 180000,
    }),
  getPlan: (taskId: string) =>
    request<AlgorithmPlanRecord | null>(`/algorithm/plan/${taskId}`),
  negotiatePlan: (
    taskId: string,
    payload: {
      negotiation_summary: NegotiationSummary
      offline_evaluation?: {
        status?: string
        clips?: Array<Record<string, unknown>>
      } | null
    }
  ) =>
    request<AlgorithmPlanNegotiationRecord>(`/algorithm/plan/${taskId}/negotiate`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  revisePlan: (
    taskId: string,
    payload: {
      user_feedback: string
      runtime_capability?: RuntimeCapability
      gpu_type?: string
      platform?: string
      device_description?: string
    }
  ) =>
    request<AlgorithmPlanRecord>(`/algorithm/plan/${taskId}/revise`, {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 120000,
    }),
  rollbackPlan: (taskId: string, version: number) =>
    request<AlgorithmPlanRecord>(`/algorithm/plan/${taskId}/rollback`, {
      method: 'POST',
      body: JSON.stringify({ version }),
    }),
  confirmPlan: (
    taskId: string,
    payload?: {
      region_overrides?: AlgorithmPlanRegion[]
      line_overrides?: AlgorithmPlanLine[]
      rule_overrides?: AlgorithmPlanRule[]
      runtime_capability?: RuntimeCapability
    }
  ) =>
    request<AlgorithmPlanRecord>(`/algorithm/plan/${taskId}/confirm`, {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),
  getRuleOperators: () =>
    request<RuleOperatorCatalog>('/algorithm/rule-operators'),
  recommendPreset: (payload: {
    user_description: string
    device_profile_id: string
    gpu_info?: Record<string, unknown> | null
    image_count?: number
    has_pre_annotations?: boolean
    target_count?: number
    scenario_type?: string | null
  }) =>
    request<SystemPresetRecommendation>('/algorithm/recommend-preset', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updatePlanRules: (
    taskId: string,
    payload: {
      rules?: AlgorithmPlanRule[]
      regions?: AlgorithmPlanRegion[]
      lines?: AlgorithmPlanLine[]
      runtime_capability?: RuntimeCapability
    }
  ) =>
    request<AlgorithmPlanRecord>(`/algorithm/plan/${taskId}/rules`, {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  exportPackage: (taskId: string) =>
    request<{
      bundle_dir: string
      pipeline_path: string
      manifest_path: string
      readme_path: string
      integration_doc_path?: string
      entrypoint_path: string
      video_entrypoint_path?: string
      serve_runtime_path?: string
    }>(`/algorithm/package/${taskId}`, {
      method: 'POST',
    }),
  downloadPackageZip: (taskId: string) =>
    downloadBlob(`/algorithm/package/${taskId}/download-zip`),
  updateSignalConfig: (taskId: string, signalConfig: SignalConfig) =>
    request<AlgorithmPlanRecord>(`/algorithm/plan/${taskId}/signals`, {
      method: 'PUT',
      body: JSON.stringify({ signal_config: signalConfig }),
    }),
  testSignal: (taskId: string, payload: { signal_config?: SignalConfig; event_code?: string }) =>
    request<SignalTestResult>(`/algorithm/plan/${taskId}/signals/test`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  preview: (
    taskId: string,
    payload: {
      region_overrides?: AlgorithmPlanRegion[]
      line_overrides?: AlgorithmPlanLine[]
      rule_overrides?: AlgorithmPlanRule[]
      sample_boxes: Array<{
        bbox_xywhn: [number, number, number, number]
        class_name: string
        conf?: number
        ocr_text?: string
      }>
      observation_frames?: Array<Record<string, unknown>>
    }
  ) =>
    request<{
      pipeline_config: AlgorithmPlanRecord['pipeline_config']
      track_states: Array<{
        track_id: string
        class_name: string
        present_duration_seconds: number
        bbox_xywhn: [number, number, number, number]
      }>
      events: Array<{
        event_code: string
        rule_id: string
        rule_type?: string
        track_id?: string | null
        class_name?: string | null
        region_id?: string | null
        duration_seconds?: number
        payload?: Record<string, unknown>
      }>
    }>(`/algorithm/preview/${taskId}`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
}

// Training APIs
export interface SplitStats {
  train: number
  val: number
  test: number
}

export interface DataQualityReport {
  total_images: number
  class_distribution: Array<{
    class_name: string
    box_count: number
    avg_boxes_per_image: number
  }>
  avg_boxes_per_image: number
  warnings: string[]
}

export interface PrepareDatasetResult {
  dataset_dir: string
  data_yaml_path: string
  split_stats: SplitStats
  quality_report: DataQualityReport
}

export interface PreviewDetection {
  class_name: string
  confidence: number
  bbox_xywhn: [number, number, number, number]
}

export interface PreviewImageResult {
  imageName: string
  imageBase64: string
  detections: PreviewDetection[]
}

export interface PreviewInferenceResult {
  total_images: number
  results: PreviewImageResult[]
}

export interface TrainStartPayload {
  task_id: string
  model: string
  epochs: number
  imgsz: number
  lr0: number
  patience: number
  conf: number
  iou: number
  export_formats: string[]
  train_mode: 'local' | 'cloud'
  gpu_type: string
  local_device: number
  resume_last: boolean
}

export interface TrainingReport {
  overall_assessment_zh: string
  convergence_zh: string
  class_performance_zh: string
  improvement_suggestions_zh: string[]
  score: number | null
  charts_analyzed: string[]
}

export interface TrainingEstimateStep {
  step_id: string
  model_id: string
  role: string
  source: 'train' | 'reuse'
  duration_min: number
  cost_cny: number
}

export interface TrainingEstimate {
  gpu_type: string
  hourly_rate_cny: number
  total_images: number
  total_duration_min: number
  total_cost_cny: number
  steps: TrainingEstimateStep[]
}

export const trainingApi = {
  prepareDataset: (payload: {
    task_id: string
    class_names: string[]
    labeled_images_dir_override?: string
    labels_dir_override?: string
    output_root_override?: string
    ratios?: [number, number, number]
    seed?: number
  }) =>
    request<PrepareDatasetResult>('/training/prepare-dataset', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 60000,
    }),
  /**
   * 获取增强后数据的质量报告（基于增强输出目录，非分割后目录）。
   * 增强完成后调用此接口，替换 Review 页面的统计数据。
   */
  augQualityReport: (payload: {
    task_id: string
    augmented_images_dir: string
    augmented_labels_dir: string
    class_names: string[]
  }) =>
    request<{
      code: number
      msg: string
      data: {
        quality_report: {
          total_images: number
          class_distribution: Array<{ class_name: string; box_count: number; avg_boxes_per_image: number }>
          avg_boxes_per_image: number
          warnings: string[]
        }
        augmented_images_count: number
      }
    }>('/training/aug-quality-report', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 30000,
    }),
  previewInference: (payload: {
    task_id: string
    weights_path: string
    sample_images_dir: string
    conf?: number
    iou?: number
    max_images?: number
  }) =>
    request<PreviewInferenceResult>('/training/preview-inference', {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 60000,
    }),
  start: (payload: TrainStartPayload) =>
    request<{ instance_id?: string }>('/training/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getStatus: (taskId: string) =>
    request<{
      state: string
      current_epoch: number
      total_epochs: number
      current_map: number
      done: boolean
      error?: string | null
      artifact_paths?: Record<string, string>
      autodl_recovery?: AutoDLRecoveryInfo | null
      current_model_index?: number | null
      total_models?: number | null
      current_step_id?: string | null
      current_model_id?: string | null
      current_model_source?: 'trained' | 'reuse' | null
      multi_model_artifacts?: Record<string, {
        source: 'trained' | 'reuse' | 'failed'
        model_id: string
        role: string
        cache_id?: string
        weight_path?: string
        artifacts?: Record<string, string>
      }> | null
    }>(`/training/${taskId}/status`),
  getRecovery: (taskId: string) =>
    request<{
      recovery_info: AutoDLRecoveryInfo
      instructions_zh: AutoDLRecoveryStep[]
    }>(`/training/${taskId}/recovery`),
  cancel: (taskId: string) =>
    request<void>(`/training/${taskId}/cancel`, { method: 'POST' }),
  getReport: (taskId: string) =>
    request<TrainingReport>(`/training/${taskId}/report`, { timeout: 120000 }),
  estimate: (params: { task_id: string; model: string; epochs: number; imgsz: number; gpu_type: string }) =>
    request<TrainingEstimate>('/training/estimate', {
      method: 'POST',
      body: JSON.stringify(params),
    }),
  startIncremental: (taskId: string, payload: { auto_label_new?: boolean; class_names?: string[] }) =>
    request<IncrementalResult>(`/training/${taskId}/incremental`, {
      method: 'POST',
      body: JSON.stringify(payload),
      timeout: 120000,
    }),
  getTrainingHistory: (taskId: string) =>
    request<TrainingVersionEntry[]>(`/training/${taskId}/training-history`),
  archiveVersion: (taskId: string) =>
    request<{ version: number; archive_path: string }>(`/training/${taskId}/archive-version`, {
      method: 'POST',
    }),
}

export interface IncrementalResult {
  merged_dataset_dir: string
  data_yaml: string
  total_images: number
  old_images: number
  new_images: number
  duplicates_removed: number
  auto_labeled: number
  train_count: number
  val_count: number
  base_model_path: string
  current_version: number
  next_version: number
  recommended_config: {
    model: string
    epochs: number
    lr0: number
    patience: number
    imgsz: number
    batch: number
  }
}

export interface TrainingVersionEntry {
  version: number
  images?: number
  map50?: number
  classes?: number
  new_images?: number
  archived_at?: string
  has_model?: boolean
}

export interface AutoDLRecoveryInfo {
  instance_id: string
  error_msg?: string
  train_command?: string
  data_yaml_path?: string
  project_dir?: string
  weights_path?: string
  ssh_host?: string
  ssh_port?: number
  ssh_username?: string
  ssh_password_masked?: string
  autodl_console_url?: string
  ssh_retrieval_failed?: boolean
}

export interface AutoDLRecoveryStep {
  step: number
  title: string
  description: string
  action: string
  password?: string
}

// Files APIs

/** 文件超过该大小时自动改用分块上传（字节） */
export const CHUNKED_UPLOAD_THRESHOLD = 32 * 1024 * 1024
const CHUNK_SIZE = 8 * 1024 * 1024
const CHUNK_RETRIES = 3

export interface AnnotationImportSummary {
  imported: boolean
  coco_files: string[]
  voc_file_count: number
  labeled_images: number
  boxes: number
  class_names: string[]
  skipped_existing: number
  errors: string[]
}

function chunkedResumeKey(taskId: string, subdir: string, file: File): string {
  return `chunked-upload:${taskId}:${subdir}:${file.name}:${file.size}:${file.lastModified}`
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms))

export const filesApi = {
  /**
   * 分块上传：每块独立重试，刷新页面或断网后再次调用会从服务端已收到的块继续（断点续传）。
   */
  uploadChunked: async (
    taskId: string,
    file: File,
    subdir: string = '',
    onProgress?: (pct: number) => void,
  ): Promise<{ path: string }> => {
    const key = chunkedResumeKey(taskId, subdir, file)
    let uploadId = localStorage.getItem(key)
    let received = new Set<number>()
    let totalChunks = Math.ceil(file.size / CHUNK_SIZE)

    if (uploadId) {
      try {
        const st = await request<{ received: number[]; total_chunks: number }>(`/files/chunked/${uploadId}`)
        received = new Set(st.received)
        totalChunks = st.total_chunks
      } catch {
        uploadId = null // 会话已失效，重新开始
        localStorage.removeItem(key)
      }
    }
    if (!uploadId) {
      const init = await request<{ upload_id: string; total_chunks: number }>('/files/chunked/init', {
        method: 'POST',
        body: JSON.stringify({
          task_id: taskId,
          filename: file.name,
          total_size: file.size,
          chunk_size: CHUNK_SIZE,
          subdir: subdir || null,
        }),
      })
      uploadId = init.upload_id
      totalChunks = init.total_chunks
      localStorage.setItem(key, uploadId)
    }

    const report = () => onProgress?.(Math.round((received.size / totalChunks) * 100))
    report()
    for (let i = 0; i < totalChunks; i++) {
      if (received.has(i)) continue
      const blob = file.slice(i * CHUNK_SIZE, Math.min(file.size, (i + 1) * CHUNK_SIZE))
      let lastErr: unknown
      for (let attempt = 0; attempt < CHUNK_RETRIES; attempt++) {
        try {
          await request(`/files/chunked/${uploadId}/chunk/${i}`, {
            method: 'PUT',
            body: blob,
            headers: { 'Content-Type': 'application/octet-stream' },
            timeout: 120000,
          })
          lastErr = undefined
          break
        } catch (e) {
          lastErr = e
          await sleep(500 * (attempt + 1))
        }
      }
      if (lastErr) throw lastErr // 保留 localStorage 中的 uploadId，下次可续传
      received.add(i)
      report()
    }

    const result = await request<{ path: string }>(`/files/chunked/${uploadId}/complete`, {
      method: 'POST',
      timeout: 300000,
    })
    localStorage.removeItem(key)
    return result
  },
  /** 小文件走原接口（支持超时自动重试），大文件自动分块。 */
  uploadAuto: async (
    taskId: string,
    file: File,
    subdir: string = '',
    onProgress?: (pct: number) => void,
  ): Promise<{ path: string }> => {
    if (file.size > CHUNKED_UPLOAD_THRESHOLD) {
      return filesApi.uploadChunked(taskId, file, subdir, onProgress)
    }
    let lastErr: unknown
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const formData = new FormData()
        formData.append('file', file)
        const result = await filesApi.upload(taskId, formData, subdir || undefined)
        onProgress?.(100)
        return result
      } catch (e) {
        lastErr = e
        if (attempt === 0) await sleep(800)
      }
    }
    throw lastErr
  },
  importAnnotations: (taskId: string, subdir: string = 'images') =>
    request<AnnotationImportSummary>(
      `/files/${taskId}/import-annotations?subdir=${encodeURIComponent(subdir)}`,
      { method: 'POST', timeout: 120000 },
    ),
  processVideo: (taskId: string, videoName: string, purpose: string = 'training') =>
    request<{
      video_path: string
      video_info: { fps: number; total_frames: number; width: number; height: number; duration_seconds: number }
      frame_count?: number
      frames_dir?: string
      frames_base64?: string[]
    }>(
      `/files/process-video?task_id=${taskId}&video_name=${encodeURIComponent(videoName)}&purpose=${purpose}`,
      { method: 'POST', timeout: 300000 },
    ),
  upload: (taskId: string, formData: FormData, subdir?: string) =>
    request<{ path: string }>(`/files/upload?task_id=${taskId}${subdir ? `&subdir=${encodeURIComponent(subdir)}` : ''}`, {
      method: 'POST',
      body: formData,
      timeout: 180000,
    }),
  uploadVideo: (taskId: string, formData: FormData, purpose: string = 'training') =>
    request<{
      video_path: string
      video_info: { fps: number; total_frames: number; width: number; height: number; duration_seconds: number }
      frame_count?: number
      frames_dir?: string
      frames_base64?: string[]
    }>(`/files/upload-video?task_id=${taskId}&purpose=${purpose}`, {
      method: 'POST',
      body: formData,
      timeout: 120000,
    }),
  uploadVideoWithProgress: (
    taskId: string,
    formData: FormData,
    purpose: string = 'training',
    onProgress?: (pct: number) => void,
  ): Promise<{
    video_path: string
    video_info: { fps: number; total_frames: number; width: number; height: number; duration_seconds: number }
    frame_count?: number
    frames_dir?: string
    frames_base64?: string[]
  }> => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE}/files/upload-video?task_id=${taskId}&purpose=${purpose}`)
      const token = useAuthStore.getState().token
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`)
      xhr.upload.onprogress = (e) => {
        if (onProgress && e.lengthComputable) {
          onProgress(Math.round((e.loaded / e.total) * 100))
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const json = JSON.parse(xhr.responseText)
            if (typeof json === 'object' && json !== null && 'code' in json) {
              if (json.code === 0) return resolve(json.data)
              return reject(new Error(json.msg || 'upload failed'))
            }
            resolve(json)
          } catch (e) {
            reject(e)
          }
        } else {
          reject(new Error(`HTTP ${xhr.status}`))
        }
      }
      xhr.onerror = () => reject(new Error('网络错误'))
      xhr.ontimeout = () => reject(new Error('上传超时'))
      xhr.timeout = 300000
      xhr.send(formData)
    })
  },
  getArtifacts: (taskId: string) =>
    request<{ name: string; path: string; size: number }[]>(
      `/files/${taskId}/artifacts`
    ),
  downloadArtifact: (taskId: string, filename: string) =>
    downloadBlob(`/files/${taskId}/artifacts/${filename}`, {
      headers: {
        Accept: 'application/octet-stream',
      },
    }),
  checkExistingAnnotations: (taskId: string, subdir: string = 'images') =>
    request<{
      has_annotations: boolean
      total_images: number
      annotated_images: number
      total_boxes: number
      detected_classes: number[]
      class_names?: string[]
      message: string
    }>(`/files/${taskId}/check-annotations?subdir=${encodeURIComponent(subdir)}`),
  saveSeedAnnotation: (taskId: string, imageName: string, boxes: Array<{ class_index: number; cx: number; cy: number; w: number; h: number }>) =>
    request<{ saved: number }>(`/files/${taskId}/seed-annotations`, {
      method: 'POST',
      body: JSON.stringify({ image_name: imageName, boxes }),
    }),
  getSeedAnnotations: (taskId: string) =>
    request<{
      annotations: Record<string, Array<{ class_index: number; cx: number; cy: number; w: number; h: number }>>
      annotated_count: number
      total_count: number
    }>(`/files/${taskId}/seed-annotations`),
  deleteSeedAnnotation: (taskId: string, imageName: string) =>
    request<void>(`/files/${taskId}/seed-annotations/${encodeURIComponent(imageName)}`, { method: 'DELETE' }),
  /** 审核完成后重新合并三路标注（manual / review / auto），写入 labeled_images/ + labels/ */
  mergeLabelsAfterReview: (taskId: string) =>
    request<{ total_labeled: number; image_dir: string; label_dir: string }>(`/files/${taskId}/merge-labels`, { method: 'POST' }),
  listDatasetImages: (taskId: string, page: number = 1, size: number = 50) =>
    request<{
      images: Array<{ name: string; has_annotation: boolean }>
      total: number
      annotated: number
      page: number
      size: number
    }>(`/files/${taskId}/dataset-images?page=${page}&size=${size}`),
}

export interface VideoInferenceEvent {
  event_code: string
  rule_id?: string
  rule_type?: string
  track_id?: string | null
  class_name?: string | null
  region_id?: string | null
  timestamp_ms?: number
  sample_frame_idx?: number
  video_frame_idx?: number
  payload?: Record<string, unknown>
}

export interface VideoInferenceFrame {
  frame_idx: number
  timestamp_ms: number
  frame_b64: string
  detections: Array<{ class: string; conf: number; bbox?: number[]; bbox_xyxy?: number[] }>
  events?: VideoInferenceEvent[]
  source?: 'keyframe' | 'uniform'
}

export interface VideoInferenceResult {
  total_frames?: number
  frames: VideoInferenceFrame[]
  events?: VideoInferenceEvent[]
  rules_active?: boolean
}

export const videoInferenceApi = {
  run: (taskId: string, videoBlob: Blob, onProgress?: (pct: number) => void): Promise<VideoInferenceResult> => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE}/training/video-inference/${taskId}`)
      const token = useAuthStore.getState().token
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`)
      const formData = new FormData()
      formData.append('video', videoBlob, 'video.mp4')
      xhr.upload.onprogress = (e) => {
        if (onProgress && e.lengthComputable) {
          onProgress(Math.round((e.loaded / e.total) * 100))
        }
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const json = JSON.parse(xhr.responseText)
            if (typeof json === 'object' && json !== null && 'code' in json) {
              if (json.code === 0) return resolve(json.data)
              return reject(new Error(json.msg || 'inference failed'))
            }
            resolve(json)
          } catch (e) { reject(e) }
        } else {
          reject(new Error(`HTTP ${xhr.status}`))
        }
      }
      xhr.onerror = () => reject(new Error('网络错误'))
      xhr.ontimeout = () => reject(new Error('请求超时'))
      xhr.timeout = 300000
      xhr.send(formData)
    })
  },
}

// Model Registry APIs
export const modelRegistryApi = {
  listModels: (params?: { device_tier?: string; task_type?: string; family?: string }) => {
    const qs = new URLSearchParams()
    if (params?.device_tier) qs.set('device_tier', params.device_tier)
    if (params?.task_type) qs.set('task_type', params.task_type)
    if (params?.family) qs.set('family', params.family)
    const query = qs.toString()
    return request<{ models: PretrainedModelInfo[]; total: number }>(
      `/algorithm/models${query ? `?${query}` : ''}`
    )
  },
  listCachedModels: () =>
    request<{ cached_models: CachedModelInfo[]; total: number }>('/algorithm/models/cached'),
  detectDeviceTier: (gpu_type?: string, platform?: string) => {
    const qs = new URLSearchParams()
    if (gpu_type) qs.set('gpu_type', gpu_type)
    if (platform) qs.set('platform', platform)
    return request<{ device_tier: string }>(`/algorithm/device-tier?${qs.toString()}`)
  },
}

// Video Validation API
export const videoValidationApi = {
  validate: (taskId: string, formData: FormData) =>
    request<VideoValidationResult>(`/algorithm/validate-video/${taskId}`, {
      method: 'POST',
      body: formData,
      timeout: 180000,
    }),
  validateWithProgress: (
    taskId: string,
    formData: FormData,
    onProgress?: (pct: number) => void,
  ): Promise<VideoValidationResult> => {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_BASE}/algorithm/validate-video/${taskId}`)
      const token = useAuthStore.getState().token
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`)
      xhr.upload.onprogress = (e) => {
        if (onProgress && e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100))
      }
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            const json = JSON.parse(xhr.responseText)
            if (typeof json === 'object' && json !== null && 'code' in json) {
              if (json.code === 0) return resolve(json.data)
              return reject(new Error(json.msg || 'validate failed'))
            }
            resolve(json)
          } catch (e) { reject(e) }
        } else {
          reject(new Error(`HTTP ${xhr.status}`))
        }
      }
      xhr.onerror = () => reject(new Error('网络错误'))
      xhr.ontimeout = () => reject(new Error('验证超时'))
      xhr.timeout = 300000
      xhr.send(formData)
    })
  },
}

// Cached Models API
export interface CachedModelEntry {
  cache_id: string
  source_model_id: string
  task_id: string
  classes: string[]
  class_count: number
  scenario_type: string
  map50: number | null
  map50_95: number | null
  weight_path: string
  trained_at: number
  image_count: number
  epochs_completed: number
  reuse_count: number
  tags: string[]
  weight_exists: boolean
  weight_size_mb: number | null
}

export const modelsApi = {
  listCache: () => request<CachedModelEntry[]>('/models/cache'),
  deleteCache: (cacheId: string, deleteWeight = true) =>
    request<{ deleted: boolean; cache_id: string; deleted_weight_file: boolean }>(
      `/models/cache/${encodeURIComponent(cacheId)}?delete_weight_file=${deleteWeight}`,
      { method: 'DELETE' },
    ),
}

// Settings APIs
export const settingsApi = {
  get: () => request<UserSettings>('/settings'),
  update: (settings: unknown) =>
    request<void>('/settings', {
      method: 'PUT',
      body: JSON.stringify(settings),
    }),
}

export interface UserSettings {
  vlm_provider: string
  vlm_base_url: string
  vlm_api_key: string
  vlm_api_format: string
  vlm_model: string
  cloud_provider: string
  ssh_host: string
  ssh_port: number
  ssh_username: string
  ssh_password: string
  ssh_private_key_path: string
  remote_work_dir: string
  autodl_token: string
  default_model: string
  default_augment_strength: string
  default_delete_original: boolean
  default_gpu_type: string
  default_train_mode: string
}
