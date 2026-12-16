import { useEffect, useMemo, useState } from 'react'
import { fetchModelStatus, ModelPrepState, prepareModels } from '../api/worker'
import { useTaskStore } from '../store/taskStore'

function formatSize(bytes: number) {
  if (!bytes) return '0 B'
  const gb = bytes / 1024 / 1024 / 1024
  if (gb >= 1) return `${gb.toFixed(2)} GB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function StepCard({
  title,
  subtitle,
  status,
  size,
  pathHint,
}: {
  title: string
  subtitle: string
  status: string
  size?: string
  pathHint?: string
}) {
  const color =
    status === 'complete'
      ? 'var(--success-green)'
      : status === 'running'
        ? 'var(--develop-blue)'
        : status === 'error'
          ? 'var(--ship-red)'
          : status === 'optional'
            ? '#f59e0b'
            : 'var(--gray-400)'
  const label =
    status === 'complete'
      ? '已就绪'
      : status === 'running'
        ? '准备中'
        : status === 'error'
          ? '失败'
          : status === 'optional'
            ? '可选'
            : '未就绪'

  return (
    <div style={{ padding: 16, borderRadius: 10, background: '#fff', border: `1px solid ${status === 'error' ? 'rgba(239,68,68,0.35)' : 'var(--gray-100)'}`, boxShadow: 'var(--shadow-sm)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, marginBottom: 8 }}>
        <span style={{ fontSize: 14, fontWeight: 600, color: 'var(--gray-900)' }}>{title}</span>
        <span style={{ padding: '3px 8px', borderRadius: 999, background: `${color}14`, color, fontSize: 11, fontWeight: 600 }}>{label}</span>
      </div>
      <p style={{ margin: 0, fontSize: 12, color: status === 'error' ? 'var(--ship-red)' : 'var(--gray-500)', lineHeight: 1.6 }}>{subtitle}</p>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8, fontSize: 11, color: 'var(--gray-400)' }}>
        {size && <span>缓存大小：{size}</span>}
        {pathHint && <span style={{ fontFamily: 'var(--font-mono)', wordBreak: 'break-all' }}>路径：{pathHint}</span>}
      </div>
    </div>
  )
}

export default function EnvironmentPrep() {
  const { setStage, skipQualityCheck, setSkipQualityCheck, skipLabeling } = useTaskStore()
  const [state, setState] = useState<ModelPrepState | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [vqaEngine, setVqaEngine] = useState<'vlm_api' | 'eagle_vqa' | 'moondream'>('vlm_api')

  const includeMoondream = !skipQualityCheck && !skipLabeling && vqaEngine === 'moondream'
  const includeEagleVqa = !skipQualityCheck && !skipLabeling && vqaEngine === 'eagle_vqa'

  const refresh = async () => {
    try {
      setState(await fetchModelStatus())
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : '无法连接 Worker（请确认 7860 端口已启动）')
    }
  }

  useEffect(() => {
    refresh()
  }, [])

  // 仅在后台正在下载/准备模型时轮询，空闲时不再反复请求
  useEffect(() => {
    if (!state?.running) return
    const interval = setInterval(refresh, 3000)
    return () => clearInterval(interval)
  }, [state?.running])

  const status = state?.status
  const yoloeReady = Boolean(status?.yoloe?.installed)
  const locateAnythingReady = Boolean(status?.locate_anything?.installed)
  const gdinoReady = Boolean(status?.grounding_dino?.installed)
  const eagleVqaReady = Boolean(status?.eagle_vqa?.installed)
  const moondreamReady = Boolean(status?.moondream.installed)
  const requiredReady = skipLabeling || yoloeReady
  const vqaReady = vqaEngine === 'vlm_api' ? true : vqaEngine === 'eagle_vqa' ? eagleVqaReady : moondreamReady
  const canContinue = requiredReady && (skipQualityCheck || skipLabeling || vqaReady)

  const progressText = useMemo(() => {
    if (error) return error
    if (state?.error) return state.error
    if (state?.running) return '模型正在后台准备中，可以留在本页观察进度'
    if (canContinue) return '环境已满足当前选择，可以进入数据准备'
    return '请先点击“下载/准备必需模型”准备 YOLOE-26，或选择跳过离线质检'
  }, [canContinue, error, state])

  const startPrepare = async () => {
    try {
      setState(await prepareModels({
        includeMoondream,
        includeEagleVqa,
      }))
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : '启动模型准备失败')
    }
  }

  return (
    <div>
      <div className="page-header" style={{ marginBottom: 28 }}>
        <div className="badge" style={{ background: 'var(--develop-blue)', color: '#fff', fontSize: 11, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: 12 }}>
          Environment
        </div>
        <h1 className="page-title">环境准备</h1>
        <p className="page-subtitle">在开始自动打标前，先确认本机主力模型缓存是否就绪，避免进入打标后才等待下载。</p>
      </div>

      <div className="card-section" style={{ marginBottom: 20 }}>
        <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--gray-500)', marginBottom: 14, textTransform: 'uppercase', letterSpacing: '0.05em' }}>模型依赖</h3>
        <div style={{ display: 'grid', gap: 12 }}>
          <StepCard
            title={`YOLOE-26 (${status?.yoloe?.model || 'yoloe-26s-seg.pt'})`}
            subtitle={state?.steps.yoloe?.message ?? '默认主力打标引擎：支持文本提示、画框视觉提示与原生分割'}
            status={state?.steps.yoloe?.status ?? (yoloeReady ? 'complete' : 'pending')}
            size={status?.yoloe ? formatSize(status.yoloe.size_bytes ?? 0) : undefined}
            pathHint={status?.yoloe ? (yoloeReady ? status.yoloe.selected_path : status.yoloe.target_path) : undefined}
          />
          <StepCard
            title="LocateAnything-3B（高级 24G GPU 可选）"
            subtitle={state?.steps.locate_anything?.message ?? '可选：与 YOLOE-26 同组用于工业难例语义/OCR 定位对比（需 ≥6GB 显存）'}
            status={state?.steps.locate_anything?.status ?? (locateAnythingReady ? 'complete' : 'optional')}
            size={status?.locate_anything ? formatSize(status.locate_anything.size_bytes ?? 0) : undefined}
            pathHint={status?.locate_anything ? (locateAnythingReady ? status.locate_anything.cache.path : status.locate_anything.target_path) : undefined}
          />
          <StepCard
            title="Grounding DINO（可选）"
            subtitle={state?.steps.grounding_dino?.message ?? '可选：本地高精度英文开放词引擎（按需使用）'}
            status={state?.steps.grounding_dino?.status ?? (gdinoReady ? 'complete' : 'optional')}
            size={status?.grounding_dino ? formatSize(status.grounding_dino.size_bytes ?? 0) : undefined}
            pathHint={status?.grounding_dino ? (gdinoReady ? status.grounding_dino.cache.path : status.grounding_dino.target_path) : undefined}
          />
          <StepCard
            title="Eagle2.5-8B（高级 24G GPU 质检可选）"
            subtitle={state?.steps.eagle_vqa?.message ?? '可选：与统一 VLM (Qwen2.5-VL-7B) 同组用于高分辨率工业质检（需 ≥16GB 显存）'}
            status={skipQualityCheck || vqaEngine !== 'eagle_vqa' ? (eagleVqaReady ? 'complete' : 'optional') : (state?.steps.eagle_vqa?.status ?? 'pending')}
            size={status?.eagle_vqa ? formatSize(status.eagle_vqa.size_bytes ?? 0) : undefined}
            pathHint={status?.eagle_vqa ? (eagleVqaReady ? status.eagle_vqa.cache.path : status.eagle_vqa.target_path) : undefined}
          />
          <StepCard
            title="Moondream2（可选离线质检）"
            subtitle={state?.steps.moondream?.message ?? '纯离线本地轻量 VQA 质检；已配置统一 VLM 时无需下载'}
            status={skipQualityCheck || vqaEngine !== 'moondream' ? (moondreamReady ? 'complete' : 'optional') : (state?.steps.moondream?.status ?? 'pending')}
            size={status ? formatSize(status.moondream.cache.size_bytes) : undefined}
            pathHint={status ? (moondreamReady ? status.moondream.cache.path : status.moondream.target_path) : undefined}
          />
        </div>
      </div>

      {!skipLabeling && (
        <div className="card-section" style={{ marginBottom: 20 }}>
          <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--gray-500)', marginBottom: 12, textTransform: 'uppercase', letterSpacing: '0.05em' }}>VQA 质检开关</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 12, marginBottom: 12 }}>
            <button
              className="btn"
              onClick={() => setSkipQualityCheck(true)}
              style={{ justifyContent: 'flex-start', background: skipQualityCheck ? 'var(--success-green)' : '#fff', color: skipQualityCheck ? '#fff' : 'var(--gray-700)', border: `1px solid ${skipQualityCheck ? 'var(--success-green)' : 'var(--gray-200)'}` }}
            >
              跳过 VQA 质检
            </button>
            <button
              className="btn"
              onClick={() => setSkipQualityCheck(false)}
              style={{ justifyContent: 'flex-start', background: !skipQualityCheck ? 'var(--preview-pink)' : '#fff', color: !skipQualityCheck ? '#fff' : 'var(--gray-700)', border: `1px solid ${!skipQualityCheck ? 'var(--preview-pink)' : 'var(--gray-200)'}` }}
            >
              启用五维度 VQA 质检
            </button>
          </div>
          <p style={{ fontSize: 12, color: 'var(--gray-500)', lineHeight: 1.7, margin: '0 0 12px' }}>
            默认跳过 VQA 质检以加快流程；需要自动清洗误框、提升训练精度时可启用。
          </p>

          <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--gray-500)', marginBottom: 12, textTransform: 'uppercase', letterSpacing: '0.05em' }}>VQA 质检引擎（统一 VLM vs Eagle2.5-8B）</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 10, marginBottom: 12 }}>
            <button
              className="btn"
              onClick={() => setVqaEngine('vlm_api')}
              style={{
                justifyContent: 'flex-start',
                background: vqaEngine === 'vlm_api' ? 'var(--develop-blue)' : '#fff',
                color: vqaEngine === 'vlm_api' ? '#fff' : 'var(--gray-700)',
                border: `1px solid ${vqaEngine === 'vlm_api' ? 'var(--develop-blue)' : 'var(--gray-200)'}`,
              }}
            >
              统一 VLM（云端 / 本地 Qwen2.5-VL，推荐）
            </button>
            <button
              className="btn"
              onClick={() => setVqaEngine('eagle_vqa')}
              style={{
                justifyContent: 'flex-start',
                background: vqaEngine === 'eagle_vqa' ? 'var(--develop-blue)' : '#fff',
                color: vqaEngine === 'eagle_vqa' ? '#fff' : 'var(--gray-700)',
                border: `1px solid ${vqaEngine === 'eagle_vqa' ? 'var(--develop-blue)' : 'var(--gray-200)'}`,
              }}
            >
              Eagle2.5-8B（24G GPU 高精）{eagleVqaReady ? '' : '（未安装）'}
            </button>
            <button
              className="btn"
              onClick={() => setVqaEngine('moondream')}
              style={{
                justifyContent: 'flex-start',
                background: vqaEngine === 'moondream' ? 'var(--develop-blue)' : '#fff',
                color: vqaEngine === 'moondream' ? '#fff' : 'var(--gray-700)',
                border: `1px solid ${vqaEngine === 'moondream' ? 'var(--develop-blue)' : 'var(--gray-200)'}`,
              }}
            >
              Moondream2（4GB 离线）{moondreamReady ? '' : '（未安装）'}
            </button>
          </div>
          <p style={{ fontSize: 12, color: 'var(--gray-500)', lineHeight: 1.7, margin: 0 }}>
            <strong>提示：</strong>选择「统一 VLM」将直接复用「系统设置 → VLM」里配置的云端或本地 vLLM/Ollama 模型，不占用额外本地显存。
          </p>
        </div>
      )}

      <div className="card-section" style={{ marginBottom: 20 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 16 }}>
          <div>
            <h3 style={{ fontSize: 14, fontWeight: 600, color: state?.error || error ? 'var(--ship-red)' : 'var(--gray-800)', marginBottom: 4 }}>准备状态</h3>
            <p style={{ fontSize: 12, color: state?.error || error ? 'var(--ship-red)' : 'var(--gray-500)', margin: 0, lineHeight: 1.6 }}>{progressText}</p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexShrink: 0 }}>
            <button className="btn btn-secondary" onClick={refresh} disabled={state?.running}>
              刷新状态
            </button>
            <button className="btn btn-secondary" onClick={startPrepare} disabled={state?.running}>
              {state?.running ? '准备中...' : includeMoondream ? '下载/准备全部模型' : '下载/准备必需模型'}
            </button>
          </div>
        </div>
        {status?.models_dir && (
          <p style={{ fontSize: 11, color: 'var(--gray-400)', margin: '10px 0 0', lineHeight: 1.6 }}>
            离线部署：在联网机器运行 <code style={{ fontFamily: 'var(--font-mono)' }}>python cli.py download-models --hf-mirror</code>，然后将{' '}
            <code style={{ fontFamily: 'var(--font-mono)' }}>{status.models_dir}</code> 目录拷贝到本机同路径后点击“刷新状态”即可免联网使用。
          </p>
        )}
      </div>

      <div className="flex gap-3">
        <button className="btn btn-secondary" onClick={() => setStage('algorithm_plan')}>返回能力草案</button>
        <button className="btn btn-primary" onClick={() => setStage('labeling')} disabled={!canContinue}>
          进入数据准备
        </button>
      </div>
    </div>
  )
}
