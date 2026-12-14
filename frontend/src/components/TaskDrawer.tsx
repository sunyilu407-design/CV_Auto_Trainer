import { useEffect, useRef, useState } from 'react'
import { algorithmApi, taskApi, type Task } from '../api/backend'
import { useTaskStore } from '../store/taskStore'

const STAGE_LABELS: Record<string, string> = {
  upload: '需求录入',
  intent_confirm: '需求协商',
  algorithm_plan: '能力草案',
  environment: '环境准备',
  manual_annotation: '手动标注',
  seed_training: '种子训练',
  review_auto_labels: '标注审核',
  labeling: '数据准备',
  augment: '样本增强',
  review: '质量复核',
  offline_validation: '离线验证',
  train_config: '训练配置',
  training: '训练执行',
  video_inference: '效果演示',
  delivery: '算法交付',
}

interface TaskDrawerProps {
  open: boolean
  onClose: () => void
}

export default function TaskDrawer({ open, onClose }: TaskDrawerProps) {
  const { taskId: activeTaskId, hydrateFromCheckpoint, reset, setTrainConfig, setStage } = useTaskStore()
  const [tasks, setTasks] = useState<Task[]>([])
  const [loading, setLoading] = useState(false)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [importing, setImporting] = useState(false)
  const [includeWeights, setIncludeWeights] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [onlyRetained, setOnlyRetained] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  const loadTasks = async () => {
    setLoading(true)
    setError(null)
    try {
      const list = await taskApi.list()
      setTasks(list)
    } catch (e) {
      setError(e instanceof Error ? e.message : '加载任务列表失败')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (open) {
      setNotice(null)
      loadTasks()
    }
  }, [open])

  if (!open) return null

  const handleResume = async (id: string) => {
    setBusyId(id)
    setError(null)
    try {
      const cp = await taskApi.getCheckpoint(id)
      hydrateFromCheckpoint(cp)
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : '恢复任务失败')
    } finally {
      setBusyId(null)
    }
  }

  const handleQuickIncremental = async (id: string) => {
    setBusyId(id)
    setError(null)
    try {
      const cp = await taskApi.getCheckpoint(id)
      hydrateFromCheckpoint(cp)
      setTrainConfig({
        incrementalMode: true,
        baseModelPath: null,
        incrementalDatasetDir: null,
        incrementalDataYaml: null,
      })
      setStage('upload')
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : '进入难例增量微调失败')
    } finally {
      setBusyId(null)
    }
  }

  const handleDownloadDeployZip = async (task: Task) => {
    setBusyId(task.id)
    setError(null)
    try {
      const blob = await algorithmApi.downloadPackageZip(task.id)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      const safeName = (task.name || task.id.slice(0, 8)).replace(/[^0-9A-Za-z_\-\u4e00-\u9fff]+/g, '_')
      a.download = `${safeName}_deploy_bundle.zip`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      setNotice(`已下载「${task.name}」完整部署包（含留存权重 best.pt、边缘微服务与接口文档）。`)
    } catch (e) {
      setError(e instanceof Error ? e.message : '下载部署包失败（请确认该任务已生成算法方案）')
    } finally {
      setBusyId(null)
    }
  }

  const handleExport = async (task: Task) => {
    setBusyId(task.id)
    setError(null)
    try {
      const blob = await taskApi.exportBundle(task.id, includeWeights)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      const safeName = (task.name || task.id.slice(0, 8)).replace(/[^0-9A-Za-z_\-\u4e00-\u9fff]+/g, '_')
      a.download = `${safeName}.cvproj.zip`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      setNotice(`已导出「${task.name}」迁移包（不含 API Key，请在新机器「设置」中单独填入）。`)
    } catch (e) {
      setError(e instanceof Error ? e.message : '导出任务包失败')
    } finally {
      setBusyId(null)
    }
  }

  const handleImport = async (file: File | undefined) => {
    if (!file) return
    setImporting(true)
    setError(null)
    try {
      const res = await taskApi.importBundle(file)
      const cp = await taskApi.getCheckpoint(res.task.id)
      hydrateFromCheckpoint(cp)
      setNotice(`已导入任务「${res.task.name}」，可直接从「${STAGE_LABELS[cp.current_stage] || cp.current_stage}」继续！`)
      await loadTasks()
      onClose()
    } catch (e) {
      setError(e instanceof Error ? e.message : '导入任务包失败')
    } finally {
      setImporting(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleDelete = async (task: Task) => {
    if (!window.confirm(`确定删除任务「${task.name}」？此操作不可撤销。`)) return
    setBusyId(task.id)
    try {
      await taskApi.delete(task.id)
      if (task.id === activeTaskId) {
        reset()
      }
      await loadTasks()
    } catch (e) {
      setError(e instanceof Error ? e.message : '删除失败')
    } finally {
      setBusyId(null)
    }
  }

  const handleNewTask = () => {
    reset()
    onClose()
  }

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 300,
        background: 'rgba(19, 24, 34, 0.34)',
        backdropFilter: 'blur(6px)',
        WebkitBackdropFilter: 'blur(6px)',
        display: 'flex',
        justifyContent: 'flex-end',
      }}
      onClick={onClose}
    >
      <div
        className="fn-glass-drawer animate-slide-in"
        style={{
          width: '100%',
          maxWidth: 480,
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div
          style={{
            padding: '18px 22px',
            borderBottom: '1px solid rgba(24, 32, 48, 0.08)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div className="fn-eyebrow" style={{ marginBottom: 2 }}>ARCHIVE · CHECKPOINTS</div>
            <h2 style={{ margin: 0, fontSize: 17, fontWeight: 700, color: 'var(--obsidian)' }}>我的任务与模型档案</h2>
            <p style={{ margin: '3px 0 0', fontSize: 12, color: 'var(--gray-500)' }}>
              永久留存已训练模型、一键下载部署包，或对历史项目回流难例增量微调
            </p>
          </div>
          <button className="btn btn-secondary btn-sm" onClick={onClose}>关闭</button>
        </div>

        {/* Top actions */}
        <div style={{ padding: '14px 22px', borderBottom: '1px solid rgba(24, 32, 48, 0.08)', background: 'rgba(255, 255, 255, 0.45)' }}>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button className="btn btn-primary btn-sm" onClick={handleNewTask}>
              + 新建任务
            </button>
            <button
              className="btn btn-secondary btn-sm"
              onClick={() => fileInputRef.current?.click()}
              disabled={importing}
            >
              {importing ? '导入中...' : '导入迁移包 (.cvproj.zip)'}
            </button>
            <button className="btn btn-secondary btn-sm" onClick={loadTasks} disabled={loading}>
              刷新
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".zip,.cvproj.zip"
              style={{ display: 'none' }}
              onChange={(e) => handleImport(e.target.files?.[0])}
            />
          </div>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, marginTop: 10, fontSize: 12, color: 'var(--gray-500)', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={includeWeights}
              onChange={(e) => setIncludeWeights(e.target.checked)}
            />
            导出时包含已训练权重（默认仅打包数据与进度，体积更小）
          </label>
          <p style={{ margin: '6px 0 0', fontSize: 11, color: 'var(--gray-400)', lineHeight: 1.5 }}>
            安全提示：迁移包会自动排除所有 API Key 与云端密码；换到带显卡的机器后，算力设备会自动切到 GPU，不会沿用 CPU。
          </p>
          <div style={{ display: 'flex', gap: 8, marginTop: 10, alignItems: 'center' }}>
            <input
              type="text"
              className="input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="搜索任务名或业务场景..."
              style={{ flex: 1, padding: '5px 8px', fontSize: 12 }}
            />
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, fontSize: 11, color: 'var(--gray-600)', cursor: 'pointer', flexShrink: 0 }}>
              <input
                type="checkbox"
                checked={onlyRetained}
                onChange={(e) => setOnlyRetained(e.target.checked)}
              />
              仅看已留存模型
            </label>
          </div>
        </div>

        {notice && (
          <div style={{ margin: '12px 20px 0', padding: '8px 12px', borderRadius: 6, background: 'rgba(16,185,129,0.08)', color: '#047857', fontSize: 12 }}>
            {notice}
          </div>
        )}
        {error && (
          <div style={{ margin: '12px 20px 0', padding: '8px 12px', borderRadius: 6, background: 'rgba(239,68,68,0.08)', color: 'var(--ship-red)', fontSize: 12 }}>
            {error}
          </div>
        )}

        {/* List */}
        <div style={{ flex: 1, overflowY: 'auto', padding: '14px 20px', display: 'flex', flexDirection: 'column', gap: 10 }}>
          {loading && tasks.length === 0 ? (
            <div style={{ textAlign: 'center', padding: 32, color: 'var(--gray-400)', fontSize: 13 }}>加载中...</div>
          ) : tasks.length === 0 ? (
            <div style={{ textAlign: 'center', padding: 32, color: 'var(--gray-400)', fontSize: 13 }}>
              暂无历史任务，点击「新建任务」或「导入迁移包」开始。
            </div>
          ) : (
            tasks
              .filter((t) => {
                if (onlyRetained && !t.has_retained_model) return false
                if (!searchQuery.trim()) return true
                const q = searchQuery.trim().toLowerCase()
                return (
                  (t.name || '').toLowerCase().includes(q) ||
                  (t.scenario_summary || '').toLowerCase().includes(q)
                )
              })
              .map((t) => {
              const isCurrent = t.id === activeTaskId
              const stageLabel = STAGE_LABELS[t.current_stage || 'upload'] || t.current_stage || '需求录入'
              const isBusy = busyId === t.id
              const canIncremental = Boolean(t.has_retained_model || t.status === 'done' || t.training_state === 'done')
              return (
                <div
                  key={t.id}
                  style={{
                    padding: 15,
                    borderRadius: 16,
                    border: `1px solid ${isCurrent ? 'rgba(55, 99, 192, 0.45)' : t.has_retained_model ? 'rgba(43, 56, 4, 0.16)' : 'rgba(255, 255, 255, 0.82)'}`,
                    background: isCurrent ? 'rgba(255, 255, 255, 0.94)' : 'rgba(255, 255, 255, 0.78)',
                    boxShadow: isCurrent
                      ? '0 8px 22px rgba(55, 99, 192, 0.12), inset 0 1px 0 #fff'
                      : '0 4px 14px rgba(24, 32, 48, 0.05), inset 0 1px 0 rgba(255,255,255,0.9)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--obsidian)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {t.name}
                      </div>
                      {t.scenario_summary && (
                        <div style={{ fontSize: 11.5, color: 'var(--gray-500)', marginTop: 2, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                          {t.scenario_summary}
                        </div>
                      )}
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 7, fontSize: 11 }}>
                        <span className="badge badge-cobalt" style={{ fontSize: 11, padding: '2px 8px' }}>
                          停在：{stageLabel}
                        </span>
                        {t.has_retained_model && (
                          <span className="badge badge-volt" style={{ fontSize: 11, padding: '2px 8px' }}>
                            ✓ 模型已留存{t.retained_version_count ? ` (v${t.retained_version_count})` : ''}
                          </span>
                        )}
                        {t.created_on_device && (
                          <span style={{ padding: '2px 7px', borderRadius: 999, background: 'var(--gray-100)', color: 'var(--gray-600)' }}>
                            创建于：{t.created_on_device}
                          </span>
                        )}
                        {typeof t.best_map50 === 'number' && (
                          <span style={{ padding: '2px 7px', borderRadius: 999, background: 'rgba(16,185,129,0.1)', color: '#047857', fontWeight: 600 }}>
                            mAP50 {(t.best_map50 * 100).toFixed(1)}%
                          </span>
                        )}
                      </div>
                    </div>
                    {isCurrent && (
                      <span style={{ fontSize: 10, fontWeight: 600, color: 'var(--develop-blue)', flexShrink: 0 }}>当前</span>
                    )}
                  </div>

                  <div style={{ marginTop: 8, fontSize: 11, color: 'var(--gray-400)', display: 'flex', justifyContent: 'space-between' }}>
                    <span>
                      图片 {t.raw_image_count || 0} · 已标 {t.labeled_image_count || 0}
                    </span>
                    <span>{t.updated_at ? new Date(t.updated_at).toLocaleString() : ''}</span>
                  </div>

                  <div style={{ marginTop: 10, display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={() => handleResume(t.id)}
                      disabled={isBusy}
                    >
                      {isBusy ? '加载中...' : '继续任务'}
                    </button>
                    {canIncremental && (
                      <button
                        className="btn btn-secondary btn-sm"
                        style={{ borderColor: '#f59e0b', color: '#b45309', background: 'rgba(245,158,11,0.08)', fontWeight: 600 }}
                        onClick={() => handleQuickIncremental(t.id)}
                        disabled={isBusy}
                        title="直接打开增量上传区，拖入现场 hard_samples/ 难例做微调"
                      >
                        🔁 难例回流微调
                      </button>
                    )}
                    {canIncremental && (
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => handleDownloadDeployZip(t)}
                        disabled={isBusy}
                        title="直接下载含留存权重 best.pt 与边缘微服务的完整部署包"
                      >
                        📦 部署包
                      </button>
                    )}
                    <button
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleExport(t)}
                      disabled={isBusy}
                    >
                      迁移包
                    </button>
                    <button
                      className="btn btn-sm"
                      style={{ marginLeft: 'auto', background: 'transparent', color: 'var(--gray-400)', border: 'none' }}
                      onClick={() => handleDelete(t)}
                      disabled={isBusy}
                    >
                      删除
                    </button>
                  </div>
                </div>
              )
            })
          )}
        </div>
      </div>
    </div>
  )
}
