import { useState, useEffect } from 'react'
import './styles/globals.css'
import Upload from './pages/Upload'
import IntentConfirm from './pages/IntentConfirm'
import AlgorithmPlan from './pages/AlgorithmPlan'
import EnvironmentPrep from './pages/EnvironmentPrep'
import LabelingProgress from './pages/LabelingProgress'
import AugmentConfig from './pages/AugmentConfig'
import ReviewSamples from './pages/ReviewSamples'
import OfflineValidation from './pages/OfflineValidation'
import TrainConfig from './pages/TrainConfig'
import TrainingMonitor from './pages/TrainingMonitor'
import Delivery from './pages/Delivery'
import VideoInferenceDemo from './pages/VideoInferenceDemo'
import ManualAnnotation from './pages/ManualAnnotation'
import SeedTraining from './pages/SeedTraining'
import ReviewAutoLabels from './pages/ReviewAutoLabels'
import SettingsPanel from './components/SettingsPanel'
import TaskDrawer from './components/TaskDrawer'
import ChangePasswordModal from './components/ChangePasswordModal'
import Login from './pages/Login'
import { useTaskStore, Stage } from './store/taskStore'
import { useSettingsStore, isVlmConfigured } from './store/settingsStore'
import { useAuthStore } from './store/authStore'
import { fetchGpuInfo, type GpuHardwareInfo } from './api/worker'

const WORKFLOW_STAGES: { key: Stage; label: string; group: 'plan' | 'data' | 'train' | 'deliver' }[] = [
  { key: 'upload', label: '需求录入', group: 'plan' },
  { key: 'intent_confirm', label: '需求协商', group: 'plan' },
  { key: 'algorithm_plan', label: '能力草案', group: 'plan' },
  { key: 'environment', label: '环境准备', group: 'data' },
  { key: 'manual_annotation', label: '手动标注', group: 'data' },
  { key: 'seed_training', label: '种子训练', group: 'data' },
  { key: 'review_auto_labels', label: '标注审核', group: 'data' },
  { key: 'labeling', label: '数据准备', group: 'data' },
  { key: 'augment', label: '样本增强', group: 'data' },
  { key: 'review', label: '质量复核', group: 'data' },
  { key: 'offline_validation', label: '离线验证', group: 'data' },
  { key: 'train_config', label: '训练配置', group: 'train' },
  { key: 'training', label: '训练执行', group: 'train' },
  { key: 'video_inference', label: '效果演示', group: 'deliver' },
  { key: 'delivery', label: '算法交付', group: 'deliver' },
]

function App() {
  const { stage, taskId, completedStages, setStage, saveCheckpointToServer, createdOnDevice, setCreatedOnDevice, labelingRoute } = useTaskStore()
  const [showTasks, setShowTasks] = useState(false)
  const [showChangePassword, setShowChangePassword] = useState(false)
  const [openRailGroup, setOpenRailGroup] = useState<'plan' | 'data' | 'train' | 'deliver' | null>(null)
  const [railToast, setRailToast] = useState<string | null>(null)
  const [dismissedAiNotice, setDismissedAiNotice] = useState(false)
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null)
  const [gpuInfo, setGpuInfo] = useState<GpuHardwareInfo | null>(null)
  const {
    settings,
    loadedFromServer,
    settingsModalOpen,
    settingsModalTab,
    openSettingsModal,
    closeSettingsModal,
    loadSettings,
  } = useSettingsStore()
  const { isLoggedIn, user, logout } = useAuthStore()

  const hasVlmConfigured = isVlmConfigured(settings)
  const hasReasoningConfigured = Boolean(settings.reasoningApiKeySet || settings.reasoningApiKey?.trim())
  const needsAiBannerStage = stage === 'upload' || stage === 'intent_confirm' || stage === 'algorithm_plan'

  const showNotice = (msg: string) => {
    setRailToast(msg)
    setTimeout(() => {
      setRailToast((prev) => (prev === msg ? null : prev))
    }, 2800)
  }

  const refreshHardware = async (notify = false) => {
    try {
      const hw = await fetchGpuInfo()
      setGpuInfo(hw)
      if (!createdOnDevice) {
        const tag = hw.device === 'cuda' ? `cuda:${hw.name || 'GPU'}` : hw.device
        setCreatedOnDevice(tag)
      }
      if (notify) {
        const label = hw.cudaMismatch
          ? 'CUDA 未启用（检测到显卡但当前为 CPU PyTorch）'
          : hw.device === 'cuda'
            ? `GPU ${hw.name || 'CUDA'} (${hw.totalMemoryGB || '?'}GB)`
            : hw.device === 'mps'
              ? `Apple MPS (${hw.totalMemoryGB || '?'}GB)`
              : `CPU 算力模式 (${hw.totalMemoryGB || '?'}GB 可用内存)`
        showNotice(`算力状态已刷新：${label}`)
      }
    } catch {
      setGpuInfo(null)
      if (notify) {
        showNotice('无法连接 Worker 算力节点，请确认 Worker 已启动')
      }
    }
  }

  useEffect(() => {
    if (isLoggedIn) {
      loadSettings()
      refreshHardware()
    }
  }, [isLoggedIn])

  const handleManualSave = async () => {
    if (!taskId) return
    const ok = await saveCheckpointToServer()
    setSaveFeedback(ok ? '已保存 ✓' : '保存失败')
    setTimeout(() => setSaveFeedback(null), 2000)
  }

  // 动态精简步骤条：按当前打标路线只展示用户正在走的支路（自动打标 vs 手动种子滚雪球）
  const manualBranchStages = new Set<Stage>(['manual_annotation', 'seed_training', 'review_auto_labels'])
  const autoBranchStages = new Set<Stage>(['environment', 'labeling'])
  const isManualBranch = labelingRoute === 'manual_seed' || manualBranchStages.has(stage)
  const visibleStages = WORKFLOW_STAGES.filter((s) => {
    if (s.key === 'offline_validation') {
      return stage === 'offline_validation' || completedStages.includes('offline_validation')
    }
    if (isManualBranch && autoBranchStages.has(s.key)) return false
    if (!isManualBranch && manualBranchStages.has(s.key)) return false
    return true
  })
  const activeIndex = visibleStages.findIndex((s) => s.key === stage)
  const currentGroup = WORKFLOW_STAGES.find((s) => s.key === stage)?.group ?? 'plan'

  if (!isLoggedIn) {
    return <Login />
  }

  const handleLogout = async () => {
    const token = useAuthStore.getState().token
    if (token) {
      try {
        await fetch('/api/auth/logout', {
          method: 'POST',
          headers: { Authorization: `Bearer ${token}` },
        })
      } catch {
        // ignore
      }
    }
    logout()
  }

  const RAIL_GROUPS: { key: 'plan' | 'data' | 'train' | 'deliver'; title: string; desc: string }[] = [
    { key: 'plan', title: '需求与方案', desc: '录入素材、AI 需求协商与规则蓝图设计' },
    { key: 'data', title: '数据与打标', desc: '自动/种子打标、数据增强与质量复核' },
    { key: 'train', title: '模型训练', desc: '选择底座参数并实时监控训练曲线' },
    { key: 'deliver', title: '演示与交付', desc: '视频规则联调演示、权重归档与信号部署包' },
  ]

  const handleRailGroupClick = (group: 'plan' | 'data' | 'train' | 'deliver') => {
    setOpenRailGroup((prev) => (prev === group ? null : group))
  }

  const canAccessStage = (targetStage: Stage, idxInVisible: number) => {
    if (targetStage === 'upload') return true
    if (!taskId) return false
    return targetStage === stage || activeIndex > idxInVisible || completedStages.includes(targetStage)
  }

  const hardwareDotColor = gpuInfo?.cudaMismatch
    ? '#e5533d'
    : gpuInfo?.device === 'cuda' || gpuInfo?.device === 'mps'
      ? '#d9f55b'
      : '#f59e0b'

  return (
    <div className="fn-shell">
      {/* ── Fieldnote Left Obsidian Icon Rail ── */}
      <aside className="fn-rail" aria-label="主工作台导航">
        {/* Top: Brand + Phase Nav */}
        <div className="fn-rail-group">
          <button
            type="button"
            className="fn-rail-brand"
            onClick={() => {
              setOpenRailGroup(null)
              setStage('upload')
              window.scrollTo({ top: 0, behavior: 'smooth' })
            }}
            title="回到首页：需求录入"
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
              <path d="M5 17L12 5L19 17H5Z" stroke="#f4f6fa" strokeWidth="2" strokeLinejoin="round" />
              <circle cx="12" cy="13.5" r="2" fill="#d9f55b" />
            </svg>
            <span className="fn-rail-brand-dot" />
          </button>

          <div className="fn-rail-divider" />

          <button
            type="button"
            className={`fn-rail-btn ${currentGroup === 'plan' || openRailGroup === 'plan' ? 'active' : ''}`}
            data-label="需求与方案"
            onClick={() => handleRailGroupClick('plan')}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 20h9" />
              <path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z" />
            </svg>
          </button>

          <button
            type="button"
            className={`fn-rail-btn ${currentGroup === 'data' || openRailGroup === 'data' ? 'active' : ''}`}
            data-label="数据与打标"
            onClick={() => handleRailGroupClick('data')}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <rect x="3" y="3" width="7" height="7" rx="1.5" />
              <rect x="14" y="3" width="7" height="7" rx="1.5" />
              <rect x="3" y="14" width="7" height="7" rx="1.5" />
              <rect x="14" y="14" width="7" height="7" rx="1.5" />
            </svg>
          </button>

          <button
            type="button"
            className={`fn-rail-btn ${currentGroup === 'train' || openRailGroup === 'train' ? 'active' : ''}`}
            data-label="模型训练"
            onClick={() => handleRailGroupClick('train')}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
            </svg>
          </button>

          <button
            type="button"
            className={`fn-rail-btn ${currentGroup === 'deliver' || openRailGroup === 'deliver' ? 'active' : ''}`}
            data-label="演示与交付"
            onClick={() => handleRailGroupClick('deliver')}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z" />
              <polyline points="3.27 6.96 12 12.01 20.73 6.96" />
              <line x1="12" y1="22.08" x2="12" y2="12" />
            </svg>
          </button>
        </div>

        {/* Bottom: Utility Rail Controls */}
        <div className="fn-rail-group">
          <button
            type="button"
            className="fn-rail-btn"
            data-label={
              gpuInfo?.cudaMismatch
                ? 'CUDA 未启用（点击刷新）'
                : gpuInfo?.device === 'cuda'
                  ? `GPU: ${gpuInfo.name || 'CUDA'} (${gpuInfo.totalMemoryGB || '?'}GB)`
                  : 'CPU 算力模式（点击刷新）'
            }
            onClick={() => refreshHardware(true)}
          >
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: '50%',
                background: hardwareDotColor,
                boxShadow: `0 0 12px ${hardwareDotColor}`,
              }}
            />
          </button>

          <button
            type="button"
            className={`fn-rail-btn ${showTasks ? 'active' : ''}`}
            data-label="我的任务与模型档案"
            onClick={() => setShowTasks(true)}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
            </svg>
          </button>

          <button
            type="button"
            className={`fn-rail-btn ${settingsModalOpen ? 'active' : ''}`}
            data-label="系统设置与模型缓存"
            onClick={() => openSettingsModal('vlm')}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="3" />
              <path d="M19.4 15a1.65 1.65 0 00.33 1.82l.06.06a2 2 0 010 2.83 2 2 0 01-2.83 0l-.06-.06a1.65 1.65 0 00-1.82-.33 1.65 1.65 0 00-1 1.51V21a2 2 0 01-2 2 2 2 0 01-2-2v-.09A1.65 1.65 0 009 19.4a1.65 1.65 0 00-1.82.33l-.06.06a2 2 0 01-2.83 0 2 2 0 010-2.83l.06-.06A1.65 1.65 0 004.68 15a1.65 1.65 0 00-1.51-1H3a2 2 0 01-2-2 2 2 0 012-2h.09A1.65 1.65 0 004.6 9a1.65 1.65 0 00-.33-1.82l-.06-.06a2 2 0 010-2.83 2 2 0 012.83 0l.06.06A1.65 1.65 0 009 4.68a1.65 1.65 0 001-1.51V3a2 2 0 012-2 2 2 0 012 2v.09a1.65 1.65 0 001 1.51 1.65 1.65 0 001.82-.33l.06-.06a2 2 0 012.83 0 2 2 0 010 2.83l-.06.06A1.65 1.65 0 0019.4 9a1.65 1.65 0 001.51 1H21a2 2 0 012 2 2 2 0 01-2 2h-.09a1.65 1.65 0 00-1.51 1z" />
            </svg>
          </button>

          <div className="fn-rail-divider" />

          <button
            type="button"
            className="fn-rail-btn"
            data-label={`退出登录 (${user?.username || ''})`}
            onClick={handleLogout}
          >
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4" />
              <polyline points="16 17 21 12 16 7" />
              <line x1="21" y1="12" x2="9" y2="12" />
            </svg>
          </button>
        </div>
      </aside>

      {/* ── Right Soft-Matter Workspace ── */}
      <div className="fn-workspace">
        {/* Sticky Floating Liquid Frosted Glass Header */}
        <header className="fn-topbar-wrap">
          <div className="fn-topbar-glass">
            {/* Row 1: Identity + Status & Quick Actions */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                flexWrap: 'wrap',
              }}
            >
              {/* Brand Identity */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <span
                  style={{
                    fontSize: 15,
                    fontWeight: 700,
                    letterSpacing: '-0.03em',
                    color: 'var(--obsidian)',
                  }}
                >
                  CV Auto Trainer
                </span>
                <span className="fn-eyebrow" style={{ paddingLeft: 8, borderLeft: '1px solid rgba(24,32,48,0.12)' }}>
                  VISION OPS WORKBENCH
                </span>
              </div>

              {/* Right Controls */}
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                {gpuInfo && (
                  <button
                    onClick={() => refreshHardware(true)}
                    title={gpuInfo.warning || `点击刷新算力状态 · PyTorch ${gpuInfo.torchVersion || ''}`}
                    className={
                      gpuInfo.cudaMismatch
                        ? 'badge badge-red'
                        : gpuInfo.device === 'cuda' || gpuInfo.device === 'mps'
                          ? 'badge badge-volt'
                          : 'badge'
                    }
                    style={{
                      cursor: 'pointer',
                      border: 'none',
                      padding: '5px 11px',
                      background: gpuInfo.cudaMismatch
                        ? undefined
                        : gpuInfo.device === 'cuda' || gpuInfo.device === 'mps'
                          ? undefined
                          : 'rgba(245, 158, 11, 0.14)',
                      color: gpuInfo.cudaMismatch
                        ? undefined
                        : gpuInfo.device === 'cuda' || gpuInfo.device === 'mps'
                          ? undefined
                          : '#92400e',
                    }}
                  >
                    <span
                      style={{
                        width: 6,
                        height: 6,
                        borderRadius: '50%',
                        background: 'currentColor',
                      }}
                    />
                    {gpuInfo.cudaMismatch
                      ? 'CUDA 未启用（显卡闲置）'
                      : gpuInfo.device === 'cuda'
                        ? `GPU · ${gpuInfo.name || 'CUDA'} (${gpuInfo.totalMemoryGB || '?'}GB)`
                        : gpuInfo.device === 'mps'
                          ? `MPS (${gpuInfo.totalMemoryGB || '?'}GB)`
                          : 'CPU 算力模式'}
                  </button>
                )}

                {taskId && (
                  <button
                    className="btn btn-secondary btn-sm"
                    onClick={handleManualSave}
                    title="保存当前任务进度到服务端，方便换电脑或下次继续"
                  >
                    {saveFeedback || '保存进度'}
                  </button>
                )}

                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => setShowTasks(true)}
                >
                  我的任务
                </button>

                <button
                  className="btn btn-secondary btn-sm"
                  onClick={() => openSettingsModal('vlm')}
                >
                  设置
                </button>

                <button
                  type="button"
                  onClick={() => setShowChangePassword(true)}
                  title="点击修改登录密码"
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                    padding: '4px 10px',
                    background: 'rgba(23, 27, 32, 0.06)',
                    border: '1px solid rgba(23, 27, 32, 0.08)',
                    borderRadius: 999,
                    fontSize: 12,
                    fontWeight: 500,
                    color: 'var(--gray-700)',
                    cursor: 'pointer',
                  }}
                >
                  <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <rect x="3" y="11" width="18" height="11" rx="2" ry="2" />
                    <path d="M7 11V7a5 5 0 0 1 10 0v4" />
                  </svg>
                  <span>{user?.username}</span>
                  {user?.role === 'admin' && (
                    <span
                      style={{
                        fontSize: 9.5,
                        fontWeight: 700,
                        padding: '1px 6px',
                        background: 'var(--obsidian)',
                        color: 'var(--neon-volt)',
                        borderRadius: 999,
                        letterSpacing: '0.04em',
                      }}
                    >
                      ADMIN
                    </span>
                  )}
                </button>

                <button
                  className="btn btn-ghost btn-sm"
                  style={{ padding: '5px 8px', color: 'var(--gray-500)' }}
                  onClick={handleLogout}
                  title="退出登录"
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M9 21H5a2 2 0 01-2-2V5a2 2 0 012-2h4" />
                    <polyline points="16 17 21 12 16 7" />
                    <line x1="21" y1="12" x2="9" y2="12" />
                  </svg>
                </button>
              </div>
            </div>

            {/* Row 2: Capsule Workflow Stepper */}
            <div style={{ overflowX: 'auto' }}>
              <nav className="workflow-nav" style={{ display: 'inline-flex', minWidth: '100%' }}>
                {visibleStages.map((s, i) => {
                  const isActive = s.key === stage
                  const isCompleted = activeIndex > i || completedStages.includes(s.key)
                  const isLast = i === visibleStages.length - 1
                  const canJump = Boolean(taskId) && (isCompleted || isActive)

                  return (
                    <div key={s.key} className="flex items-center">
                      <div
                        className={`workflow-step ${isActive ? 'active' : isCompleted ? 'completed' : ''}`}
                        style={{ cursor: canJump ? 'pointer' : 'default' }}
                        onClick={() => { if (canJump && !isActive) setStage(s.key) }}
                        title={canJump ? `切换到：${s.label}` : s.label}
                      >
                        <div className="workflow-step-dot" />
                        {s.label}
                      </div>
                      {!isLast && (
                        <svg
                          width="11"
                          height="11"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke={isCompleted ? 'rgba(55, 99, 192, 0.45)' : 'rgba(127, 136, 153, 0.35)'}
                          strokeWidth="2.2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          style={{ flexShrink: 0, margin: '0 1px' }}
                        >
                          <path d="M9 18l6-6-6-6" />
                        </svg>
                      )}
                    </div>
                  )
                })}
              </nav>
            </div>
          </div>
        </header>

        {/* ── Main Content ── */}
        <main style={{ flex: 1, padding: '24px 28px 72px' }}>
          <div style={{ width: '100%', maxWidth: 'var(--fn-content-max)', margin: '0 auto' }}>
            {gpuInfo?.cudaMismatch && gpuInfo.warning && (
              <div
                style={{
                  marginBottom: 16,
                  padding: '12px 16px',
                  borderRadius: 14,
                  background: 'rgba(229, 83, 61, 0.10)',
                  border: '1px solid rgba(229, 83, 61, 0.30)',
                  color: '#b8321e',
                  fontSize: 13,
                  lineHeight: 1.6,
                }}
              >
                <strong>⚠️ 显卡未生效告警：</strong>{gpuInfo.warning}
              </div>
            )}

            {/* VLM / 推理大模型配置提醒 */}
            {loadedFromServer && needsAiBannerStage && !dismissedAiNotice && !hasVlmConfigured && (
              <div
                className="card-section animate-fade-in"
                style={{
                  marginBottom: 18,
                  padding: '14px 18px',
                  background: 'linear-gradient(145deg, rgba(255, 251, 235, 0.96) 0%, rgba(254, 243, 199, 0.88) 100%)',
                  border: '1px solid rgba(217, 119, 6, 0.32)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 16,
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ flex: 1, minWidth: 260 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4, flexWrap: 'wrap' }}>
                    <span style={{ fontSize: 13.5, fontWeight: 700, color: '#92400e' }}>
                      ⚠️ 尚未配置 VLM 视觉大模型 API Key
                    </span>
                    <span className="badge" style={{ background: 'rgba(217, 119, 6, 0.14)', color: '#92400e', fontSize: 10.5 }}>
                      影响 AI 理解与需求协商
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: '#78350f', lineHeight: 1.55 }}>
                    <strong>需要 VLM 的环节</strong>：样板图自动理解、AI 多轮需求协商、深度方案规划与报告解读；
                    <strong>推理大模型（如 DeepSeek-R1）为可选增强</strong>，不配会自动回退 VLM。
                    如果暂不配置，也可跳过 VLM，走「手动类别 + 离线规则模板 + 本地打标/训练」闭环。
                  </div>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-cobalt btn-sm"
                    onClick={() => openSettingsModal('vlm')}
                  >
                    立即配置 VLM
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => openSettingsModal('reasoning')}
                  >
                    配置推理模型（可选）
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setDismissedAiNotice(true)}
                    style={{ color: '#92400e' }}
                  >
                    暂不配置，离线继续
                  </button>
                </div>
              </div>
            )}

            {loadedFromServer && needsAiBannerStage && !dismissedAiNotice && hasVlmConfigured && settings.reasoningEnabled && !hasReasoningConfigured && (
              <div
                style={{
                  marginBottom: 16,
                  padding: '10px 16px',
                  borderRadius: 14,
                  background: 'rgba(55, 99, 192, 0.08)',
                  border: '1px solid rgba(55, 99, 192, 0.22)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 12,
                  flexWrap: 'wrap',
                  fontSize: 12.5,
                  color: '#244896',
                }}
              >
                <span>
                  💡 <strong>提示：</strong>已开启推理增强模型（DeepSeek-R1 / QwQ 等）但未填写 API Key，需求协商将自动回退使用已配置的 VLM 主模型。
                </span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => openSettingsModal('reasoning')}
                  >
                    去配置推理模型
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => setDismissedAiNotice(true)}
                  >
                    知道了
                  </button>
                </div>
              </div>
            )}
            <div key={stage} className="animate-fade-in">
              {stage === 'upload' && <Upload />}
              {stage === 'intent_confirm' && <IntentConfirm />}
              {stage === 'algorithm_plan' && <AlgorithmPlan />}
              {stage === 'environment' && <EnvironmentPrep />}
              {stage === 'manual_annotation' && <ManualAnnotation />}
              {stage === 'seed_training' && <SeedTraining />}
              {stage === 'review_auto_labels' && <ReviewAutoLabels />}
              {stage === 'labeling' && <LabelingProgress />}
              {stage === 'augment' && <AugmentConfig />}
              {stage === 'review' && <ReviewSamples />}
              {stage === 'offline_validation' && <OfflineValidation />}
              {stage === 'train_config' && <TrainConfig />}
              {stage === 'training' && <TrainingMonitor />}
              {stage === 'video_inference' && <VideoInferenceDemo />}
              {stage === 'delivery' && <Delivery />}
            </div>
          </div>
        </main>
      </div>

      {/* ── Fieldnote Rail Phase Popover ── */}
      {openRailGroup && (() => {
        const meta = RAIL_GROUPS.find((g) => g.key === openRailGroup)!
        const groupStages = visibleStages
          .map((s, idx) => ({ ...s, idx }))
          .filter((s) => s.group === openRailGroup)
        const anyUnlocked = groupStages.some((s) => canAccessStage(s.key, s.idx))
        return (
          <>
            <div
              style={{ position: 'fixed', top: 0, right: 0, bottom: 0, left: 68, zIndex: 115 }}
              onClick={() => setOpenRailGroup(null)}
            />
            <div
              className="fn-glass-modal animate-fade-in-scale"
              style={{
                position: 'fixed',
                left: 80,
                top: 72,
                width: 288,
                zIndex: 140,
                padding: 16,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 8, marginBottom: 10 }}>
                <div>
                  <div className="fn-eyebrow" style={{ marginBottom: 2 }}>WORKFLOW PHASE</div>
                  <div style={{ fontSize: 15, fontWeight: 700, color: 'var(--obsidian)' }}>{meta.title}</div>
                  <div style={{ fontSize: 11.5, color: 'var(--gray-500)', marginTop: 2, lineHeight: 1.45 }}>{meta.desc}</div>
                </div>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  style={{ padding: '2px 7px', fontSize: 15 }}
                  onClick={() => setOpenRailGroup(null)}
                >
                  ×
                </button>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                {groupStages.map((s) => {
                  const isCurrent = s.key === stage
                  const isUnlocked = canAccessStage(s.key, s.idx)
                  const isDone = activeIndex > s.idx || completedStages.includes(s.key)
                  return (
                    <button
                      key={s.key}
                      type="button"
                      onClick={() => {
                        if (isUnlocked) {
                          setStage(s.key)
                          setOpenRailGroup(null)
                        } else {
                          showNotice(`「${s.label}」需先完成前置流程，或在「我的任务」恢复已有任务`)
                        }
                      }}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: 8,
                        width: '100%',
                        padding: '9px 12px',
                        borderRadius: 12,
                        border: isCurrent
                          ? '1px solid rgba(23,27,32,0.2)'
                          : '1px solid rgba(255,255,255,0.75)',
                        background: isCurrent
                          ? 'var(--obsidian)'
                          : isUnlocked
                            ? 'rgba(255,255,255,0.88)'
                            : 'rgba(230,234,241,0.55)',
                        color: isCurrent
                          ? '#f4f6fa'
                          : isUnlocked
                            ? 'var(--obsidian)'
                            : 'var(--gray-400)',
                        fontSize: 13,
                        fontWeight: isCurrent ? 600 : 500,
                        cursor: isUnlocked ? 'pointer' : 'not-allowed',
                        textAlign: 'left',
                        transition: 'all 0.15s ease',
                      }}
                    >
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                        <span
                          style={{
                            width: 7,
                            height: 7,
                            borderRadius: '50%',
                            background: isCurrent
                              ? 'var(--neon-volt)'
                              : isDone
                                ? 'var(--cobalt)'
                                : 'var(--gray-300)',
                            boxShadow: isCurrent ? '0 0 8px var(--neon-volt-glow)' : 'none',
                          }}
                        />
                        {s.label}
                      </span>
                      <span style={{ fontSize: 11, opacity: isCurrent ? 0.9 : 0.75 }}>
                        {isCurrent ? '当前' : isDone ? '可跳转 →' : '未解锁'}
                      </span>
                    </button>
                  )
                })}
              </div>

              {!anyUnlocked && (
                <div
                  style={{
                    marginTop: 12,
                    padding: '10px 11px',
                    borderRadius: 12,
                    background: 'rgba(55, 99, 192, 0.08)',
                    border: '1px solid rgba(55, 99, 192, 0.18)',
                    fontSize: 11.5,
                    color: 'var(--gray-600)',
                    lineHeight: 1.5,
                  }}
                >
                  <div>{taskId ? '当前任务尚未推进到此阶段，完成前置步骤后将自动解锁。' : '当前尚未创建任务，可先在「需求录入」上传素材，或直接恢复历史任务：'}</div>
                  <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
                    <button
                      type="button"
                      className="btn btn-cobalt btn-sm"
                      onClick={() => {
                        setOpenRailGroup(null)
                        setShowTasks(true)
                      }}
                    >
                      打开「我的任务」
                    </button>
                    {stage !== 'upload' && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setOpenRailGroup(null)
                          setStage('upload')
                        }}
                      >
                        去需求录入
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          </>
        )
      })()}

      {/* ── Floating Rail Notice Toast ── */}
      {railToast && (
        <div
          className="fn-glass-panel animate-fade-in"
          style={{
            position: 'fixed',
            bottom: 24,
            left: '50%',
            transform: 'translateX(-50%)',
            zIndex: 250,
            padding: '10px 18px',
            borderRadius: 999,
            display: 'inline-flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 12.5,
            fontWeight: 600,
            color: 'var(--obsidian)',
            background: 'rgba(255, 255, 255, 0.94)',
          }}
        >
          <span style={{ width: 8, height: 8, borderRadius: '50%', background: 'var(--neon-volt)', boxShadow: '0 0 8px var(--neon-volt-glow)' }} />
          {railToast}
        </div>
      )}

      {/* ── Settings Modal ── */}
      {settingsModalOpen && (
        <SettingsPanel initialTab={settingsModalTab} onClose={closeSettingsModal} />
      )}
      {/* ── My Tasks & Migration Drawer ── */}
      <TaskDrawer open={showTasks} onClose={() => setShowTasks(false)} />
      {/* ── Change Password Modal ── */}
      {showChangePassword && <ChangePasswordModal onClose={() => setShowChangePassword(false)} />}
    </div>
  )
}

export default App
