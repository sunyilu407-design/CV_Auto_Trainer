import { useState, useEffect } from 'react'
import { useSettingsStore, VlmProvider, VlmApiFormat, ReasoningProvider, type SettingsTab } from '../store/settingsStore'
import { vlmApi, reasoningApi } from '../api/backend'
import ModelCacheTab from './ModelCacheTab'

interface Props {
  onClose: () => void
  initialTab?: SettingsTab
}

const PROVIDER_DEFAULTS: Record<VlmProvider, { baseUrl: string; apiFormat: VlmApiFormat; model: string }> = {
  qwen: { baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1', apiFormat: 'openai', model: 'qwen2.5-vl-72b-instruct' },
  openai: { baseUrl: 'https://api.openai.com/v1', apiFormat: 'openai', model: 'gpt-4.1' },
  kimi: { baseUrl: 'https://api.moonshot.cn/v1', apiFormat: 'openai', model: 'kimi-k2.5' },
  minimax: { baseUrl: 'https://api.minimax.chat/v1', apiFormat: 'openai', model: 'MiniMax-M2.7' },
  zhipu: { baseUrl: 'https://open.bigmodel.cn/api/paas/v4', apiFormat: 'openai', model: 'glm-4v-plus' },
  gemini: { baseUrl: 'https://generativelanguage.googleapis.com/v1beta', apiFormat: 'gemini', model: 'gemini-2.5-flash' },
  claude: { baseUrl: 'https://api.anthropic.com/v1', apiFormat: 'anthropic', model: 'claude-sonnet-4-6' },
  local_vllm: { baseUrl: 'http://127.0.0.1:8001/v1', apiFormat: 'openai', model: 'Qwen/Qwen2.5-VL-7B-Instruct' },
  local_ollama: { baseUrl: 'http://127.0.0.1:11434/v1', apiFormat: 'openai', model: 'qwen2.5vl:7b' },
  custom: { baseUrl: '', apiFormat: 'openai', model: '' },
}

const REASONING_PROVIDER_DEFAULTS: Record<ReasoningProvider, { baseUrl: string; model: string; label: string }> = {
  deepseek: { baseUrl: 'https://api.deepseek.com/v1', model: 'deepseek-reasoner', label: 'DeepSeek-R1（推荐 / 国内可达）' },
  openai: { baseUrl: 'https://api.openai.com/v1', model: 'o3-mini', label: 'OpenAI o3-mini' },
  kimi: { baseUrl: 'https://api.moonshot.cn/v1', model: 'kimi-thinking-preview', label: 'Kimi (k1.5 thinking)' },
  qwen: { baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1', model: 'qwq-plus', label: '通义千问 QwQ' },
  zhipu: { baseUrl: 'https://open.bigmodel.cn/api/paas/v4', model: 'glm-zero-preview', label: '智谱 GLM-Zero' },
  custom: { baseUrl: '', model: '', label: '自定义 / 中转代理' },
}

export default function SettingsPanel({ onClose, initialTab = 'vlm' }: Props) {
  const { settings, setSettings, saveSettings } = useSettingsStore()
  const [activeTab, setActiveTab] = useState<SettingsTab>(initialTab)
  useEffect(() => {
    setActiveTab(initialTab)
  }, [initialTab])
  const [saving, setSaving] = useState(false)
  const [saveSuccessOpen, setSaveSuccessOpen] = useState(false)
  const [testing, setTesting] = useState(false)
  const [testResult, setTestResult] = useState<{ success: boolean; message: string } | null>(null)
  const [reasoningTesting, setReasoningTesting] = useState(false)
  const [reasoningTestResult, setReasoningTestResult] = useState<{ success: boolean; message: string } | null>(null)

  const handleProviderChange = (provider: VlmProvider) => {
    const defaults = PROVIDER_DEFAULTS[provider]
    setSettings({
      vlmProvider: provider,
      vlmBaseUrl: defaults.baseUrl,
      vlmApiFormat: defaults.apiFormat,
      vlmModel: defaults.model,
    })
    setTestResult(null)
  }

  const handleTest = async () => {
    setTesting(true)
    setTestResult(null)
    try {
      const result = await vlmApi.test({
        provider: settings.vlmProvider,
        base_url: settings.vlmBaseUrl,
        api_key: settings.vlmApiKey,
        api_format: settings.vlmApiFormat,
        model: settings.vlmModel,
      })
      setTestResult(result)
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : '测试失败'
      setTestResult({ success: false, message: msg })
    } finally {
      setTesting(false)
    }
  }

  const handleReasoningProviderChange = (provider: ReasoningProvider) => {
    const defaults = REASONING_PROVIDER_DEFAULTS[provider]
    setSettings({
      reasoningProvider: provider,
      reasoningBaseUrl: defaults.baseUrl,
      reasoningModel: defaults.model,
    })
    setReasoningTestResult(null)
  }

  const handleReasoningTest = async () => {
    setReasoningTesting(true)
    setReasoningTestResult(null)
    try {
      const result = await reasoningApi.test({
        provider: settings.reasoningProvider,
        base_url: settings.reasoningBaseUrl,
        api_key: settings.reasoningApiKey,
        model: settings.reasoningModel,
      })
      setReasoningTestResult(result)
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : '测试失败'
      setReasoningTestResult({ success: false, message: msg })
    } finally {
      setReasoningTesting(false)
    }
  }

  const handleSave = async () => {
    setSaving(true)
    try {
      const result = await saveSettings(settings)
      if (result.success) {
        setTestResult(null)
        setSaveSuccessOpen(true)
      } else {
        setTestResult({ success: false, message: result.message })
      }
    } finally {
      setSaving(false)
    }
  }

  const tabs: { key: 'vlm' | 'reasoning' | 'cloud' | 'general' | 'cache'; label: string }[] = [
    { key: 'vlm', label: 'VLM' },
    { key: 'reasoning', label: '推理模型' },
    { key: 'cloud', label: '云端训练' },
    { key: 'general', label: '全局' },
    { key: 'cache', label: '模型缓存' },
  ]

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        background: 'rgba(19, 24, 34, 0.36)',
        backdropFilter: 'blur(8px)',
        WebkitBackdropFilter: 'blur(8px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        zIndex: 1000,
        padding: 16,
        animation: 'fadeIn 0.15s ease-out',
      }}
      onClick={(e) => { if (e.target === e.currentTarget) onClose() }}
    >
      <div
        className="fn-glass-modal"
        style={{
          width: 590,
          maxWidth: '100%',
          maxHeight: '86vh',
          overflow: 'hidden',
          display: 'flex',
          flexDirection: 'column',
          position: 'relative',
          animation: 'fadeInScale 0.2s ease-out',
        }}
      >
        {saveSuccessOpen && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(255,255,255,0.96)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: 24,
              zIndex: 1,
            }}
          >
            <div
              style={{
                width: '100%',
                maxWidth: 360,
                padding: '28px 24px',
                borderRadius: 12,
                border: '1px solid var(--gray-100)',
                background: '#fff',
                boxShadow: '0 12px 32px rgba(0,0,0,0.08)',
                textAlign: 'center',
              }}
            >
              <div
                style={{
                  width: 52,
                  height: 52,
                  borderRadius: '50%',
                  margin: '0 auto 16px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: 'rgba(22,163,74,0.08)',
                  color: '#16a34a',
                }}
              >
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <polyline points="20 6 9 17 4 12" />
                </svg>
              </div>
              <h3 style={{ margin: 0, fontSize: 18, fontWeight: 600, color: 'var(--gray-900)' }}>设置已保存</h3>
              <p style={{ margin: '8px 0 0', fontSize: 13, lineHeight: 1.6, color: 'var(--gray-400)' }}>
                当前配置已经成功写入，点击确定关闭设置面板。
              </p>
              <div style={{ marginTop: 22, display: 'flex', justifyContent: 'center' }}>
                <button
                  className="btn btn-primary"
                  onClick={onClose}
                  style={{ minWidth: 120, padding: '8px 20px' }}
                >
                  确定
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Header */}
        <div
          style={{
            padding: '18px 22px 12px',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <div>
            <div className="fn-eyebrow" style={{ marginBottom: 2 }}>SYSTEM CONFIGURATION</div>
            <h2 style={{ fontSize: 17, fontWeight: 700, margin: 0, color: 'var(--obsidian)' }}>系统设置</h2>
          </div>
          <button
            onClick={onClose}
            className="btn btn-secondary btn-sm"
            style={{
              width: 30,
              height: 30,
              padding: 0,
              fontSize: 16,
            }}
          >
            ×
          </button>
        </div>

        {/* Capsule Glass Tabs */}
        <div style={{ padding: '0 22px 14px', borderBottom: '1px solid rgba(24, 32, 48, 0.08)' }}>
          <div
            style={{
              display: 'flex',
              gap: 4,
              padding: 4,
              borderRadius: 999,
              background: 'rgba(220, 225, 234, 0.7)',
              border: '1px solid rgba(255, 255, 255, 0.72)',
            }}
          >
            {tabs.map(({ key, label }) => {
              const isActive = activeTab === key
              return (
                <button
                  key={key}
                  onClick={() => setActiveTab(key)}
                  style={{
                    flex: 1,
                    padding: '7px 10px',
                    borderRadius: 999,
                    background: isActive ? 'var(--obsidian)' : 'transparent',
                    border: 'none',
                    color: isActive ? '#f4f6fa' : 'var(--gray-600)',
                    fontWeight: isActive ? 600 : 500,
                    fontSize: 12.5,
                    cursor: 'pointer',
                    boxShadow: isActive ? '0 4px 12px rgba(23, 27, 32, 0.20)' : 'none',
                    transition: 'all 0.16s ease',
                  }}
                >
                  {label}
                </button>
              )
            })}
          </div>
        </div>

        {/* Content */}
        <div style={{ padding: 20, overflowY: 'auto', flex: 1 }}>

          {/* ── VLM Tab ── */}
          {activeTab === 'vlm' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div
                style={{
                  padding: '10px 12px',
                  borderRadius: 10,
                  background: 'rgba(55, 99, 192, 0.07)',
                  border: '1px solid rgba(55, 99, 192, 0.2)',
                  fontSize: 12,
                  lineHeight: 1.65,
                  color: 'var(--gray-700)',
                }}
              >
                <strong style={{ color: 'var(--cobalt)' }}>统一视觉底座（云端 / 本地二合一）：</strong>
                此处配置的同一套 VLM 将同时驱动 <strong>① 需求理解与方案预演、② 统一 VLM 中文自动打标、③ 统一 VLM 五维度智能质检</strong>。
                服务器未定型时先配云端 API（推荐通义千问 Qwen2.5-VL / Gemini）；定好 GPU 服务器后只需切到「本地 vLLM / Ollama」即可无缝转内网免费跑。
              </div>

              <div className="form-group">
                <label className="form-label">VLM Provider（支持云端 API 与本地自托管）</label>
                <select
                  className="input"
                  value={settings.vlmProvider}
                  onChange={(e) => handleProviderChange(e.target.value as VlmProvider)}
                >
                  <optgroup label="云端多模态 API">
                    <option value="qwen">通义千问视觉 Qwen2.5-VL（推荐：中文定位与质检强）</option>
                    <option value="gemini">Google Gemini (gemini-2.5-flash)</option>
                    <option value="openai">OpenAI (gpt-4.1 / gpt-4o)</option>
                    <option value="kimi">Kimi (kimi-k2.5)</option>
                    <option value="zhipu">智谱 GLM-4V</option>
                    <option value="minimax">MiniMax</option>
                    <option value="claude">Anthropic Claude</option>
                    <option value="custom">自定义 / 中转代理</option>
                  </optgroup>
                  <optgroup label="本地 / 内网 GPU 自托管（免 Key，零改动无缝切换）">
                    <option value="local_vllm">本地 / 内网 vLLM（Qwen2.5-VL / Qwen3-VL）</option>
                    <option value="local_ollama">本地 / 内网 Ollama（qwen2.5vl:7b）</option>
                  </optgroup>
                </select>
              </div>

              {(settings.vlmProvider === 'custom' || settings.vlmProvider === 'local_vllm' || settings.vlmProvider === 'local_ollama' || settings.vlmProvider === 'qwen' || settings.vlmProvider === 'claude' || settings.vlmProvider === 'openai' || settings.vlmProvider === 'kimi' || settings.vlmProvider === 'minimax' || settings.vlmProvider === 'zhipu' || settings.vlmProvider === 'gemini') && (
                <>
                  <div className="form-group">
                    <label className="form-label">API 格式</label>
                    <select
                      className="input"
                      value={settings.vlmApiFormat}
                      onChange={(e) => setSettings({ vlmApiFormat: e.target.value as VlmApiFormat })}
                    >
                      <option value="openai">OpenAI 兼容 (/v1/chat/completions)</option>
                      <option value="anthropic">Anthropic (/v1/messages)</option>
                      <option value="gemini">Google Gemini</option>
                    </select>
                  </div>
                  <div className="form-group">
                    <label className="form-label">模型名称</label>
                    <input
                      className="input"
                      value={settings.vlmModel}
                      onChange={(e) => setSettings({ vlmModel: e.target.value })}
                      placeholder="如 gpt-4o-2024-11-20"
                    />
                  </div>
                </>
              )}

              <div className="form-group">
                <label className="form-label">Base URL</label>
                <input
                  className="input"
                  value={settings.vlmBaseUrl}
                  onChange={(e) => setSettings({ vlmBaseUrl: e.target.value })}
                  placeholder="https://api.openai.com/v1"
                />
              </div>

              <div className="form-group">
                <label className="form-label">
                  API Key{(settings.vlmProvider === 'local_vllm' || settings.vlmProvider === 'local_ollama') ? '（本地服务可留空）' : ''}
                </label>
                <input
                  type="password"
                  className="input"
                  value={settings.vlmApiKey}
                  onChange={(e) => setSettings({ vlmApiKey: e.target.value })}
                  placeholder={(settings.vlmProvider === 'local_vllm' || settings.vlmProvider === 'local_ollama') ? '本地 Ollama / vLLM 可留空或填 EMPTY' : 'sk-...'}
                />
              </div>

              {/* Test Connection */}
              <div
                style={{
                  display: 'flex',
                  gap: 12,
                  alignItems: 'center',
                  padding: '12px 14px',
                  background: 'var(--gray-50)',
                  borderRadius: 8,
                  border: '1px solid var(--gray-100)',
                }}
              >
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={handleTest}
                  disabled={
                    testing ||
                    (!settings.vlmApiKey &&
                      settings.vlmProvider !== 'local_vllm' &&
                      settings.vlmProvider !== 'local_ollama' &&
                      !/localhost|127\.0\.0\.1|host\.docker\.internal|:11434/i.test(settings.vlmBaseUrl || ''))
                  }
                  style={{ flexShrink: 0 }}
                >
                  {testing ? (
                    <>
                      <div className="spinner" />
                      测试中...
                    </>
                  ) : (
                    <>
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                      测试连接
                    </>
                  )}
                </button>
                {testResult && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    {testResult.success ? (
                      <>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#16a34a" strokeWidth="2"><polyline points="20 6 9 17 4 12"/></svg>
                        <span style={{ fontSize: 12, color: '#16a34a', fontWeight: 500 }}>{testResult.message}</span>
                      </>
                    ) : (
                      <>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--ship-red)" strokeWidth="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                        <span style={{ fontSize: 12, color: 'var(--ship-red)', fontWeight: 500 }}>{testResult.message}</span>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── Reasoning Tab ── */}
          {activeTab === 'reasoning' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div
                style={{
                  padding: '10px 12px',
                  borderRadius: 8,
                  background: 'rgba(59,130,246,0.06)',
                  border: '1px solid rgba(59,130,246,0.18)',
                  fontSize: 12,
                  lineHeight: 1.7,
                  color: 'var(--gray-600)',
                }}
              >
                <strong style={{ color: 'var(--develop-blue)' }}>推理模型用途：</strong>在「需求确认 → 算法方案」之间，对 VLM 给出的类别词做二次归一化，把抽象/状态词替换成开放词检测模型（YOLOE-26 / Grounding DINO）友好的英文物体词，显著提升首轮自动打标召回。未配置时主流程不受影响（会跳过这一步）。
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '12px 14px',
                  background: 'var(--gray-50)',
                  borderRadius: 8,
                  border: '1px solid var(--gray-100)',
                }}
              >
                <div>
                  <p style={{ fontSize: 13, fontWeight: 500, margin: 0 }}>启用推理模型决策层</p>
                  <p style={{ fontSize: 11, color: 'var(--gray-400)', margin: '2px 0 0' }}>关闭后类别归一化将完全跳过</p>
                </div>
                <label style={{ cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={settings.reasoningEnabled}
                    onChange={(e) => setSettings({ reasoningEnabled: e.target.checked })}
                    style={{ width: 0, height: 0, opacity: 0, position: 'absolute' }}
                  />
                  <div
                    style={{
                      width: 36,
                      height: 20,
                      borderRadius: 10,
                      background: settings.reasoningEnabled ? 'var(--develop-blue)' : 'var(--gray-200)',
                      position: 'relative',
                      transition: 'all 0.2s ease',
                      cursor: 'pointer',
                    }}
                  >
                    <div
                      style={{
                        width: 14,
                        height: 14,
                        borderRadius: '50%',
                        background: '#fff',
                        position: 'absolute',
                        top: 3,
                        left: settings.reasoningEnabled ? 19 : 3,
                        transition: 'left 0.2s ease',
                        boxShadow: '0 1px 2px rgba(0,0,0,0.15)',
                      }}
                    />
                  </div>
                </label>
              </div>

              <div className="form-group">
                <label className="form-label">推理模型 Provider</label>
                <select
                  className="input"
                  value={settings.reasoningProvider}
                  onChange={(e) => handleReasoningProviderChange(e.target.value as ReasoningProvider)}
                  disabled={!settings.reasoningEnabled}
                >
                  {(Object.entries(REASONING_PROVIDER_DEFAULTS) as [ReasoningProvider, { label: string }][]).map(
                    ([k, v]) => (
                      <option key={k} value={k}>{v.label}</option>
                    ),
                  )}
                </select>
              </div>

              <div className="form-group">
                <label className="form-label">模型名称</label>
                <input
                  className="input"
                  value={settings.reasoningModel}
                  onChange={(e) => setSettings({ reasoningModel: e.target.value })}
                  disabled={!settings.reasoningEnabled}
                  placeholder="如 deepseek-reasoner / o3-mini"
                />
              </div>

              <div className="form-group">
                <label className="form-label">Base URL</label>
                <input
                  className="input"
                  value={settings.reasoningBaseUrl}
                  onChange={(e) => setSettings({ reasoningBaseUrl: e.target.value })}
                  disabled={!settings.reasoningEnabled}
                  placeholder="https://api.deepseek.com/v1"
                />
                <p style={{ fontSize: 11, color: 'var(--gray-400)', margin: '4px 0 0' }}>
                  须为 OpenAI 兼容的 chat/completions 端点（DeepSeek / OpenAI / Kimi / Qwen / 智谱 / 中转代理均可）
                </p>
              </div>

              <div className="form-group">
                <label className="form-label">API Key</label>
                <input
                  type="password"
                  className="input"
                  value={settings.reasoningApiKey}
                  onChange={(e) => setSettings({ reasoningApiKey: e.target.value })}
                  disabled={!settings.reasoningEnabled}
                  placeholder="sk-..."
                />
              </div>

              <div
                style={{
                  display: 'flex',
                  gap: 12,
                  alignItems: 'center',
                  padding: '12px 14px',
                  background: 'var(--gray-50)',
                  borderRadius: 8,
                  border: '1px solid var(--gray-100)',
                }}
              >
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={handleReasoningTest}
                  disabled={reasoningTesting || !settings.reasoningEnabled || !settings.reasoningApiKey}
                  style={{ flexShrink: 0 }}
                >
                  {reasoningTesting ? (
                    <>
                      <div className="spinner" />
                      测试中...
                    </>
                  ) : (
                    <>
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                      测试连接
                    </>
                  )}
                </button>
                {reasoningTestResult && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    {reasoningTestResult.success ? (
                      <>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#16a34a" strokeWidth="2"><polyline points="20 6 9 17 4 12"/></svg>
                        <span style={{ fontSize: 12, color: '#16a34a', fontWeight: 500 }}>{reasoningTestResult.message}</span>
                      </>
                    ) : (
                      <>
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--ship-red)" strokeWidth="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
                        <span style={{ fontSize: 12, color: 'var(--ship-red)', fontWeight: 500 }}>{reasoningTestResult.message}</span>
                      </>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ── Cloud Tab ── */}
          {activeTab === 'cloud' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="form-group">
                <label className="form-label">云端提供商</label>
                <select
                  className="input"
                  value={settings.cloudProvider}
                  onChange={(e) => setSettings({ cloudProvider: e.target.value as typeof settings.cloudProvider })}
                >
                  <option value="generic">通用 SSH（阿里云/腾讯云/AWS/自有服务器）</option>
                  <option value="autodl">AutoDL（自动创建/销毁 GPU 实例）</option>
                </select>
              </div>

              {settings.cloudProvider === 'generic' ? (
                <>
                  <div style={{ display: 'flex', gap: 12 }}>
                    <div style={{ flex: 2 }} className="form-group">
                      <label className="form-label">SSH Host</label>
                      <input className="input" value={settings.sshHost} onChange={(e) => setSettings({ sshHost: e.target.value })} placeholder="123.45.67.89" />
                    </div>
                    <div style={{ flex: 1 }} className="form-group">
                      <label className="form-label">端口</label>
                      <input type="number" className="input" value={settings.sshPort} onChange={(e) => setSettings({ sshPort: Number(e.target.value) })} />
                    </div>
                  </div>
                  <div className="form-group">
                    <label className="form-label">SSH 用户名</label>
                    <input className="input" value={settings.sshUsername} onChange={(e) => setSettings({ sshUsername: e.target.value })} placeholder="root" />
                  </div>
                  <div className="form-group">
                    <label className="form-label">SSH 密码</label>
                    <input type="password" className="input" value={settings.sshPassword} onChange={(e) => setSettings({ sshPassword: e.target.value })} placeholder="密码或私钥二选一" />
                  </div>
                  <div className="form-group">
                    <label className="form-label">SSH 私钥路径</label>
                    <input className="input" value={settings.sshPrivateKeyPath} onChange={(e) => setSettings({ sshPrivateKeyPath: e.target.value })} placeholder="~/.ssh/id_rsa" />
                  </div>
                  <div className="form-group">
                    <label className="form-label">远程工作目录</label>
                    <input className="input" value={settings.remoteWorkDir} onChange={(e) => setSettings({ remoteWorkDir: e.target.value })} placeholder="/root/workspace" />
                  </div>
                </>
              ) : (
                <div className="form-group">
                  <label className="form-label">AutoDL Token</label>
                  <input
                    type="password"
                    className="input"
                    value={settings.autodlToken}
                    onChange={(e) => setSettings({ autodlToken: e.target.value })}
                    placeholder="AutoDL API Token"
                  />
                  <p style={{ fontSize: 12, color: 'var(--gray-400)', marginTop: 4 }}>请在 AutoDL 控制台 → API Token 中获取</p>
                </div>
              )}
            </div>
          )}

          {/* ── General Tab ── */}
          {activeTab === 'general' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              {[
                { key: 'defaultTrainMode', label: '默认训练模式', options: [{ value: 'local', label: '本地训练' }, { value: 'cloud', label: '云端训练' }] },
                { key: 'defaultModel', label: '默认训练底座', options: [{ value: 'yolo26s.pt', label: 'YOLO26s（2026 推荐 · 无 NMS 最优性价比）' }, { value: 'yolo11n.pt', label: 'YOLO11n' }, { value: 'yolo11s.pt', label: 'YOLO11s（稳健通用）' }, { value: 'yolo11m.pt', label: 'YOLO11m' }, { value: 'yolo26s-seg.pt', label: 'YOLO26s-Seg（实例分割）' }, { value: 'rfdetr-small', label: 'RF-DETR Small（Transformer · 复杂工业场景）' }, { value: 'rtdetr-l.pt', label: 'RT-DETR-L' }] },
                { key: 'defaultAugmentStrength', label: '默认增强强度', options: [{ value: 'light', label: '轻度' }, { value: 'medium', label: '中度（默认）' }, { value: 'heavy', label: '重度' }] },
                {
                  key: 'detectionEngine',
                  label: '打标与定位引擎（主力 YOLOE-26 / 24G 高级 LocateAnything-3B）',
                  options: [
                    { value: 'auto', label: '自动路由（默认主力 YOLOE-26，支持文本 + 视觉参考框）' },
                    { value: 'yoloe', label: 'YOLOE-26（主力推荐 · 文本 + 画框视觉提示，自带分割，CPU/GPU 通用）' },
                    { value: 'locate_anything', label: 'LocateAnything-3B（高级 24G GPU 备选 · 工业难例语义/OCR 定位，需 ≥6GB 显存）' },
                    { value: 'grounding_dino', label: 'Grounding DINO（本地高精度英文开放词，适合复杂描述/小目标）' },
                    { value: 'vlm_api', label: '统一 VLM 中文定位（复用「VLM」设置，支持云端或本地 vLLM/Ollama）' },
                  ],
                },
                {
                  key: 'vqaEngine',
                  label: 'VQA 质检引擎（主力统一 VLM / 24G 高级 Eagle2.5-8B）',
                  options: [
                    { value: 'auto', label: '自动选择（优先统一 VLM，未配置 VLM 时使用本地 Moondream2）' },
                    { value: 'vlm_api', label: '统一 VLM 五维度中文质检（推荐 · 云端 API 或本地 Qwen2.5-VL-7B，免额外显存）' },
                    { value: 'eagle_vqa', label: 'Eagle2.5-8B VQA 质检（高级 24G GPU 备选 · 高分辨率工业质检，需 ≥16GB 显存）' },
                    { value: 'moondream', label: 'Moondream2 五维度质检（离线轻量本地兜底，4~6GB 显存）' },
                  ],
                },
              ].map(({ key, label, options }) => (
                <div key={key} className="form-group">
                  <label className="form-label">{label}</label>
                  <select
                    className="input"
                    value={(settings as unknown as Record<string, unknown>)[key] as string}
                    onChange={(e) => setSettings({ [key]: e.target.value } as unknown as typeof settings)}
                  >
                    {options.map((opt) => <option key={opt.value} value={opt.value}>{opt.label}</option>)}
                  </select>
                </div>
              ))}

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '12px 14px',
                  background: settings.sam2SegEnabled ? 'rgba(10,114,239,0.05)' : 'var(--gray-50)',
                  borderRadius: 8,
                  border: `1px solid ${settings.sam2SegEnabled ? 'rgba(10,114,239,0.25)' : 'var(--gray-100)'}`,
                }}
              >
                <div>
                  <p style={{ fontSize: 13, fontWeight: 500, margin: 0 }}>启用 SAM 2.1 实例分割细化（YOLO-Seg）</p>
                  <p style={{ fontSize: 11, color: 'var(--gray-400)', margin: '2px 0 0', lineHeight: 1.5 }}>
                    打标完成后自动用 SAM 2.1 将矩形框精修为像素级多边形轮廓（适合裂纹/污渍/异形轮廓分割，训练请选 YOLO11-Seg 底座）
                  </p>
                </div>
                <label style={{ cursor: 'pointer', flexShrink: 0, marginLeft: 12 }}>
                  <input
                    type="checkbox"
                    checked={Boolean(settings.sam2SegEnabled)}
                    onChange={(e) => setSettings({ sam2SegEnabled: e.target.checked })}
                  />
                </label>
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '12px 14px',
                  background: 'var(--gray-50)',
                  borderRadius: 8,
                  border: '1px solid var(--gray-100)',
                }}
              >
                <div>
                  <p style={{ fontSize: 13, fontWeight: 500, margin: 0 }}>完成后默认删除原图</p>
                  <p style={{ fontSize: 11, color: 'var(--gray-400)', margin: '2px 0 0' }}>增强完成后自动清理原始图片</p>
                </div>
                <label style={{ cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={settings.defaultDeleteOriginal}
                    onChange={(e) => setSettings({ defaultDeleteOriginal: e.target.checked })}
                    style={{ width: 0, height: 0, opacity: 0, position: 'absolute' }}
                  />
                  <div
                    style={{
                      width: 36,
                      height: 20,
                      borderRadius: 10,
                      background: settings.defaultDeleteOriginal ? 'var(--develop-blue)' : 'var(--gray-200)',
                      position: 'relative',
                      transition: 'all 0.2s ease',
                      cursor: 'pointer',
                    }}
                  >
                    <div
                      style={{
                        width: 14,
                        height: 14,
                        borderRadius: '50%',
                        background: '#fff',
                        position: 'absolute',
                        top: 3,
                        left: settings.defaultDeleteOriginal ? 19 : 3,
                        transition: 'left 0.2s ease',
                        boxShadow: '0 1px 2px rgba(0,0,0,0.15)',
                      }}
                    />
                  </div>
                </label>
              </div>
            </div>
          )}
        </div>

          {/* ── Cache Tab ── */}
          {activeTab === 'cache' && <ModelCacheTab />}

        {/* Footer */}
        <div
          style={{
            padding: '14px 22px',
            borderTop: '1px solid rgba(24, 32, 48, 0.08)',
            display: 'flex',
            gap: 10,
            justifyContent: 'flex-end',
            background: 'rgba(255, 255, 255, 0.45)',
          }}
        >
          <button className="btn btn-secondary" onClick={onClose} style={{ padding: '8px 18px' }}>
            取消
          </button>
          <button
            className="btn btn-cobalt"
            onClick={handleSave}
            disabled={saving}
            style={{ padding: '8px 22px' }}
          >
            {saving ? (
              <>
                <div className="spinner" />
                保存中...
              </>
            ) : '保存设置'}
          </button>
        </div>
      </div>
    </div>
  )
}
