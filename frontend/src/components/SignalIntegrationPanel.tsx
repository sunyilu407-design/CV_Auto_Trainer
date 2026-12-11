import { useEffect, useMemo, useState } from 'react'
import {
  algorithmApi,
  type ModbusMappingItem,
  type SignalConfig,
  type SignalTestResult,
} from '../api/backend'
import { useTaskStore } from '../store/taskStore'

const DEFAULT_SIGNAL_CONFIG: SignalConfig = {
  emit_recovery: true,
  heartbeat_interval_seconds: 30,
  camera_id: 'bay_01',
  webhook: {
    enabled: false,
    url: '',
    secret: '',
    timeout_seconds: 5,
    retry_count: 2,
    include_snapshot: true,
  },
  mqtt: {
    enabled: false,
    host: '127.0.0.1',
    port: 1883,
    topic_prefix: 'oil_depot_vision',
    username: '',
    password: '',
    qos: 1,
  },
  modbus_tcp: {
    enabled: false,
    host: '127.0.0.1',
    port: 502,
    unit_id: 1,
    timeout_seconds: 3,
    mappings: [],
  },
  hard_samples: {
    enabled: true,
    output_dir: 'hard_samples',
    min_conf: 0.25,
    max_conf: 0.45,
    save_on_alert: true,
    cooldown_seconds: 5,
    max_saved: 2000,
  },
}

function mergeSignalConfig(raw?: Partial<SignalConfig> | null): SignalConfig {
  const c = raw || {}
  return {
    ...DEFAULT_SIGNAL_CONFIG,
    ...c,
    webhook: { ...DEFAULT_SIGNAL_CONFIG.webhook, ...(c.webhook || {}) },
    mqtt: { ...DEFAULT_SIGNAL_CONFIG.mqtt, ...(c.mqtt || {}) },
    modbus_tcp: {
      ...DEFAULT_SIGNAL_CONFIG.modbus_tcp,
      ...(c.modbus_tcp || {}),
      mappings: Array.isArray(c.modbus_tcp?.mappings) ? c.modbus_tcp.mappings : [],
    },
    hard_samples: { ...DEFAULT_SIGNAL_CONFIG.hard_samples, ...(c.hard_samples || {}) },
  }
}

interface SignalIntegrationPanelProps {
  taskId: string
  onZipDownloaded?: () => void
}

export default function SignalIntegrationPanel({ taskId, onZipDownloaded }: SignalIntegrationPanelProps) {
  const { algorithmPlan, setAlgorithmPlan } = useTaskStore()

  const existingSignal = useMemo(
    () => mergeSignalConfig(algorithmPlan?.pipeline_config?.signal_config || algorithmPlan?.algorithm_plan?.signal_config),
    [algorithmPlan]
  )
  const eventCodes = useMemo(() => {
    const fromRules = (algorithmPlan?.pipeline_config?.rules || algorithmPlan?.algorithm_plan?.rules || [])
      .map((r) => r.event_code)
      .filter(Boolean)
    return Array.from(new Set(fromRules.length > 0 ? fromRules : ['missing_wheel_chock', 'nozzle_inserted_confirmed']))
  }, [algorithmPlan])

  const [cfg, setCfg] = useState<SignalConfig>(existingSignal)
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [downloadingZip, setDownloadingZip] = useState(false)
  const [saveMsg, setSaveMsg] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [testResult, setTestResult] = useState<SignalTestResult | null>(null)

  useEffect(() => {
    setCfg(existingSignal)
  }, [existingSignal])

  const handleSave = async () => {
    setSaving(true)
    setSaveMsg(null)
    setError(null)
    try {
      const updated = await algorithmApi.updateSignalConfig(taskId, cfg)
      setAlgorithmPlan(updated)
      setSaveMsg('信号对接配置已保存并编译入 pipeline.json，下载部署包即可生效！')
    } catch (e) {
      setError(e instanceof Error ? e.message : '保存信号配置失败')
    } finally {
      setSaving(false)
    }
  }

  const handleTest = async () => {
    setTesting(true)
    setError(null)
    setTestResult(null)
    try {
      const res = await algorithmApi.testSignal(taskId, {
        signal_config: cfg,
        event_code: eventCodes[0] || 'test_signal',
      })
      setTestResult(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : '测试信号发送失败')
    } finally {
      setTesting(false)
    }
  }

  const handleDownloadZip = async () => {
    setDownloadingZip(true)
    setError(null)
    try {
      // 下载前自动保存最新信号配置，确保 ZIP 里的 pipeline.json 与界面一致
      await algorithmApi.updateSignalConfig(taskId, cfg).then(setAlgorithmPlan).catch(() => {})
      const blob = await algorithmApi.downloadPackageZip(taskId)
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `algorithm_bundle_${taskId.slice(0, 8)}.zip`
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
      onZipDownloaded?.()
    } catch (e) {
      setError(e instanceof Error ? e.message : '打包下载失败')
    } finally {
      setDownloadingZip(false)
    }
  }

  const addModbusMapping = () => {
    const next: ModbusMappingItem = {
      event_code: eventCodes[0] || 'missing_wheel_chock',
      function: 'coil',
      address: 100 + cfg.modbus_tcp.mappings.length,
      trigger_value: 1,
      recover_value: 0,
      unit_id: cfg.modbus_tcp.unit_id,
    }
    setCfg((prev) => ({
      ...prev,
      modbus_tcp: { ...prev.modbus_tcp, mappings: [...prev.modbus_tcp.mappings, next] },
    }))
  }

  const updateModbusMapping = (idx: number, patch: Partial<ModbusMappingItem>) => {
    setCfg((prev) => ({
      ...prev,
      modbus_tcp: {
        ...prev.modbus_tcp,
        mappings: prev.modbus_tcp.mappings.map((m, i) => (i === idx ? { ...m, ...patch } : m)),
      },
    }))
  }

  const removeModbusMapping = (idx: number) => {
    setCfg((prev) => ({
      ...prev,
      modbus_tcp: {
        ...prev.modbus_tcp,
        mappings: prev.modbus_tcp.mappings.filter((_, i) => i !== idx),
      },
    }))
  }

  return (
    <div className="card-section" style={{ marginBottom: 20, border: '1.5px solid rgba(10,114,239,0.24)', background: 'linear-gradient(180deg, rgba(10,114,239,0.03) 0%, #fff 100%)' }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', marginBottom: 14 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
            <h3 className="text-heading-sm" style={{ margin: 0 }}>🔌 外部系统信号对接 & 边缘视频流部署包</h3>
            <span className="badge badge-blue">Webhook / MQTT / Modbus PLC / REST</span>
          </div>
          <p style={{ fontSize: 12, color: 'var(--gray-500)', margin: 0, lineHeight: 1.6 }}>
            配置报警与联锁信号通道（支持触发 + 恢复合规信号解除限制），一键导出含留存权重、边缘微服务 `serve_runtime.py`、难例回流与《第三方接口对接文档》的整包 ZIP。
          </p>
        </div>

        <button
          className="btn btn-primary"
          onClick={handleDownloadZip}
          disabled={downloadingZip}
          style={{ padding: '9px 18px', fontSize: 13, fontWeight: 700, flexShrink: 0 }}
        >
          {downloadingZip ? '打包中...' : '📦 一键下载完整部署包 (.zip)'}
        </button>
      </div>

      {/* 基础联锁选项 */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(210px, 1fr))', gap: 10, padding: '10px 12px', borderRadius: 8, background: 'var(--gray-50)', marginBottom: 12 }}>
        <div>
          <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 4 }}>摄像头 / 鹤位编号 (`camera_id`)</label>
          <input
            type="text"
            className="input"
            value={cfg.camera_id}
            onChange={(e) => setCfg({ ...cfg, camera_id: e.target.value })}
            placeholder="如 bay_01"
            style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
          />
        </div>
        <div>
          <label style={{ display: 'block', fontSize: 11, color: 'var(--gray-500)', marginBottom: 4 }}>在线心跳间隔（秒）</label>
          <input
            type="number"
            min="5"
            className="input"
            value={cfg.heartbeat_interval_seconds}
            onChange={(e) => setCfg({ ...cfg, heartbeat_interval_seconds: Math.max(5, Number(e.target.value)) })}
            style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
          />
        </div>
        <div style={{ display: 'flex', alignItems: 'center', paddingTop: 14 }}>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--gray-700)', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={cfg.emit_recovery}
              onChange={(e) => setCfg({ ...cfg, emit_recovery: e.target.checked })}
            />
            合规后发送 `recovered` 解除联锁信号
          </label>
        </div>
      </div>

      {/* 三通道配置网格 */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(270px, 1fr))', gap: 12, marginBottom: 12 }}>
        {/* 1. HTTP Webhook */}
        <div style={{ padding: 12, borderRadius: 8, background: '#fff', border: '1px solid var(--gray-200)' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 8, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={cfg.webhook.enabled}
              onChange={(e) => setCfg({ ...cfg, webhook: { ...cfg.webhook, enabled: e.target.checked } })}
            />
            HTTP Webhook 回调推送
          </label>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <input
              type="text"
              className="input"
              value={cfg.webhook.url}
              onChange={(e) => setCfg({ ...cfg, webhook: { ...cfg.webhook, url: e.target.value } })}
              placeholder="http://外部系统IP:端口/vision/webhook"
              style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
            />
            <input
              type="text"
              className="input"
              value={cfg.webhook.secret}
              onChange={(e) => setCfg({ ...cfg, webhook: { ...cfg.webhook, secret: e.target.value } })}
              placeholder="可选：HMAC-SHA256 签名密钥"
              style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
            />
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 11, color: 'var(--gray-600)', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={cfg.webhook.include_snapshot}
                onChange={(e) => setCfg({ ...cfg, webhook: { ...cfg.webhook, include_snapshot: e.target.checked } })}
              />
              附带告警抓拍图 (`snapshot_base64`)
            </label>
          </div>
        </div>

        {/* 2. MQTT */}
        <div style={{ padding: 12, borderRadius: 8, background: '#fff', border: '1px solid var(--gray-200)' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', marginBottom: 8, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={cfg.mqtt.enabled}
              onChange={(e) => setCfg({ ...cfg, mqtt: { ...cfg.mqtt, enabled: e.target.checked } })}
            />
            MQTT 物联网推送
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: 6, marginBottom: 8 }}>
            <input
              type="text"
              className="input"
              value={cfg.mqtt.host}
              onChange={(e) => setCfg({ ...cfg, mqtt: { ...cfg.mqtt, host: e.target.value } })}
              placeholder="Broker IP"
              style={{ padding: '5px 8px', fontSize: 12 }}
            />
            <input
              type="number"
              className="input"
              value={cfg.mqtt.port}
              onChange={(e) => setCfg({ ...cfg, mqtt: { ...cfg.mqtt, port: Number(e.target.value) } })}
              placeholder="1883"
              style={{ padding: '5px 8px', fontSize: 12 }}
            />
          </div>
          <input
            type="text"
            className="input"
            value={cfg.mqtt.topic_prefix}
            onChange={(e) => setCfg({ ...cfg, mqtt: { ...cfg.mqtt, topic_prefix: e.target.value } })}
            placeholder="主题前缀，如 oil_depot_vision"
            style={{ width: '100%', padding: '5px 8px', fontSize: 12 }}
          />
        </div>

        {/* 3. 现场难例自动回流 */}
        <div style={{ padding: 12, borderRadius: 8, background: 'rgba(245,158,11,0.04)', border: '1px solid rgba(245,158,11,0.35)' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, fontWeight: 700, color: '#92400e', marginBottom: 8, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={cfg.hard_samples.enabled}
              onChange={(e) => setCfg({ ...cfg, hard_samples: { ...cfg.hard_samples, enabled: e.target.checked } })}
            />
            🔁 现场难例自动回流 (`hard_samples/`)
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, marginBottom: 6 }}>
            <div>
              <span style={{ fontSize: 10, color: '#92400e' }}>低分下限</span>
              <input
                type="number"
                step="0.05"
                min="0.05"
                max="0.9"
                className="input"
                value={cfg.hard_samples.min_conf}
                onChange={(e) => setCfg({ ...cfg, hard_samples: { ...cfg.hard_samples, min_conf: Number(e.target.value) } })}
                style={{ width: '100%', padding: '4px 6px', fontSize: 12 }}
              />
            </div>
            <div>
              <span style={{ fontSize: 10, color: '#92400e' }}>低分上限</span>
              <input
                type="number"
                step="0.05"
                min="0.1"
                max="0.95"
                className="input"
                value={cfg.hard_samples.max_conf}
                onChange={(e) => setCfg({ ...cfg, hard_samples: { ...cfg.hard_samples, max_conf: Number(e.target.value) } })}
                style={{ width: '100%', padding: '4px 6px', fontSize: 12 }}
              />
            </div>
          </div>
          <div style={{ fontSize: 11, color: '#a16207', lineHeight: 1.5 }}>
            自动保存低置信度原图到 `hard_samples/`，现场跑一周后在「我的任务」点「回流难例增量微调」拖回即可越训越准。
          </div>
        </div>
      </div>

      {/* 4. Modbus TCP / PLC 联锁映射 */}
      <div style={{ padding: 12, borderRadius: 8, background: '#fff', border: '1px solid var(--gray-200)', marginBottom: 12 }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 13, fontWeight: 700, color: 'var(--gray-900)', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={cfg.modbus_tcp.enabled}
              onChange={(e) => setCfg({ ...cfg, modbus_tcp: { ...cfg.modbus_tcp, enabled: e.target.checked } })}
            />
            Modbus TCP 工业联锁（直连油库 PLC / 声光报警器，零额外依赖）
          </label>
          <button className="btn btn-secondary" onClick={addModbusMapping} style={{ padding: '4px 10px', fontSize: 11 }}>
            + 添加事件-线圈映射
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr 1fr', gap: 8, marginBottom: cfg.modbus_tcp.mappings.length > 0 ? 8 : 0 }}>
          <input
            type="text"
            className="input"
            value={cfg.modbus_tcp.host}
            onChange={(e) => setCfg({ ...cfg, modbus_tcp: { ...cfg.modbus_tcp, host: e.target.value } })}
            placeholder="PLC IP 地址，如 192.168.1.50"
            style={{ padding: '5px 8px', fontSize: 12 }}
          />
          <input
            type="number"
            className="input"
            value={cfg.modbus_tcp.port}
            onChange={(e) => setCfg({ ...cfg, modbus_tcp: { ...cfg.modbus_tcp, port: Number(e.target.value) } })}
            placeholder="端口 502"
            style={{ padding: '5px 8px', fontSize: 12 }}
          />
          <input
            type="number"
            className="input"
            value={cfg.modbus_tcp.unit_id}
            onChange={(e) => setCfg({ ...cfg, modbus_tcp: { ...cfg.modbus_tcp, unit_id: Number(e.target.value) } })}
            placeholder="从站号 1"
            style={{ padding: '5px 8px', fontSize: 12 }}
          />
        </div>

        {cfg.modbus_tcp.mappings.map((m, idx) => (
          <div key={idx} style={{ display: 'grid', gridTemplateColumns: '1.6fr 1fr 0.8fr 0.8fr 0.8fr auto', gap: 6, alignItems: 'center', marginTop: 6 }}>
            <input
              list={`sig-events-${taskId}`}
              className="input text-mono"
              value={m.event_code}
              onChange={(e) => updateModbusMapping(idx, { event_code: e.target.value })}
              placeholder="event_code"
              style={{ padding: '4px 6px', fontSize: 11 }}
            />
            <select
              className="input"
              value={m.function}
              onChange={(e) => updateModbusMapping(idx, { function: e.target.value as 'coil' | 'register' })}
              style={{ padding: '4px 6px', fontSize: 11 }}
            >
              <option value="coil">线圈 (FC05)</option>
              <option value="register">寄存器 (FC06)</option>
            </select>
            <input
              type="number"
              className="input"
              value={m.address}
              onChange={(e) => updateModbusMapping(idx, { address: Number(e.target.value) })}
              title="线圈/寄存器地址"
              style={{ padding: '4px 6px', fontSize: 11 }}
            />
            <input
              type="number"
              className="input"
              value={m.trigger_value}
              onChange={(e) => updateModbusMapping(idx, { trigger_value: Number(e.target.value) })}
              title="触发写入值"
              style={{ padding: '4px 6px', fontSize: 11 }}
            />
            <input
              type="number"
              className="input"
              value={m.recover_value}
              onChange={(e) => updateModbusMapping(idx, { recover_value: Number(e.target.value) })}
              title="恢复写入值"
              style={{ padding: '4px 6px', fontSize: 11 }}
            />
            <button onClick={() => removeModbusMapping(idx)} style={{ border: 'none', background: 'transparent', color: 'var(--ship-red)', cursor: 'pointer', fontSize: 12 }}>
              删
            </button>
          </div>
        ))}
        <datalist id={`sig-events-${taskId}`}>
          {eventCodes.map((c) => <option key={c} value={c} />)}
          <option value="*" />
        </datalist>
      </div>

      {/* 操作栏 */}
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
        <button className="btn btn-primary" onClick={handleSave} disabled={saving} style={{ padding: '7px 14px', fontSize: 12 }}>
          {saving ? '保存中...' : '保存信号对接配置'}
        </button>
        <button className="btn btn-secondary" onClick={handleTest} disabled={testing} style={{ padding: '7px 14px', fontSize: 12 }}>
          {testing ? '发送中...' : '⚡ 发送测试信号联调'}
        </button>
        <span style={{ fontSize: 11, color: 'var(--gray-400)' }}>
          边缘微服务还自带 REST 接口：`GET /status`、`GET /health`、`GET /stream.mjpeg`、`POST /infer/image`
        </span>
      </div>

      {saveMsg && (
        <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 6, background: 'rgba(16,185,129,0.08)', color: '#047857', fontSize: 12 }}>
          ✓ {saveMsg}
        </div>
      )}
      {error && (
        <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 6, background: 'rgba(239,68,68,0.08)', color: 'var(--ship-red)', fontSize: 12 }}>
          ✕ {error}
        </div>
      )}
      {testResult && (
        <div style={{ marginTop: 10, padding: 10, borderRadius: 8, background: '#f8fafc', border: '1px solid var(--gray-200)', fontSize: 12 }}>
          <div style={{ fontWeight: 700, marginBottom: 6 }}>测试信号发送结果：</div>
          {testResult.results.length === 0 ? (
            <div style={{ color: 'var(--gray-500)' }}>当前尚未勾选启用 Webhook / MQTT / Modbus TCP 任意通道，请先勾选并填入地址后再测试。</div>
          ) : (
            testResult.results.map((r, i) => (
              <div key={i} style={{ color: r.ok ? '#047857' : '#dc2626', marginBottom: 3 }}>
                {r.ok ? '✓' : '✕'} [{r.channel}] {r.ok ? `发送成功${r.status_code ? ` (HTTP ${r.status_code})` : ''}${r.latency_ms != null ? ` · ${r.latency_ms}ms` : ''}` : `失败：${r.error}`}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  )
}
