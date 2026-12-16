import { useState } from 'react'
import { useAuthStore } from '../store/authStore'

export default function Login() {
  const [mode, setMode] = useState<'login' | 'register'>('login')
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const { login } = useAuthStore()

  const switchMode = (next: 'login' | 'register') => {
    setMode(next)
    setError('')
    setPassword('')
    setConfirmPassword('')
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')

    if (mode === 'register') {
      const trimmed = username.trim()
      if (trimmed.length < 3 || trimmed.length > 32) {
        setError('用户名长度需为 3~32 个字符')
        return
      }
      if (password.length < 6) {
        setError('密码长度至少 6 位')
        return
      }
      if (password !== confirmPassword) {
        setError('两次输入的密码不一致')
        return
      }
    }

    setLoading(true)
    try {
      const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login'
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: username.trim(), password }),
      })
      const data = await res.json()

      if (data.code !== 0) {
        setError(data.msg || (mode === 'register' ? '注册失败' : '登录失败'))
        setLoading(false)
        return
      }

      login(data.data.token, {
        username: data.data.username,
        role: data.data.role,
      })
    } catch {
      setError('网络错误，请稍后重试')
      setLoading(false)
    }
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '24px',
        position: 'relative',
        overflow: 'hidden',
        background:
          'radial-gradient(circle at 18% 18%, rgba(217, 245, 91, 0.22) 0%, transparent 34%), radial-gradient(circle at 82% 20%, rgba(74, 120, 216, 0.22) 0%, transparent 38%), linear-gradient(155deg, #e3e7f0 0%, #d2d7e2 52%, #c7cedb 100%)',
      }}
    >
      <div
        className="fadeInScale"
        style={{
          width: '100%',
          maxWidth: 410,
          position: 'relative',
          zIndex: 1,
        }}
      >
        {/* Obsidian Brand Emblem + Heading */}
        <div style={{ textAlign: 'center', marginBottom: 26 }}>
          <div
            style={{
              width: 54,
              height: 54,
              borderRadius: 18,
              margin: '0 auto 14px',
              background: 'linear-gradient(145deg, #252b34 0%, #171b20 100%)',
              border: '1px solid rgba(255, 255, 255, 0.16)',
              boxShadow: '0 14px 28px rgba(23, 27, 32, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.22)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              position: 'relative',
            }}
          >
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none">
              <path d="M5 18L12 5L19 18H5Z" stroke="#f4f6fa" strokeWidth="2" strokeLinejoin="round" />
              <circle cx="12" cy="14" r="2.2" fill="#d9f55b" />
            </svg>
            <span
              style={{
                position: 'absolute',
                top: -3,
                right: -3,
                width: 12,
                height: 12,
                borderRadius: '50%',
                background: 'var(--neon-volt)',
                border: '2px solid #dfe4ee',
                boxShadow: '0 0 12px var(--neon-volt-glow)',
              }}
            />
          </div>

          <h1
            style={{
              fontSize: 22,
              fontWeight: 700,
              letterSpacing: '-0.03em',
              color: 'var(--obsidian)',
              margin: '0 0 6px',
            }}
          >
            CV Auto Trainer
          </h1>
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <span className="fn-eyebrow">VISION OPS CONSOLE</span>
            <span className="badge badge-volt" style={{ fontSize: 10.5, padding: '2px 8px' }}>
              LOCAL · EDGE
            </span>
          </div>
        </div>

        {/* Liquid Frosted Glass Login / Register Card */}
        <div
          className="fn-glass-modal"
          style={{
            padding: '24px 26px 28px',
          }}
        >
          {/* Mode Switcher */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 4,
              padding: 4,
              borderRadius: 999,
              background: 'rgba(220, 225, 234, 0.72)',
              border: '1px solid rgba(255, 255, 255, 0.72)',
              marginBottom: 22,
            }}
          >
            {(['login', 'register'] as const).map((tab) => {
              const active = mode === tab
              return (
                <button
                  key={tab}
                  type="button"
                  onClick={() => switchMode(tab)}
                  style={{
                    padding: '7px 12px',
                    borderRadius: 999,
                    border: 'none',
                    background: active ? 'var(--obsidian)' : 'transparent',
                    color: active ? '#f4f6fa' : 'var(--gray-600)',
                    fontSize: 13,
                    fontWeight: active ? 600 : 500,
                    cursor: 'pointer',
                    boxShadow: active ? '0 4px 12px rgba(23, 27, 32, 0.18)' : 'none',
                    transition: 'all 0.16s ease',
                  }}
                >
                  {tab === 'login' ? '账号登录' : '注册新账号'}
                </button>
              )
            })}
          </div>

          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label className="form-label">用户名</label>
              <input
                className="input"
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder={mode === 'register' ? '3~32 位中英文、数字或下划线' : '输入用户名'}
                autoComplete="username"
                required
              />
            </div>

            <div className="form-group" style={{ marginTop: 16 }}>
              <label className="form-label">{mode === 'register' ? '设置密码' : '密码'}</label>
              <input
                className="input"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === 'register' ? '至少 6 位密码' : '••••••••'}
                autoComplete={mode === 'register' ? 'new-password' : 'current-password'}
                required
              />
            </div>

            {mode === 'register' && (
              <div className="form-group" style={{ marginTop: 16 }}>
                <label className="form-label">确认密码</label>
                <input
                  className="input"
                  type="password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="再次输入密码"
                  autoComplete="new-password"
                  required
                />
              </div>
            )}

            {error && (
              <div
                className="fadeIn"
                style={{
                  marginTop: 16,
                  padding: '10px 14px',
                  background: 'rgba(229, 83, 61, 0.10)',
                  border: '1px solid rgba(229, 83, 61, 0.25)',
                  borderRadius: 12,
                  fontSize: 13,
                  color: '#c23925',
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                }}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" />
                  <line x1="12" y1="8" x2="12" y2="12" />
                  <line x1="12" y1="16" x2="12.01" y2="16" />
                </svg>
                {error}
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              style={{
                width: '100%',
                marginTop: 22,
                height: 44,
                fontSize: 14,
                fontWeight: 600,
              }}
              disabled={loading}
            >
              {loading ? (
                <span style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8 }}>
                  <svg className="spin" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 12a9 9 0 11-6.219-8.56" />
                  </svg>
                  {mode === 'register' ? '注册中...' : '登录中...'}
                </span>
              ) : (
                mode === 'register' ? '注册并进入工作台' : '进入工作台'
              )}
            </button>
          </form>
        </div>

        <p
          style={{
            textAlign: 'center',
            fontSize: 12,
            color: 'var(--gray-500)',
            marginTop: 18,
          }}
        >
          {mode === 'register'
            ? '注册后自动隔离个人任务与模型配置'
            : '支持自助注册或使用管理员账户登录 · 登录后可随时修改密码'}
        </p>
      </div>
    </div>
  )
}
