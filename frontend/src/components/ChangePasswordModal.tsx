import { useState } from 'react'
import { useAuthStore } from '../store/authStore'

interface Props {
  onClose: () => void
}

export default function ChangePasswordModal({ onClose }: Props) {
  const { token, user, login } = useAuthStore()
  const [oldPassword, setOldPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')

    if (newPassword.length < 6) {
      setError('新密码长度至少 6 位')
      return
    }
    if (newPassword !== confirmPassword) {
      setError('两次输入的新密码不一致')
      return
    }
    if (newPassword === oldPassword) {
      setError('新密码不能与当前密码相同')
      return
    }

    setLoading(true)
    try {
      const res = await fetch('/api/auth/change-password', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          old_password: oldPassword,
          new_password: newPassword,
        }),
      })
      const data = await res.json()
      if (data.code !== 0) {
        setError(data.msg || '修改密码失败')
        setLoading(false)
        return
      }
      if (data.data?.token) {
        login(data.data.token, {
          username: data.data.username || user?.username || '',
          role: data.data.role || user?.role || 'user',
        })
      }
      setSuccess(true)
    } catch {
      setError('网络错误，请稍后重试')
    } finally {
      setLoading(false)
    }
  }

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
        zIndex: 1050,
        padding: 16,
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div
        className="fn-glass-modal"
        style={{
          width: 420,
          maxWidth: '100%',
          padding: '22px 24px 24px',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
          <div>
            <div className="fn-eyebrow" style={{ marginBottom: 2 }}>ACCOUNT SECURITY</div>
            <h2 style={{ fontSize: 17, fontWeight: 700, margin: 0, color: 'var(--obsidian)' }}>
              修改密码（{user?.username}）
            </h2>
          </div>
          <button
            onClick={onClose}
            className="btn btn-secondary btn-sm"
            style={{ width: 30, height: 30, padding: 0, fontSize: 16 }}
          >
            ×
          </button>
        </div>

        {success ? (
          <div style={{ textAlign: 'center', padding: '18px 8px 6px' }}>
            <div
              style={{
                width: 48,
                height: 48,
                borderRadius: '50%',
                margin: '0 auto 14px',
                background: 'rgba(22, 163, 74, 0.12)',
                color: '#16a34a',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <polyline points="20 6 9 17 4 12" />
              </svg>
            </div>
            <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--obsidian)', marginBottom: 6 }}>
              密码已更新
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--gray-500)', lineHeight: 1.6, marginBottom: 18 }}>
              当前登录状态已自动续期，其他设备的旧会话已自动失效。
            </div>
            <button className="btn btn-primary" style={{ minWidth: 120 }} onClick={onClose}>
              完成
            </button>
          </div>
        ) : (
          <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="form-group">
              <label className="form-label">当前密码</label>
              <input
                className="input"
                type="password"
                value={oldPassword}
                onChange={(e) => setOldPassword(e.target.value)}
                placeholder="输入当前正在使用的密码"
                autoComplete="current-password"
                required
              />
            </div>

            <div className="form-group">
              <label className="form-label">新密码</label>
              <input
                className="input"
                type="password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                placeholder="至少 6 位"
                autoComplete="new-password"
                required
              />
            </div>

            <div className="form-group">
              <label className="form-label">确认新密码</label>
              <input
                className="input"
                type="password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="再次输入新密码"
                autoComplete="new-password"
                required
              />
            </div>

            {error && (
              <div
                style={{
                  padding: '9px 12px',
                  borderRadius: 10,
                  background: 'rgba(229, 83, 61, 0.10)',
                  border: '1px solid rgba(229, 83, 61, 0.25)',
                  color: '#c23925',
                  fontSize: 12.5,
                }}
              >
                {error}
              </div>
            )}

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 6 }}>
              <button type="button" className="btn btn-secondary" onClick={onClose} disabled={loading}>
                取消
              </button>
              <button type="submit" className="btn btn-primary" disabled={loading}>
                {loading ? '保存中...' : '确认修改'}
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  )
}
